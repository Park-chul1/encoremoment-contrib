"""Deploy a committed V1 release to an Encore CloudFormation stack via SSM."""

import argparse
import fcntl
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[2]
MAX_SSM_ATTEMPTS = 3


class TerminalRolloutError(RuntimeError):
    """The recorded attempt needs operator attention rather than another submission."""


def aws(*args):
    # SendCommand has no idempotency token. A timed-out submission must be reconciled by comment.
    sending = args[:2] == ("ssm", "send-command")
    env = dict(os.environ, AWS_MAX_ATTEMPTS="1") if sending else None
    raw = subprocess.check_output(["aws", *args, "--output", "json", "--no-cli-pager"], text=True, env=env,
                                  stderr=subprocess.PIPE if sending else None)
    return json.loads(raw) if raw.strip() else None


@contextmanager
def db_tunnel(node, host):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    params = {"host": [host], "portNumber": ["5432"], "localPortNumber": [str(port)]}
    with subprocess.Popen(["aws", "ssm", "start-session", "--target", node, "--document-name",
                           "AWS-StartPortForwardingSessionToRemoteHost", "--parameters", json.dumps(params)],
                          stdout=subprocess.DEVNULL, start_new_session=True) as process:
        try:
            for _ in range(60):
                if process.poll() is not None:
                    raise RuntimeError("SSM port forwarding failed")
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=1):
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("SSM tunnel did not open")
            yield port
        finally:
            import signal
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


def migrate(outputs, temp, region):
    owner = json.loads(aws("secretsmanager", "get-secret-value", "--secret-id", outputs["OwnerSecret"])["SecretString"])
    password = aws("secretsmanager", "get-secret-value", "--secret-id", outputs["RuntimeSecret"])["SecretString"]
    ca = temp / "rds.pem"
    urlretrieve(f"https://truststore.pki.rds.amazonaws.com/{region}/{region}-bundle.pem", ca)
    with db_tunnel(outputs["Instance"], outputs["DatabaseHost"]) as port:
        # libpq verifies the actual RDS hostname while its TCP connection goes through SSM.
        env = dict(os.environ, PGHOST=outputs["DatabaseHost"], PGHOSTADDR="127.0.0.1", PGPORT=str(port),
                   PGDATABASE="encore", PGUSER=owner["username"], PGPASSWORD=owner["password"],
                   PGSSLMODE="verify-full", PGSSLROOTCERT=str(ca), ENCORE_APP_PASSWORD=password)
        sql = (ROOT / "server/sql/001_reaction_events.sql").read_text() + """
\\getenv app_password ENCORE_APP_PASSWORD
SELECT format('CREATE ROLE encore_app LOGIN PASSWORD %L', :'app_password')
 WHERE NOT EXISTS (SELECT FROM pg_roles WHERE rolname='encore_app') \\gexec
GRANT CONNECT ON DATABASE encore TO encore_app;
GRANT USAGE ON SCHEMA public TO encore_app;
GRANT SELECT, INSERT ON reaction_events TO encore_app;
"""
        subprocess.run(["psql", "-Xq", "-v", "ON_ERROR_STOP=1", "--single-transaction", "-f", "-"],
                       input=sql, text=True, env=env, check=True)


def put(bucket, path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    uri = f"s3://{bucket}/releases/{digest}/{path.name}"
    subprocess.run(["aws", "s3", "cp", "--only-show-errors", str(path), uri], check=True)
    return digest, uri


def read_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stack", default="encore-v1")
    parser.add_argument("--region", default="ap-northeast-2")
    parser.add_argument("--profile")
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--wav", type=Path, required=True, help="a labeled 16 kHz mono PCM16 laughter fixture")
    parser.add_argument("--checkpoint", type=Path, help="durable JSON path for resuming this release")
    args = parser.parse_args()
    os.environ["AWS_DEFAULT_REGION"] = os.environ["AWS_REGION"] = args.region
    if args.profile:
        os.environ["AWS_PROFILE"] = args.profile
    for tool in ("git", "aws"):
        if not shutil.which(tool):
            parser.error(f"{tool} must be installed on the deploying computer")
    sys.path.insert(0, str(ROOT / "server"))
    from encore_server.profiles import SERVER
    SERVER.check(args.models)
    import wave
    with wave.open(str(args.wav)) as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
            parser.error("--wav must be mono PCM16 at 16000 Hz")
    return args, SERVER


def prepare_commands(args, files, head, outputs):
    for tool in ("session-manager-plugin", "psql", "tar"):
        if not shutil.which(tool):
            raise RuntimeError(f"{tool} must be installed on the deploying computer")
    node, bucket = outputs["Instance"], outputs["ReleaseBucket"]
    with tempfile.TemporaryDirectory(prefix="encore-release-") as directory:
        temp = Path(directory)
        print("Waiting for the GPU host to register with SSM", flush=True)
        for _ in range(90):
            nodes = aws("ssm", "describe-instance-information", "--filters", f"Key=InstanceIds,Values={node}")
            if any(row["PingStatus"] == "Online" for row in nodes["InstanceInformationList"]):
                break
            time.sleep(5)
        else:
            raise TimeoutError("GPU host has not registered with SSM")
        migrate(outputs, temp, args.region)
        source = temp / "source.tar.gz"
        subprocess.run(["git", "archive", "--format=tar.gz", "-o", str(source), head], cwd=ROOT, check=True)
        models = temp / "models.tar.gz"
        subprocess.run(["tar", "--sort=name", "--mtime=@0", "--owner=0", "--group=0", "-czf", str(models),
                        "-C", str(args.models.resolve()), *sorted(files)], check=True)
        wav = temp / "reaction.wav"
        shutil.copyfile(args.wav, wav)
        commands = ["set -eu", "umask 077", "work=$(mktemp -d /var/tmp/encore-release.XXXXXX)",
                    "trap 'rm -rf \"$work\"' EXIT", 'cd "$work"']
        for path in (source, models, wav):
            digest, uri = put(bucket, path)
            if path == models:
                model_version = digest
            commands.extend([shlex.join(["aws", "s3", "cp", "--only-show-errors", uri, path.name]),
                             f"echo '{digest}  {path.name}' | sha256sum -c -"])
        bootstrap = shlex.join(["env", f"DB_HOST={outputs['DatabaseHost']}", f"RUNTIME_SECRET={outputs['RuntimeSecret']}",
                                f"AWS_DEFAULT_REGION={args.region}", f"SOURCE_VERSION={head}", f"MODEL_VERSION={model_version}",
                                "bash", "deploy/aws-v1/bootstrap-node.sh"])
        # SSM truncates long command output. Preserve the database proof even after a large Docker build.
        commands += ["tar -xzf source.tar.gz",
                     f"if {bootstrap} >bootstrap.log 2>&1; then tail -n 1 bootstrap.log; "
                     'else code=$?; tail -c 3000 bootstrap.log >&2; exit "$code"; fi']
        return commands


@contextmanager
def checkpoint_lock(path):
    if path is None:
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name + ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another rollout is using {path}") from None
        yield


def save(path, state):
    if path is None:
        return
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix="." + path.name, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            json.dump(state, temp, sort_keys=True)
            temp.write("\n")
            temp.flush()
            os.fsync(temp.fileno())
            os.replace(temp_path, path)
            parent = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(parent)
            finally:
                os.close(parent)
        finally:
            temp_path.unlink(missing_ok=True)


def binding(args, stack_id, outputs, head, model_files):
    def sha256(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    # read_args checked the pinned weights; the small unpinned configs also affect inference.
    return {
        "region": args.region, "stack": stack_id, "instance": outputs["Instance"],
        "database": outputs["DatabaseHost"], "head": head, "wav": sha256(args.wav),
        "models": {name: digest or sha256(args.models / name) for name, digest in model_files.items()},
    }


def command_for_comment(node, comment):
    matches = aws("ssm", "list-commands", "--instance-id", node, "--query",
                  f"Commands[?Comment=='{comment}' && DocumentName=='AWS-RunShellScript'].CommandId")
    if len(matches) > 1:
        raise TerminalRolloutError(f"Found multiple SSM commands for {comment}: {matches}. Inspect these commands.")
    return matches[0] if matches else None


def verify_proof(proof):
    ids = proof["final_event_ids"]
    if (not proof["session_id"] or not isinstance(ids, list) or not ids
            or not all(isinstance(event, str) and event for event in ids)
            or len(set(ids)) != len(ids) or proof["model"] != "ast-lora"
            or proof["rds_tls"] is not True or sorted(ids) != proof["rds_final_ids"]):
        raise ValueError("inconsistent WebSocket/RDS result")
    return proof


def attempt_comment(base_comment, attempt):
    return base_comment if attempt == 1 else f"{base_comment}-{attempt}"


def remote_failure(report, state, path, base_comment):
    command_id = state["command_id"]
    detail = report.get("StatusDetails") or report["Status"]
    code = report.get("ResponseCode")
    stderr = report.get("StandardErrorContent", "")[-3000:]
    print(stderr, file=sys.stderr)
    error = f"SSM {command_id}: {detail} (exit {code})"
    # Limit network retries to a registry endpoint and a transport failure on the same log line.
    registry = r"\b(?:[\w.-]+\.)?(?:docker\.io|docker\.com|registry\.k8s\.io|ghcr\.io|nvcr\.io)(?![.\w-])"
    timeout = r"i/o timeout|TLS handshake timeout|context deadline exceeded|temporary failure in name resolution"
    last_line = stderr.rstrip().rpartition("\n")[2]
    registry_timeout = re.search(registry, last_line, re.I) and re.search(timeout, last_line, re.I)
    transient = (detail in ("Delivery Timed Out", "Execution Timed Out")
                 or (report["Status"] == "Failed" and (code in (137, 143) or registry_timeout)))
    attempt = state.get("attempt", 1)
    if path and transient and attempt < MAX_SSM_ATTEMPTS:
        state.setdefault("previous_commands", []).append({"attempt": attempt, "command_id": command_id,
                                                         "comment": state["comment"], "error": error})
        state.pop("command_id")
        state.update(status="preparing", attempt=attempt + 1, comment=attempt_comment(base_comment, attempt + 1))
        save(path, state)
        raise RuntimeError(f"{error}. Scheduled SSM attempt {attempt + 1}/{MAX_SSM_ATTEMPTS} on the same instance.")
    state.update(status="failed", error=error)
    save(path, state)
    raise TerminalRolloutError(error)


def wait_for_command(node, state, path, base_comment):
    command_id = state["command_id"]
    print(f"SSM rollout {command_id}", flush=True)
    last_status = None
    for poll in range(740):
        rows = aws("ssm", "list-command-invocations", "--command-id", command_id,
                   "--instance-id", node, "--query", "CommandInvocations[].[Status,StatusDetails]")
        status, detail = rows[0] if rows else ("Pending", "")
        if status != last_status or poll % 6 == 0:
            print(f"SSM {command_id}: {status}", flush=True)
            last_status = status
        active = ("Pending", "InProgress", "Delayed", "Cancelling")
        if status in active:
            time.sleep(10)
            continue
        if status == "TimedOut" and detail in ("Delivery Timed Out", "Execution Timed Out"):
            # Delivery timeouts in particular need not have plugin output.
            remote_failure({"Status": status, "StatusDetails": detail}, state, path, base_comment)
        report = aws("ssm", "get-command-invocation", "--command-id", command_id, "--instance-id", node)
        if report["Status"] in active:
            time.sleep(10)
            continue
        if report["Status"] == "Success":
            try:
                proof = verify_proof(json.loads(report["StandardOutputContent"].strip().splitlines()[-1]))
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                error = f"SSM {command_id} succeeded but its proof is invalid: {exc}"
            else:
                state.update(status="succeeded", proof=proof)
                save(path, state)
                return proof
        else:
            remote_failure(report, state, path, base_comment)
        state.update(status="failed", error=error)
        save(path, state)
        raise TerminalRolloutError(error)
    raise TimeoutError(f"SSM {command_id} is still pending; resume its checkpoint to continue polling")


def deploy(args, files, head, stack):
    path = args.checkpoint
    outputs = {row["OutputKey"]: row["OutputValue"] for row in stack["Outputs"]}
    node = outputs["Instance"]
    release = binding(args, stack["StackId"], outputs, head, files)
    key = hashlib.sha256(json.dumps(release, sort_keys=True).encode()).hexdigest()
    base_comment = f"encore-v1-{key}"
    state = {"binding": release, "comment": base_comment, "attempt": 1, "status": "preparing"}
    if path and path.exists():
        try:
            state = json.loads(path.read_text())
        except ValueError as exc:
            raise TerminalRolloutError(f"Invalid checkpoint {path}: {exc}") from exc
        if not isinstance(state, dict):
            raise TerminalRolloutError(f"Invalid checkpoint {path}")
        attempt = state.get("attempt", 1)  # checkpoints created before bounded retries represent attempt one
        if type(attempt) is not int or not 1 <= attempt <= MAX_SSM_ATTEMPTS:
            raise TerminalRolloutError(f"Invalid SSM attempt number in {path}")
        if state.get("binding") != release or state.get("comment") != attempt_comment(base_comment, attempt):
            raise TerminalRolloutError(f"{path} belongs to different rollout inputs or infrastructure; use a separate checkpoint")
    comment = state["comment"]
    if state.get("status") == "succeeded":
        try:
            return verify_proof(state["proof"])
        except (KeyError, TypeError, ValueError) as exc:
            raise TerminalRolloutError(f"Invalid proof in {path}: {exc}") from exc
    if state.get("status") == "failed":
        raise TerminalRolloutError(state.get("error", "Recorded rollout failed"))
    if state.get("status") not in ("preparing", "submitting", "running"):
        raise TerminalRolloutError(f"Invalid rollout checkpoint status in {path}")
    if state["status"] == "running" and not state.get("command_id"):
        raise TerminalRolloutError("Running checkpoint has lost its SSM command ID")
    command_id = state.get("command_id")
    if path and not command_id:
        command_id = command_for_comment(node, comment)
        if not command_id and state["status"] == "submitting":
            # SSM is eventually consistent. An observer can retry this lookup safely, but cannot
            # prove that an interrupted SendCommand never reached AWS.
            raise RuntimeError(f"Submission outcome pending for {comment}. Retry the checkpoint lookup.")
    if not command_id:
        save(path, state)
        commands = prepare_commands(args, files, head, outputs)
        state["status"] = "submitting"
        save(path, state)
        options = ["--comment", comment] if path else []
        try:
            command = aws("ssm", "send-command", "--instance-ids", node, "--document-name", "AWS-RunShellScript",
                          *options, "--parameters", json.dumps({"commands": commands, "executionTimeout": ["7200"]}))
        except subprocess.CalledProcessError as exc:
            detail = exc.stderr or "no AWS response"
            print(detail, file=sys.stderr)
            # These service responses expressly reject the operation. A transport failure stays ambiguous.
            if any(f"({code})" in detail for code in
                   ("ExpiredToken", "ExpiredTokenException", "Throttling", "ThrottlingException", "InvalidInstanceId")):
                state["status"] = "preparing"
                save(path, state)
                raise RuntimeError("SSM rejected this attempt before dispatch; retry when ready") from None
            if any(f"({code})" in detail for code in
                   ("AccessDeniedException", "AccessDenied", "InvalidDocument", "InvalidParameters", "ValidationException")):
                error = f"SSM rejected submission: {detail.strip()}"
                state.update(status="failed", error=error)
                save(path, state)
                raise TerminalRolloutError(error) from None
            raise RuntimeError(f"SSM submission interrupted ({exc.returncode})") from None
        command_id = command["Command"]["CommandId"]
    state.update(status="running", command_id=command_id)
    save(path, state)
    return wait_for_command(node, state, path, base_comment)


def main():
    args, profile = read_args()
    with checkpoint_lock(args.checkpoint):
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        stack = aws("cloudformation", "describe-stacks", "--stack-name", args.stack)["Stacks"][0]
        proof = deploy(args, profile.files, head, stack)
        print(json.dumps(proof), flush=True)


if __name__ == "__main__":
    try:
        main()
    except TerminalRolloutError as exc:
        print(exc, file=sys.stderr)
        sys.exit(78)
