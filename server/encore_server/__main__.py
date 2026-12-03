"""Run the session server: python -m encore_server [--profile server|device | --model yamnet|loudness].

From the repository root:

    PYTHONPATH=server python -m encore_server --model yamnet
    PYTHONPATH=server python -m encore_server --profile device --models FOLDER --face-python PYTHON
    PYTHONPATH=server python -m encore_server --profile server --models FOLDER --ast-python PYTHON --face-python PYTHON

A profile is a version of the app with fine-tuned models (profiles.py). Without one, the published YAMNet and
MediaPipe's smile score run, as before.

It listens on 127.0.0.1 by default. Reach it from a PC through an SSH tunnel
(``ssh -L 8765:127.0.0.1:8765 USER@SERVER``) instead of opening a port.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import signal
import sys

from .fusion import TabRules
from .profiles import PROFILES, close, single


async def _serve(app, args):
    """Let container SIGTERM unwind the listener, connections and archive retry jobs."""
    loop = asyncio.get_running_loop()
    if sys.platform == "win32":
        await app.run(args.host, args.port, unix_socket=args.unix_socket)
        return
    task = asyncio.current_task()
    stopping = False

    def terminate():
        nonlocal stopping
        if not stopping:
            stopping = True
            task.cancel()

    loop.add_signal_handler(signal.SIGTERM, terminate)
    try:
        await app.run(args.host, args.port, unix_socket=args.unix_socket)
    except asyncio.CancelledError:
        if not stopping:
            raise
    finally:
        loop.remove_signal_handler(signal.SIGTERM)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m encore_server", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=tuple(PROFILES),
                    help="server (AST and ConvNeXt, for a GPU host) or device (fine-tuned YAMNet and MediaPipe)")
    ap.add_argument("--redis-inference", action="store_true", help="use V1 scoring workers through ENCORE_REDIS_URL")
    ap.add_argument("--models", help="with --profile: its model folder (server/tools/model_folder.py)")
    ap.add_argument("--ast-python", help="with --profile server: Python inside the AST environment")
    ap.add_argument("--ast-device", default="auto",
                    help="auto (the GPU if there is one), cpu, cuda:N, or cpu-int8 (ast-int8.onnx, server/tools/ast_int8.py)")
    ap.add_argument("--face-device", choices=("auto", "cuda", "cpu"),
                    help="with --profile server: where ConvNeXt runs; cuda refuses to fall back to the CPU (default auto)")
    ap.add_argument("--model", choices=("yamnet", "loudness"),
                    help="yamnet (the default, needs TensorFlow) or loudness (a stand-in: any loud sound is laughter)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--yamnet-path", help="load a preverified YAMNet SavedModel directory offline")
    ap.add_argument("--record-history", action="store_true",
                    help="archive FINAL events in PostgreSQL using DATABASE_URL")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--unix-socket", help="listen at a local socket path for an SSH tunnel")
    ap.add_argument("--face-python", help="Python inside the face model's environment; a profile without it uses sound only")
    ap.add_argument("--face-task", help="Path to face_landmarker.task (without a profile)")
    ap.add_argument("--smile-threshold", type=float, help=f"without a profile (default {TabRules.face_level})")
    ap.add_argument("--demo-quiet-ms", type=int, default=TabRules.quiet_ms,
                    help="time below the release thresholds before closing a shared-tab clip")
    args = ap.parse_args(argv)
    profile = PROFILES.get(args.profile)
    if args.redis_inference and (args.profile != "server" or not os.environ.get("ENCORE_REDIS_URL")):
        ap.error("--redis-inference requires --profile server and ENCORE_REDIS_URL")
    if profile:
        if not args.models and not args.redis_inference:
            ap.error("--profile needs --models FOLDER")
        if args.model or args.yamnet_path or args.face_task or args.smile_threshold is not None:
            ap.error("--profile sets the models and levels; leave out --model, --yamnet-path, --face-task and --smile-threshold")
        if profile.audio == "ast" and not args.ast_python and not args.redis_inference:
            ap.error("--profile server needs --ast-python")
    else:
        if args.models or args.ast_python:
            ap.error("--models and --ast-python go with --profile")
        args.model = args.model or "yamnet"
        if args.yamnet_path and args.model != "yamnet":
            ap.error("--yamnet-path requires --model yamnet")
        smile = TabRules.face_level if args.smile_threshold is None else args.smile_threshold
        if bool(args.face_python) != bool(args.face_task) or not 0 < smile <= 1:
            ap.error("supply both face options and a smile threshold in (0, 1]")
    if args.demo_quiet_ms <= 0:
        ap.error("--demo-quiet-ms must be positive")

    history = None
    if args.record_history:
        from .history import FinalOutbox, HistoryUnavailable, OutboxUnavailable, PostgresHistory, outbox_path
        dsn = os.environ.get("DATABASE_URL")
        if not dsn:
            ap.error("--record-history requires DATABASE_URL")
        try:
            history = PostgresHistory(dsn)
        except ImportError:
            ap.error("install server/requirements-history.txt to use --record-history")
        try:
            asyncio.run(history.check())
        except HistoryUnavailable:
            path = outbox_path()
            try:
                recovering = path.is_file() and bool(FinalOutbox(path).sessions())
            except OutboxUnavailable:
                ap.error("cannot recover pending history; check ENCORE_HISTORY_OUTBOX and disk access")
            if not recovering:
                ap.error("could not access reaction_events; check DATABASE_URL, permissions and the schema")
            print("[server] PostgreSQL unavailable; retaining pending FINALs and retrying in the background",
                  file=sys.stderr, flush=True)

    from .detector import DetectorConfig
    from .models import load_model
    from .server import EncoreServer
    from .vision import FaceWorker

    def say(line: str) -> None:
        print(f"[server] {line}", flush=True)

    model = face = redis_db = None
    try:
        if profile:
            if args.redis_inference:
                from .score_queue import connection, queues
                redis_db = connection()
                model, face = queues(redis_db)
            else:
                model, face = profile.load(args.models, ast_python=args.ast_python, ast_device=args.ast_device,
                                           face_python=args.face_python, face_device=args.face_device)
            config, rules = profile.config, profile.rules(args.demo_quiet_ms)
        else:
            model = load_model(args.model, yamnet_path=args.yamnet_path)
            face = FaceWorker(args.face_python, args.face_task) if args.face_task else None
            config, rules = DetectorConfig(), single(args.demo_quiet_ms, smile)
        for loaded in (model, face):
            if loaded is not None:
                digest = getattr(loaded, "sha256", None)
                say(f"loaded {loaded.name}" + (f", sha256 {digest}" if digest else ""))
        for reaction, level in config.trigger.items():
            r = rules.get(reaction) if face is not None else None
            say(f"rolling fusion: {reaction} >= {r.strong_audio:g} or {reaction} >= {r.assisted_audio:g} with {r.face} "
                f">= {r.face_level:g} for {r.equivalent_hops} equivalent hops in {r.window_ms / 1000:g} s; "
                f"quiet {r.quiet_ms} ms" if r else f"{config.name}: {reaction} >= {level:g}")
        app = EncoreServer(model, config, say=say, face_model=face, history=history, rules=rules)
        asyncio.run(_serve(app, args))
    except (ImportError, ValueError) as exc:
        if model is not None:  # not a model that could not be loaded
            raise
        ap.exit(2, f"cannot load {args.profile or args.model}: {exc}\n" + (
            "Install server/requirements-yamnet.txt, or use --model loudness to test without TensorFlow.\n"
            if isinstance(exc, ImportError) else ""))
    except KeyboardInterrupt:
        pass
    finally:
        close(face)
        close(model)
        if redis_db is not None:
            redis_db.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
