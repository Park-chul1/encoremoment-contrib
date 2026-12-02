# V1 on AWS: EC2 GPU, K3s, Redis Streams and RDS

This folder deploys the V1 server profile (AST + LoRA and ConvNeXt-Tiny) to one GPU instance in Seoul (`ap-northeast-2`), with event history in a private Amazon RDS PostgreSQL database. It replaced the RunPod Pod used for the first GPU tests. The README's V1 figures still come from RunPod until they are measured here.

## What the stack creates

`stack.yaml` is one CloudFormation stack, `encore-v1`:

| Resource | Setting | Why |
|---|---|---|
| EC2 GPU instance | `g4dn.xlarge` (NVIDIA T4) by default, `g5.xlarge` or `g6.xlarge` allowed; Ubuntu GPU Deep Learning AMI; 160 GB encrypted gp3 | Runs K3s with the session server, Redis and the GPU inference worker |
| Security group of the instance | **No inbound rules** | Deployment and the laptop's connection both go through AWS Systems Manager (SSM) |
| RDS PostgreSQL | `db.t4g.micro`, 20 GB encrypted, not public, reachable on 5432 only from the instance; a snapshot is kept when the stack is deleted | `reaction_events`: one FINAL row per event, no audience media |
| Secrets Manager | RDS-managed owner password and a generated runtime password | The instance can read only the runtime password, never the owner's |
| S3 bucket | Private, encrypted, staged files expire after 7 days | Carries the source, model and smoke-test archives for each release |
| IAM role | `AmazonSSMManagedInstanceCore`, read on `releases/*` and on the runtime secret | Nothing else |

Inside K3s (namespace `encore-v1`, manifests in `k8s/`):

```text
encore-server     session order, fusion, cursors, FINAL commits; SQLite outbox → RDS over verified TLS
encore-redis      Redis Streams for scoring jobs; password-protected, no persistence, reachable only from the two pods
encore-inference  GPU worker (python -m encore_server.score_queue): AST + LoRA and ConvNeXt-Tiny
```

The server runs with `--profile server --redis-inference --record-history`. Its readiness probe checks each inference model's worker separately.

## Before you deploy

On the deploying computer:

- `git`, `aws` (AWS CLI v2 with credentials for the project account), `session-manager-plugin`, `psql`, `tar`, Python 3.12
- A V1 model folder that passes `SERVER.check` (see [docs/app-versions.md](../../docs/app-versions.md) and `server/tools/model_folder.py`)
- A labelled laughter clip, mono 16 kHz PCM16 WAV, for the smoke test

**The rollout deploys the committed `HEAD`** (`git archive`). Commit first: uncommitted changes are not deployed.

## Deploy

```bash
# 1. Create the stack, or reuse it if it already exists (finds a public subnet with g4dn.xlarge capacity
#    and two availability zones for RDS in the default VPC; set ENCORE_VPC_ID for another VPC)
python3 deploy/aws-v1/provision.py

# 2. Release the committed HEAD with the model folder and the smoke clip
#    (models-server is built by server/tools/model_folder.py; LAUGH_WAV is your labelled smoke clip)
python3 deploy/aws-v1/rollout.py --models "$PWD/models-server" --wav "$LAUGH_WAV" \
  --checkpoint ~/encore-v1-rollout.json
```

`rollout.py` does the following and prints a JSON proof when it succeeds:

1. Packs the source, the models and the WAV, uploads them to the release bucket by SHA-256.
2. Opens an SSM tunnel to RDS and applies `server/sql/001_reaction_events.sql`, creating the `encore_app` role with `SELECT, INSERT` only.
3. Runs `bootstrap-node.sh` on the instance through SSM: installs K3s and the NVIDIA device plugin, stores the RDS CA, database URL and Redis password as Kubernetes secrets, builds the V1 image, stages the models and rolls out the three Deployments.
4. Sends the WAV to the server inside the cluster, expects a laughter FINAL from `ast-lora`, then reads the same FINAL from RDS over verified TLS (`verify.py`).

Keep `--checkpoint`. If the command is interrupted, run it again with the same checkpoint: it finds the SSM command already sent instead of submitting a second one.

## Connect the desktop app

The server is a `ClusterIP` service on port 8765 and the instance has no inbound ports, so the laptop reaches it through two forwards. Keep both terminals open while the app runs.

```bash
NODE=$(aws cloudformation describe-stacks --region ap-northeast-2 --stack-name encore-v1 \
  --query "Stacks[0].Outputs[?OutputKey=='Instance'].OutputValue" --output text)

# Terminal 1: on the instance, forward the K3s service to the instance's loopback
aws ssm start-session --region ap-northeast-2 --target "$NODE"
sudo k3s kubectl -n encore-v1 port-forward svc/encore-server 8765:8765

# Terminal 2: on the laptop, forward the instance's loopback to the laptop
aws ssm start-session --region ap-northeast-2 --target "$NODE" \
  --document-name AWS-StartPortForwardingSession \
  --parameters '{"portNumber":["8765"],"localPortNumber":["8765"]}'

# Then start the app against ws://127.0.0.1:8765
PYTHONPATH=client .venv/bin/python -m encore_client --profile v1 --no-player --mic --server ws://127.0.0.1:8765
```

The server has no login of its own. Never add an inbound rule or a public load balancer for port 8765.

## Check and stop

```bash
aws ssm start-session --region ap-northeast-2 --target "$NODE"
sudo k3s kubectl -n encore-v1 get pods
sudo k3s kubectl -n encore-v1 logs deploy/encore-inference --tail=50
```

The GPU instance is the main cost. Stop it between demos (`aws ec2 stop-instances --instance-ids "$NODE"`) and start it again before the next one; check that all three pods are `Ready` before connecting. `aws cloudformation delete-stack --stack-name encore-v1` removes everything; RDS leaves a final snapshot, which you delete separately if it is not needed.
