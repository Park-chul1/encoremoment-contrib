#!/usr/bin/env bash
# Executed by SSM as root on the dedicated GPU instance, in the unpacked release directory.
set -euo pipefail
umask 077
: "${DB_HOST:?}" "${RUNTIME_SECRET:?}" "${AWS_DEFAULT_REGION:?}" "${SOURCE_VERSION:?}" "${MODEL_VERSION:?}"
[[ $SOURCE_VERSION =~ ^[[:xdigit:]]{40}$ && $MODEL_VERSION =~ ^[[:xdigit:]]{64}$ ]]
exec 9>/var/lock/encore-v1-deploy.lock
flock -n 9 || { echo 'Another node deployment is running' >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv
command -v nvidia-container-runtime >/dev/null
systemctl start docker
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
apt-get -o Acquire::Retries=3 update -qq
DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=180 -o Acquire::Retries=3 install -y -qq postgresql-client
if ! command -v k3s >/dev/null || ! systemctl cat k3s.service >/dev/null 2>&1; then
    curl -fsSL https://get.k3s.io -o "$scratch/install-k3s"
    INSTALL_K3S_VERSION='v1.35.2+k3s1' sh "$scratch/install-k3s" server \
        --disable=traefik --disable=servicelb --secrets-encryption
fi
systemctl start k3s.service
k=(k3s kubectl)
"${k[@]}" wait --for=condition=Ready nodes --all --timeout=180s
curl -fsSL https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/v0.18.0/deployments/static/nvidia-device-plugin.yml -o "$scratch/plugin.yaml"
"${k[@]}" patch --local -f "$scratch/plugin.yaml" --type merge -p '{"spec":{"template":{"spec":{"runtimeClassName":"nvidia"}}}}' -o yaml | "${k[@]}" apply -f -
"${k[@]}" -n kube-system rollout status ds/nvidia-device-plugin-daemonset --timeout=5m
"${k[@]}" wait --for='jsonpath={.status.allocatable.nvidia\.com/gpu}=1' nodes --all --timeout=3m
"${k[@]}" create namespace encore-v1 --dry-run=client -o yaml | "${k[@]}" apply -f -
ns=(k3s kubectl -n encore-v1)
curl -fsSL "https://truststore.pki.rds.amazonaws.com/$AWS_DEFAULT_REGION/$AWS_DEFAULT_REGION-bundle.pem" -o "$scratch/rds.pem"
"${ns[@]}" create configmap encore-rds-ca --from-file="ca.pem=$scratch/rds.pem" --dry-run=client -o yaml | "${ns[@]}" apply -f -
# The role on this EC2 instance can only read the application password, never the database owner password.
password=$(aws secretsmanager get-secret-value --secret-id "$RUNTIME_SECRET" --query SecretString --output text)
[[ $password =~ ^[[:alnum:]]+$ ]]
printf '%s' "postgresql://encore_app:$password@$DB_HOST:5432/encore?sslmode=verify-full&sslrootcert=/etc/encore/rds/ca.pem" >"$scratch/db-url"
"${ns[@]}" create secret generic encore-history --from-file="database-url=$scratch/db-url" --dry-run=client -o yaml | "${ns[@]}" apply --server-side -f -
if [[ -z $("${ns[@]}" get secret encore-redis --ignore-not-found -o name) ]]; then
    redis_password=$(openssl rand -hex 32)
    printf '%s' "$redis_password" >"$scratch/password"
    printf '%s' "redis://:$redis_password@encore-redis:6379/0" >"$scratch/url"
    printf 'bind 0.0.0.0\nsave ""\nappendonly no\nmaxmemory 96mb\nmaxmemory-policy noeviction\nrequirepass %s\n' "$redis_password" >"$scratch/redis.conf"
    "${ns[@]}" create secret generic encore-redis --from-file="$scratch/password" --from-file="$scratch/url" --from-file="$scratch/redis.conf"
fi

image="encoremoment-server:v1-${SOURCE_VERSION}"
if ! k3s ctr images ls -q | grep -Fx "docker.io/library/$image" >/dev/null; then
    docker build --target v1 -f deploy/Dockerfile -t "$image" .
    docker save "$image" | k3s ctr images import -
fi
"${ns[@]}" apply -f deploy/k8s/models-pvc.yaml
# This cluster has exactly one GPU node. The staging pod shares its RWO volume without occupying its GPU.
"${ns[@]}" patch --local -f deploy/k8s/stage-models.yaml --type=json \
    -p='[{"op":"remove","path":"/spec/containers/0/resources"}]' -o yaml >"$scratch/stager.yaml"
"${ns[@]}" delete pod encore-stage-models --ignore-not-found --wait
"${ns[@]}" apply -f "$scratch/stager.yaml"
"${ns[@]}" wait --for=condition=Ready pod/encore-stage-models --timeout=3m
if ! "${ns[@]}" exec encore-stage-models -- test -d "/bundle/$MODEL_VERSION"; then
    # Refill the same directory when a previous node run stopped during transfer.
    stage="/bundle/partial-$MODEL_VERSION"
    "${ns[@]}" exec encore-stage-models -- mkdir -p "$stage"
    "${ns[@]}" exec -i encore-stage-models -- tar -xzf - -C "$stage" < models.tar.gz
    "${ns[@]}" exec encore-stage-models -- mv "$stage" "/bundle/$MODEL_VERSION"
fi
"${ns[@]}" delete pod encore-stage-models --wait
"${ns[@]}" create configmap encore-v1-release --from-literal="directory=$MODEL_VERSION" --dry-run=client -o yaml | "${ns[@]}" apply -f -
# A unique image tag and version annotation roll both Deployments on code or model changes.
mkdir -p deploy/aws-v1/render
cat >deploy/aws-v1/render/kustomization.yaml <<YAML
apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization
resources: [../k8s]
images:
  - {name: encoremoment-server, newTag: "v1-$SOURCE_VERSION"}
commonAnnotations:
  encore-model-version: "$MODEL_VERSION"
YAML
"${ns[@]}" apply -k deploy/aws-v1/render
for workload in encore-redis encore-inference encore-server; do
    "${ns[@]}" rollout status "deployment/$workload" --timeout=10m
done
# The final smoke runs from the API pod and reads its FINAL directly from RDS over verified TLS.
"${ns[@]}" exec -i deploy/encore-server -- python -c 'import sys; open("/tmp/encore-reaction.wav","wb").write(sys.stdin.buffer.read())' < reaction.wav
"${ns[@]}" exec deploy/encore-server -- python deploy/smoke.py --wav /tmp/encore-reaction.wav --expect laughter --expect-model ast-lora >"$scratch/result.json"
export PGHOST="$DB_HOST" PGUSER=encore_app PGDATABASE=encore PGSSLMODE=verify-full PGSSLROOTCERT="$scratch/rds.pem" PGPASSWORD="$password"
python3 deploy/aws-v1/verify.py "$scratch/result.json"
