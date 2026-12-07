# Single-GPU deployment trial

Use the [Compose inference image and trusted release bundle](../README.md#run-the-two-real-models) on an existing GPU-enabled test cluster. Prepare a dedicated namespace, a default StorageClass, a compatible NVIDIA driver, container runtime and device plugin. Load the same image into the node’s container runtime or deploy its registry digest via a Kustomize overlay. A local tag must resolve to the same image ID that passed Compose. The manifests request one GPU and run one server replica because live sessions and cursors are process-local.

## Stage assets and start

Run from the repository root against the intended Kubernetes context. Set `ENCORE_NS` to the existing test namespace, and use the same bundle and trusted manifest hash as in Compose. The staging Pod reserves one GPU while the volume is populated, so a StorageClass using WaitForFirstConsumer binds the volume in a GPU-capable topology. For a repeat trial on a single-GPU host, first scale the previous test Deployment to zero and wait for its Pod to terminate. This stops its live sessions.

```sh
kubectl config current-context
kubectl get nodes -o 'custom-columns=NAME:.metadata.name,GPUS:.status.allocatable.nvidia\.com/gpu'
kubectl -n "$ENCORE_NS" apply -f deploy/k8s/models-pvc.yaml -f deploy/k8s/stage-models.yaml
kubectl -n "$ENCORE_NS" wait --for=condition=Ready pod/encore-stage-models --timeout=120s
: "${ENCORE_MANIFEST_SHA256:?set the trusted SHA-256 for this release}"
kubectl -n "$ENCORE_NS" exec encore-stage-models -- mkdir -p "/bundle/$ENCORE_MANIFEST_SHA256"
tar -C "$ENCORE_MODEL_BUNDLE" -cf - models reports/model-sha256.txt | \
  kubectl -n "$ENCORE_NS" exec -i encore-stage-models -- tar -xf - -C "/bundle/$ENCORE_MANIFEST_SHA256"
kubectl -n "$ENCORE_NS" delete pod encore-stage-models --wait
kubectl -n "$ENCORE_NS" create configmap encore-model-release \
  --from-literal="manifest-sha256=$ENCORE_MANIFEST_SHA256" --dry-run=client -o yaml | \
  kubectl -n "$ENCORE_NS" apply -f -
kubectl -n "$ENCORE_NS" apply -k deploy/k8s
kubectl -n "$ENCORE_NS" rollout status deployment/encore-server --timeout=4m
kubectl -n "$ENCORE_NS" port-forward svc/encore-server 8876:8765
```

Each release occupies its own checksum-named directory on the model PVC. This keeps files from older model versions out of the active bundle and allows switching back to an already staged digest. Only the staging Pod writes to the volume. The server uses its read-only mount, a capped ephemeral `/tmp`, an internal Service, and a NetworkPolicy denying pod ingress for this port-forward trial. Run the following checks in a separate terminal.

```sh
curl -fsS http://127.0.0.1:8876/readyz
.venv/bin/python deploy/smoke.py --server ws://127.0.0.1:8876 --wav "$REACTION_WAV" --expect laughter
kubectl -n "$ENCORE_NS" get pods -l app=encore-server -o jsonpath='{.items[0].status.containerStatuses[0].imageID}'
```

## Fine-tuned V1 profile

Use the `encoremoment-server:v1` [Compose image and model folder](../README.md#run-the-fine-tuned-v1-profile-on-a-gpu). Load the image on the GPU node or substitute its registry digest. These manifests use one GPU for AST and ConvNeXt; YuNet runs on the CPU. The optional history overlay reads the pre-migrated PostgreSQL DSN from the same Secret described below.

Stage the assembled folder in its own versioned directory. For example, `ENCORE_V1_RELEASE=em11-server-v1` names the notebook 4 + 5 model set. Use a new release directory for new weights; the server verifies the hashes recorded in its profile. In the staging Pod setup above, set `ENCORE_NS`, apply the PVC and staging Pod and wait for the Pod to be ready. Then run the following commands in place of the baseline manifest and `models/` copy:

```sh
export ENCORE_V1_RELEASE=em11-server-v1
kubectl -n "$ENCORE_NS" exec encore-stage-models -- mkdir "/bundle/$ENCORE_V1_RELEASE"
tar -C "$ENCORE_MODEL_BUNDLE" -cf - . | \
  kubectl -n "$ENCORE_NS" exec -i encore-stage-models -- tar -xf - -C "/bundle/$ENCORE_V1_RELEASE"
kubectl -n "$ENCORE_NS" delete pod encore-stage-models --wait
kubectl -n "$ENCORE_NS" create configmap encore-v1-release \
  --from-literal="directory=$ENCORE_V1_RELEASE" --dry-run=client -o yaml | kubectl -n "$ENCORE_NS" apply -f -
kubectl -n "$ENCORE_NS" apply -k deploy/k8s-v1
kubectl -n "$ENCORE_NS" rollout status deployment/encore-server --timeout=4m
kubectl -n "$ENCORE_NS" port-forward svc/encore-server 8876:8765
```

Use `deploy/k8s-v1-history` in the apply command for persistent FINAL metadata. After changing the ConfigMap for an existing Deployment, restart the Deployment to select the new release. Run the [V1 smoke command](../README.md#run-the-fine-tuned-v1-profile-on-a-gpu) in another terminal.

## Record the outcome

| Check | Observation to record |
|---|---|
| Ready and infer | Cluster/client versions, image digest, manifest hash, GPU compute startup log, session ID, expected and actual FINAL |
| Retry | The smoke fixture retries controls and audio and replays after the final cursor. Capture its JSON or exception. |
| Dependencies | A missing GPU leaves the Pod pending or fails the GPU compute check. An incorrect model checksum exits before readiness. A missing PVC prevents startup. |
| Restart | In history mode, read the FINAL, restart the Deployment, reestablish port-forward, and verify the same event ID appears once. Live replay cursors remain in memory. |
| Stop | Scale the dedicated Deployment to zero and verify the Pod and its temporary volume are removed. The asset PVC, the optional history outbox PVC and external PostgreSQL records survive. |

To enable the archive, supply a pre-migrated PostgreSQL database, inject its DSN through Secret `encore-history` key `database-url`, and run `kubectl -n "$ENCORE_NS" apply -k deploy/k8s-history` for this and subsequent deployments. A running server recovering queued FINALs can stay alive during a database outage. The readiness probe holds it out of service until the archive recovers. The overlay sets `ENCORE_HISTORY=1` and mounts a dedicated ReadWriteOnce PVC at `/var/lib/encore`. The server writes `history-outbox.sqlite3` and its SQLite sidecar files there as UID 10001. Select a filesystem StorageClass that supports SQLite locking, the Pod’s fsGroup 10001, and the GPU node’s topology. Keep this claim when restarting or replacing the Pod. A verified TLS connection also needs the CA mounted at the DSN path. Restart the Deployment after ConfigMap/Secret changes. The deployed server runs inference in its process and launches a local face worker. The AWS deployment instead hands scoring to a separate GPU worker through Redis Streams ([deploy/aws-v1](../aws-v1/README.md)).
