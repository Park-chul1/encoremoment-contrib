# Using earlier audience reactions to assist capture

Proposed experiment. Start with one known media edition and an offline replay before enabling live signals.

## Build the timeline

The desktop player already publishes playback anchors. Its local content_identity currently hashes the absolute path. Give the experiment fixture an edition ID shared by all machines. For a wider release use a provider ID plus cut/version, or a cached file-content digest. Different cuts get separate maps. Map capture time to playback time with the active anchor and epoch. Ignore pauses, stale anchors and intervals crossed by a seek.

Count each distinct session once per two-second bin it actually watched. Count baseline reaction onsets separately using their capture timestamps mapped to that bin. Keep pre-roll and post-roll out of the numerator. Store counts, exposure and map version. Smooth adjacent bins for reaction delay and shrink sparse rates toward the title-wide baseline. Require minimum exposure before applying a boost. Start with a frozen map and exclude assisted detections from its training data.

## Apply the prior

Load the edition map once per session. V1 can cache it beside the fusion state. V2 can read the same read-only file offline. Use a time-indexed array so no database call enters the inference loop. Preserve the strong-audio trigger. In RollingFusion.push, keep the current paired audio/face floor and lower only the accumulated evidence target in supported bins. Cap the reduction (try 10% and 20% offline). A quiet room cannot trigger on history alone. Keep release rules unchanged. Emit the existing OPEN, UPDATE and FINAL lifecycle on the capture clock. Log decision reason and map version separately for replay. Missing map or invalid timing uses the original rules.

## Validate and roll out

Split by viewing session before building the map. Replay the same held-out streams with and without assistance and human-mark the true reaction intervals, including quiet viewers at popular scenes. Compare event recall at matched false clips per hour, added clips, and p95 OPEN latency. Check cold starts, seeks, pauses, repeated playback, dropped sensors, different edits and reconnect retries. Ship first in shadow mode, then opt in only if recall improves within an agreed false-clip budget.
