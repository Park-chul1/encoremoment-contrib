# Camera preprocessing and frame diagnostics

The desktop camera decodes its source, selects frames at the recorder's cadence, then converts and scales them. The recorder and the analysis preview share the selected frames. A fast camera feeds at most 10 frames per second through color conversion. Slower cameras keep their native timing.

## Reproduce the preprocessing comparison

Run `python3 client/tools/bench_camera_preprocess.py` with FFmpeg, GStreamer and PyGObject installed. The benchmark feeds six seconds of timestamped YUY2 frames from a predecoded fixture through both pipeline orders. It compares every output timestamp, duration and pixel digest. The timings are median process CPU time over six runs following a warm-up.

| Input | Frames entering conversion, before → after | Matching output frames | CPU ms per 6 s, before → after |
| --- | ---: | ---: | ---: |
| 1280 × 720 at 30 fps | 180 → 61 | 61 | 348.6 → 122.8 |
| 1920 × 1080 at 30 fps | 180 → 61 | 61 | 454.3 → 159.5 |
| 640 × 360 at 25 fps | 150 → 61 | 61 | 6.0 → 4.3 |
| 640 × 360 at 5 fps | 30 → 30 | 30 | 3.3 → 2.9 |
| 640 × 360 at 10 fps | 60 → 60 | 60 | 3.4 → 3.8 |

These Linux measurements cover the in-process preprocessing pipeline. The live camera driver, VP8 encoder, transport and inference run outside this benchmark.

## Check a frame during a live session

Turn on the microphone and camera, then expand **Camera diagnostics** on the recording screen. The left preview follows the webcam. The right preview shows the local source frame matched to the detector's latest receipt by camera generation and capture timestamp. With WebP or JPEG, the preview shows the image before lossy encoding. Capture-to-reply time includes the wait for the paired audio and the detector's diagnostic response. A receipt confirms that the paired image arrived, independently of whether the face worker used it.

The desktop keeps up to eight recent uploads in memory while the panel is visible. Older detectors without receipt fields leave the confirmed view waiting. Closing the panel clears the images.
