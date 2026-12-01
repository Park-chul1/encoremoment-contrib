# V1 camera quality and upload size

The remote desktop profile requests WebP Q87 and 24 kbps mono Opus. To reduce bandwidth on a narrow connection, start the client with `--profile v1 --webp-quality 80`. Quality 75 is also available. This setting applies only when the peers negotiate WebP. JPEG uses its existing Q85 setting. Peers without a common compressed camera or audio codec still use RGB or PCM respectively.

## Measurements

Each input ran for 12 seconds at 320 × 180 with one camera sample per 480 ms. All three qualities use WebP method 4 and the same 25 encoded audio messages and 24 paired camera samples within each clip. The first microphone chunk spans 495 ms, followed by 480 ms hops. The first chunk pairs with its latest camera sample. The last chunk has no new camera sample.

| Input | WebP | Image bytes | Total binary message bytes | Reduction from Q87 | RGB PSNR (dB) |
|---|---:|---:|---:|---:|---:|
| Fixed portrait + laughter | 87 | 74,448 | 96,984 | — | 42.18 |
| Fixed portrait + laughter | 80 | 53,760 | 76,296 | 21.33% | 40.31 |
| Fixed portrait + laughter | 75 | 44,352 | 66,888 | 31.03% | 39.10 |
| Moving test pattern + tone | 87 | 82,856 | 124,976 | — | 27.46 |
| Moving test pattern + tone | 80 | 70,466 | 112,586 | 9.91% | 26.84 |
| Moving test pattern + tone | 75 | 63,374 | 105,494 | 15.59% | 27.41 |

The offline comparison counts encoded WebSocket binary message bodies. Six independent loopback sessions using the desktop client and server measured exactly the same totals as the six rows above. Each session delivered 25 audio messages, 24 paired images and zero drops. Fixed audio and face scores exercised the five EM-11 OPEN and FINAL signals in each session. Each portrait row includes 16,449 B of Opus data, and each pattern row includes 36,033 B. Each row includes 6,087 B of application headers with a fixed session ID and capture clock. WebSocket framing, control messages, TLS, TCP/IP and retries are excluded. [PR #86](https://github.com/SWE-encore/encoremoment/pull/86) also measured 96,984 B for Q87 over loopback on the portrait.

The camera cadence and audio quality stay unchanged at Q80 and Q75. RGB PSNR describes pixel distortion. The measurements do not establish how accurately the EM-11 face model recognises an expression at either quality. Keep Q87 as the default until evaluation with the V1 model weights and moving reaction recordings covers that question. Comparing raw media from the two rows across clips would also change the audio source.

## Reproduce

With FFmpeg on the path, Pillow with WebP support and a system libopus, run:

```sh
python client/tools/compare_webp_upload.py
python client/tools/compare_webp_upload.py /path/to/encore-load-12s.mkv
```

The first command uses the checked-in moving test pattern, `samples/clips/clip_001_ready.mp4`. The second uses the same optional fixture as PR #86, FEI `100b.jpg` with Deeply `O5E1_12_7_1_29_0_0_0.wav` delayed by 2.5 s (container SHA-256 `362cd380ba896172cacadbb0712db2a397cb4a6c7c0f4d9cc8527a6670fe9c01`). The fixture is not distributed with the repository. Both commands print decoded-input hashes, Opus bytes, application-header bytes and per-quality results. Measurements above used FFmpeg 8.0.1, Pillow 12.1.1 and libwebp 1.5.0.
