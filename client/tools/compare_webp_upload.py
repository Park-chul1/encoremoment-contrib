"""Measure V1 application-message bytes and decoded RGB PSNR at a fixed sampling rate.

Run from the repository root with FFmpeg, Pillow (WebP) and libopus installed:
    python client/tools/compare_webp_upload.py [video-with-audio ...]

Each clip uses its first 12 seconds. The clock and session ID are fixed across
codec settings. This is an offline comparison; it doesn't exercise a network,
change the shipping Q87 encoder, or run the reaction models.
"""
import argparse
import hashlib
import io
import json
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageChops, features

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "client"))
from encore_client.session.contract import encode_audio_frame, opus_available

WIDTH, HEIGHT = 320, 180
HOP_MS = 480
SAMPLES_PER_MS = 16
FRAME_BYTES = WIDTH * HEIGHT * 3
QUALITIES = (87, 80, 75)


def decode(video, folder):
    pcm_path, rgb_path = folder / "audio.pcm", folder / "video.rgb"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-filter_threads", "1", "-i", str(video),
        "-map", "0:a:0", "-t", "12", "-af", "aresample=16000:async=1:first_pts=0",
        "-ac", "1", "-f", "s16le", str(pcm_path),
        "-map", "0:v:0", "-t", "12", "-vf", "fps=25/12:start_time=0,scale=320:180",
        "-pix_fmt", "rgb24", "-threads", "1", "-f", "rawvideo", str(rgb_path),
    ], check=True)
    return pcm_path.read_bytes(), rgb_path.read_bytes()


def webp_sample(rgb, quality):
    source = Image.frombytes("RGB", (WIDTH, HEIGHT), rgb)
    encoded = io.BytesIO()
    source.save(encoded, format="WEBP", quality=quality, method=4)
    with Image.open(encoded) as decoded:
        errors = ImageChops.difference(source, decoded.convert("RGB")).histogram()
    squared_error = sum((i % 256) ** 2 * n for i, n in enumerate(errors))
    return encoded.getbuffer().nbytes, squared_error


def compare(video):
    with tempfile.TemporaryDirectory() as folder:
        pcm, frames = decode(video, Path(folder))
    if len(pcm) < 2 or len(frames) < FRAME_BYTES or len(frames) % FRAME_BYTES:
        raise ValueError(f"no complete media in {video}")

    image_bytes = dict.fromkeys(QUALITIES, 0)
    errors = dict.fromkeys(QUALITIES, 0)
    packet_count = image_count = opus_bytes = overhead = 0
    offset = next_image = 0
    while offset < len(pcm):
        duration_ms = 495 if packet_count == 0 else HOP_MS
        chunk = pcm[offset:offset + duration_ms * SAMPLES_PER_MS * 2]
        # The desktop sends at most the latest sampled frame within a chunk.
        end_sample = (offset + len(chunk)) // 2
        latest = None
        while next_image * HOP_MS * SAMPLES_PER_MS < end_sample and (next_image + 1) * FRAME_BYTES <= len(frames):
            latest = next_image
            next_image += 1
        # The microphone and camera controls use sequence numbers 0 and 1.
        header = dict(schema="encore.v1", kind="audio_chunk", session_id="compatibility-test",
                      seq=2 + packet_count, capture_ms=10_000_000 + offset // 32, generation=1,
                      chunk=packet_count, sample_rate=16000, channels=1, encoding="pcm_s16le",
                      samples=len(chunk) // 2, aec="off")
        audio_frame = encode_audio_frame(header, chunk, opus=True)
        header_size = 8 + struct.unpack_from("!I", audio_frame, 4)[0]
        overhead += header_size
        opus_bytes += len(audio_frame) - header_size
        if latest is not None:
            image_count += 1
            overhead += struct.calcsize("!4sIQI")  # EMW1 image envelope
            rgb = frames[latest * FRAME_BYTES:(latest + 1) * FRAME_BYTES]
            for q in QUALITIES:
                size, error = webp_sample(rgb, q)
                image_bytes[q] += size
                errors[q] += error
        offset += len(chunk)
        packet_count += 1

    if not image_count:
        raise ValueError(f"no camera samples in the audio interval of {video}")
    baseline = image_bytes[87] + opus_bytes + overhead
    rows = []
    for q in QUALITIES:
        total = image_bytes[q] + opus_bytes + overhead
        mse = errors[q] / (image_count * FRAME_BYTES)
        rows.append(dict(quality=q, image_bytes=image_bytes[q], message_bytes=total,
                         saving_pct=round(100 * (1 - total / baseline), 2),
                         rgb_psnr_db=round(10 * math.log10(255 ** 2 / mse), 2) if mse else None))
    return dict(clip=video.name, seconds=len(pcm) / 32000,
                decoded_pcm_sha256=hashlib.sha256(pcm).hexdigest(),
                decoded_rgb_sha256=hashlib.sha256(frames).hexdigest(),
                audio_packets=packet_count, paired_images=image_count,
                opus_bytes=opus_bytes, message_header_bytes=overhead, results=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", type=Path, nargs="*", default=[ROOT / "samples/clips/clip_001_ready.mp4"])
    args = parser.parse_args()
    if not (features.check("webp") and opus_available()):
        parser.error("WebP and libopus are required")
    print(json.dumps([compare(video) for video in args.videos], indent=2))


if __name__ == "__main__":
    main()
