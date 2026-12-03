"""Measure CPU time for Encore's camera conversion and check frame equivalence.

Run from any directory with Python, PyGObject, GStreamer and FFmpeg installed.
Input decoding, correctness probes and frame hashing are outside the timed runs.
"""
import hashlib
import statistics
import subprocess
import time
from pathlib import Path

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst

CLIP = Path(__file__).resolve().parents[2] / "samples/clips/clip_001_ready.mp4"
CAPTURE_CAPS = "video/x-raw,format=I420,width=640,height=360,framerate=(fraction)[1/1,10/1]"
CONVERT = "videoconvert name=color ! videoscale"
RATE = "videorate name=cadence skip-to-first=true max-duplication-time=100000000"
ORDERS = (f"{CONVERT} ! {RATE}", f"{RATE} ! {CONVERT}")


def camera_frames(width, height):
    """Decode a small reusable pool in a raw webcam format before timing."""
    data = subprocess.check_output([
        "ffmpeg", "-v", "error", "-threads", "1", "-i", str(CLIP), "-frames:v", "16",
        "-vf", f"scale={width}:{height}", "-pix_fmt", "yuyv422", "-threads", "1",
        "-f", "rawvideo", "pipe:1",
    ])
    size = width * height * 2
    if len(data) != 16 * size:
        raise RuntimeError("Expected 16 complete YUY2 frames")
    frames = []
    for offset in range(0, len(data), size):
        buf = Gst.Buffer.new_allocate(None, size, None)
        buf.fill(0, data[offset:offset + size])
        frames.append(buf)
    return frames


def run(order, width, height, fps, frames, *, verify=False):
    sink = "appsink name=out sync=false" if verify else "fakesink sync=false"
    pipeline = Gst.parse_launch(
        f"appsrc name=src format=time block=true max-buffers=4 ! {order} ! {CAPTURE_CAPS} ! {sink}")
    pipeline.get_by_name("cadence").set_property("drop-only", fps <= 10)
    src = pipeline.get_by_name("src")
    src.set_property("caps", Gst.Caps.from_string(
        f"video/x-raw,format=YUY2,width={width},height={height},framerate={fps}/1,pixel-aspect-ratio=1/1"))
    converted = 0
    digest = hashlib.sha256()
    timestamps = []

    def count_input(_pad, _info):
        nonlocal converted
        converted += 1
        return Gst.PadProbeReturn.OK

    if verify:
        pipeline.get_by_name("color").get_static_pad("sink").add_probe(Gst.PadProbeType.BUFFER, count_input)
    start = time.process_time()
    try:
        pipeline.set_state(Gst.State.PLAYING)
        for index in range(fps * 6):
            frame = frames[index % len(frames)]
            # Give each frame its own timestamps while sharing immutable input pixels.
            buf = frame.copy_region(Gst.BufferCopyFlags.MEMORY, 0, frame.get_size())
            buf.pts = index * Gst.SECOND // fps
            buf.duration = (index + 1) * Gst.SECOND // fps - buf.pts
            if src.emit("push-buffer", buf) != Gst.FlowReturn.OK:
                raise RuntimeError("Failed to push a frame")
        src.emit("end-of-stream")
        if verify:
            output = pipeline.get_by_name("out")
            while (sample := output.emit("try-pull-sample", 3 * Gst.SECOND)) is not None:
                buf = sample.get_buffer()
                timestamps.append((buf.pts, buf.duration))
                digest.update(buf.extract_dup(0, buf.get_size()))
        message = pipeline.get_bus().timed_pop_filtered(8 * Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR)
        if message is None or message.type != Gst.MessageType.EOS:
            raise RuntimeError(message.parse_error()[0].message if message else "Timed out")
    finally:
        pipeline.set_state(Gst.State.NULL)
    return (time.process_time() - start) * 1000, converted, timestamps, digest.hexdigest()


def main():
    Gst.init(None)
    for width, height, fps in [(1280, 720, 30), (1920, 1080, 30), (640, 360, 25), (640, 360, 5), (640, 360, 10)]:
        frames = camera_frames(width, height)
        before, after = [run(order, width, height, fps, frames, verify=True) for order in ORDERS]
        if not before[2] or before[2:] != after[2:]:
            raise RuntimeError("Frame times or pixels changed")
        samples = {order: [] for order in ORDERS}
        for trial in range(7):
            for order in (ORDERS if trial % 2 == 0 else reversed(ORDERS)):
                cpu_ms, *_ = run(order, width, height, fps, frames)
                if trial:  # one warm-up per configuration
                    samples[order].append(cpu_ms)
        old, new = (statistics.median(samples[order]) for order in ORDERS)
        print(f"{width}x{height} {fps}fps: {before[1]} -> {after[1]} conversions, "
              f"{len(after[2])} identical output frames, CPU {old:.1f} -> {new:.1f} ms per 6s")


if __name__ == "__main__":
    main()
