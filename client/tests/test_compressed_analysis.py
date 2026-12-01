"""Exercise the negotiated desktop upload across the session and face worker boundary."""
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, features

from encore_client.session.contract import decode_audio_frame, encode_audio_frame, opus_available
from encore_client.session.session import Session
from encore_server.server import EncoreServer
from encore_server.session import ServerSession
from encore_server.vision import decode_face_image, unpack_pair


@pytest.mark.skipif(not opus_available(), reason="requires libopus")
def test_independent_opus_chunks_preserve_sample_alignment():
    # A random, band-limited signal has a distinctive cross-correlation peak.
    rng = np.random.default_rng(42)
    for count in (1, 319, 320, 321, 7680, 7920, 16000):
        samples = np.interp(np.arange(count), np.arange(0, count, 8),
                            rng.integers(-16000, 16000, len(range(0, count, 8)))).astype("<i2")
        header = dict(kind="audio_chunk", samples=count, sample_rate=16000)
        frame = encode_audio_frame(header, samples.tobytes(), opus=True)
        restored_header, raw = decode_audio_frame(frame)
        assert restored_header == header and len(raw) == 2 * count
        if count >= 7680:
            y = np.frombuffer(raw, dtype="<i2").astype(float)
            corr = np.correlate(y[1000:2500], samples[1050:2450].astype(float), "valid")
            assert abs(corr.argmax() - 50) <= 1
            assert len(frame) < len(raw) // 4
        for broken in (frame[:-1], frame + b"x"):
            with pytest.raises(ValueError):
                decode_audio_frame(broken)


@pytest.mark.skipif(not (features.check("webp") and opus_available()), reason="requires WebP and libopus")
@pytest.mark.parametrize("quality", [None, 80, 75])
def test_compressed_camera_audio_and_legacy_reconnect(quality):
    received, colors = [], []
    server = ServerSession("wire-test", lambda _: {}, face_model=lambda rgb: colors.append(rgb) or {"laugh": .5, "startled": .2})
    class Link:
        supports_face_webp = supports_face_jpeg = supports_audio_opus = True

        def send(self, data):
            if isinstance(data, bytes):
                received.append(data)
                server.on_audio(data)
                server._collect_face(grace=1)
            else:
                server.on_text(data)
            return True

    options = {} if quality is None else {"webp_quality": quality}
    session = Session("ws://unused", server.session_id, clock=lambda: 1000, camera_codec="webp", audio_codec="opus", **options)
    session._transport = link = Link()
    session._on_open()
    expected_quality = 87 if quality is None else quality
    assert any(row.get("codec") == f"webp-q{expected_quality}" for row in session.log.entries)
    session.set_sensor("microphone", True)
    session.set_sensor("camera", True)
    pixels = bytes((120, 100, 80)) * (320 * 90) + np.random.default_rng(4).bytes(320 * 90 * 3)
    expected_webp = io.BytesIO()
    Image.frombytes("RGB", (320, 180), pixels).save(expected_webp, format="WEBP", quality=expected_quality, method=4)
    session.camera_frame = lambda start, end: (1, end - 1, pixels)
    offers = [
        (True, True, True, b"EMW1"),   # both upgrades
        (True, True, False, b"EMW1"),  # compressed camera only
        (False, True, False, b"EMJ1"), # JPEG fallback
        (False, False, True, b"EMV1"), # compressed audio only
        (False, False, False, b"EMV1"),
    ]
    for i, (webp, jpeg, opus, magic) in enumerate(offers):
        link.supports_face_webp, link.supports_face_jpeg, link.supports_audio_opus = webp, jpeg, opus
        assert session.send_audio(bytes(15360), 1000 + 480 * i)
        assert received[-1][:4] == magic
        generation, _, image_bytes, data = unpack_pair(received[-1])
        if magic == b"EMW1":
            assert image_bytes == expected_webp.getvalue()
        assert generation == 1
        assert data.startswith(b"EMO1") == opus
        assert len(decode_audio_frame(data)[1]) == 15360
        assert len(colors[-1]) == len(pixels)
        assert max(abs(a - b) for a, b in zip(pixels[:3], colors[-1][:3])) <= 3
        assert session.log.entries[-1]["wire_bytes"] == len(received[-1])
    assert server.audio_chunks == len(offers) and not server.invalid

    app = EncoreServer(lambda _: {}, face_model=lambda _: [])
    response = SimpleNamespace(status_code=101, headers={})
    app.advertise_codecs(None, None, response)
    assert response.headers["X-Encore-Face-WebP"] == response.headers["X-Encore-Audio-Opus"] == "1"
    small = io.BytesIO()
    Image.new("RGB", (4, 2)).save(small, format="WEBP")
    with pytest.raises(ValueError):
        decode_face_image(small.getvalue(), "WEBP")
