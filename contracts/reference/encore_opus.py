"""Independent 16 kHz mono Opus chunks for the optional EMO1 transport."""
from array import array
import ctypes as c
import ctypes.util
from functools import lru_cache
import struct
import sys

RATE = 16_000
HOP = 320  # one 20 ms packet
MAX_PACKET = 1275
U16 = struct.Struct("!H")
APPLICATION_AUDIO = 2049
SET_BITRATE = 4002
GET_LOOKAHEAD = 4027


@lru_cache(maxsize=1)
def library():
    name = ctypes.util.find_library("opus")
    if not name:
        return None
    try:
        lib = c.CDLL(name)
    except OSError:
        return None
    ptr, integer, sample = c.c_void_p, c.c_int, c.POINTER(c.c_int16)
    for name, args, result in (
        ("opus_get_version_string", [], c.c_char_p),
        ("opus_encoder_create", [integer, integer, integer, c.POINTER(integer)], ptr),
        ("opus_encoder_destroy", [ptr], None),
        ("opus_encoder_ctl", [ptr, integer], integer),  # fixed args of variadic function
        ("opus_encode", [ptr, sample, integer, ptr, c.c_int32], c.c_int32),
        ("opus_decoder_create", [integer, integer, c.POINTER(integer)], ptr),
        ("opus_decoder_destroy", [ptr], None),
        ("opus_decode", [ptr, ptr, c.c_int32, sample, integer, integer], integer),
    ):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result
    return lib


def encode(pcm):
    lib = library()
    if lib is None:
        raise ValueError("Opus encoder unavailable")
    error, delay = c.c_int(), c.c_int()
    encoder = lib.opus_encoder_create(RATE, 1, APPLICATION_AUDIO, c.byref(error))
    if not encoder:
        raise ValueError(f"Opus encoder initialization failed ({error.value})")
    try:
        if (lib.opus_encoder_ctl(encoder, SET_BITRATE, c.c_int(24_000)) != 0
                or lib.opus_encoder_ctl(encoder, GET_LOOKAHEAD, c.byref(delay)) != 0
                or not 0 <= delay.value <= HOP):
            raise ValueError("unsupported Opus encoder configuration")
        samples = array("h")
        samples.frombytes(pcm)
        if sys.byteorder != "little":
            samples.byteswap()
        # Flush the encoder delay and pad the final packet to a whole hop.
        packets = (len(samples) + delay.value + HOP - 1) // HOP
        samples.extend([0] * (packets * HOP - len(samples)))
        source = (c.c_int16 * len(samples)).from_buffer(samples)
        output = bytearray(U16.pack(delay.value))
        packet = c.create_string_buffer(MAX_PACKET)
        for pos in range(0, len(samples), HOP):
            block = c.cast(c.byref(source, 2 * pos), c.POINTER(c.c_int16))
            n = lib.opus_encode(encoder, block, HOP, packet, MAX_PACKET)
            if n <= 0:
                raise ValueError(f"Opus encode failed ({n})")
            output.extend(U16.pack(n))
            output.extend(packet.raw[:n])
        return bytes(output)
    finally:
        lib.opus_encoder_destroy(encoder)


def decode(payload, samples):
    lib = library()
    if lib is None or len(payload) < U16.size:
        raise ValueError("missing Opus decoder or header")
    delay, = U16.unpack_from(payload)
    if delay > HOP:
        raise ValueError("invalid Opus lookahead")
    count = (samples + delay + HOP - 1) // HOP
    pos = U16.size
    error = c.c_int()
    decoder = lib.opus_decoder_create(RATE, 1, c.byref(error))
    if not decoder:
        raise ValueError(f"Opus decoder initialization failed ({error.value})")
    try:
        output = array("h")
        block = (c.c_int16 * HOP)()
        for _ in range(count):
            if pos + U16.size > len(payload):
                raise ValueError("truncated Opus chunk")
            n, = U16.unpack_from(payload, pos)
            pos += U16.size
            if not 0 < n <= MAX_PACKET or pos + n > len(payload):
                raise ValueError("invalid Opus packet length")
            if lib.opus_decode(decoder, payload[pos:pos+n], n, block, HOP, 0) != HOP:
                raise ValueError("invalid 20 ms Opus packet")
            output.frombytes(bytes(block))
            pos += n
        if pos != len(payload):
            raise ValueError("unexpected trailing Opus bytes")
        output = output[delay:delay+samples]
        if sys.byteorder != "little":
            output.byteswap()
        return output.tobytes()
    finally:
        lib.opus_decoder_destroy(decoder)
