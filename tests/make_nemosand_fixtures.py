#!/usr/bin/env python3
"""Writes the tiny GGUF fixtures for tests/test_nemosand.cpp (--gguf-only).

    python3 tests/make_nemosand_fixtures.py OUT_DIR

Produces, in OUT_DIR:
  nemosand-tiny-00001-of-00002.gguf   split shard 1: "shard1.weight" F32 [3][4], values 1..12
  nemosand-tiny-00002-of-00002.gguf   split shard 2: "shard2.weight" F32 [2][4], values 101..108
  nemosand-truncated.gguf             single shard: "truncated.weight" F32 [2][4] declared,
                                      but the file stops 4 bytes into the payload

Stdlib only (manual GGUF v3 writing, 32-byte alignment), so the fixtures are
deterministic and need neither gguf-py nor numpy.
"""
import argparse
import struct
from pathlib import Path

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
ALIGN = 32

GGUF_TYPE_UINT16 = 2
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_STRING = 8

GGML_TYPE_F32 = 0


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_gguf(path: Path, kv, tensors, truncate_payload_to: int | None = None):
    """kv: list[(key, type, value)]; tensors: list[(name, (rows, cols), ggml_type, bytes)]."""
    hdr = bytearray()
    hdr += GGUF_MAGIC
    hdr += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kv))
    for key, vtype, val in kv:
        hdr += pack_str(key)
        hdr += struct.pack("<I", vtype)
        if vtype == GGUF_TYPE_UINT16:
            hdr += struct.pack("<H", int(val))
        elif vtype == GGUF_TYPE_UINT32:
            hdr += struct.pack("<I", int(val))
        elif vtype == GGUF_TYPE_STRING:
            hdr += pack_str(str(val))
        else:
            raise ValueError(vtype)

    offset = 0
    t_offsets = []
    for name, dims, ggml_type, data in tensors:
        ne = list(reversed(dims))  # GGUF stores dims innermost first: ne[0] = cols, ne[1] = rows
        hdr += pack_str(name)
        hdr += struct.pack("<I", len(ne))
        for d in ne:
            hdr += struct.pack("<Q", d)
        hdr += struct.pack("<IQ", ggml_type, offset)
        t_offsets.append(offset)
        offset += (len(data) + ALIGN - 1) // ALIGN * ALIGN

    hdr += b"\x00" * ((ALIGN - len(hdr) % ALIGN) % ALIGN)

    with open(path, "wb") as f:
        f.write(hdr)
        for (_, _, _, data), off in zip(tensors, t_offsets):
            if truncate_payload_to is not None:
                f.write(data[:truncate_payload_to])  # header complete, payload cut short
                break
            f.write(data)
            f.write(b"\x00" * ((ALIGN - len(data) % ALIGN) % ALIGN))


def f32(values) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", nargs="?", default="build/test-fixtures/nemosand")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    write_gguf(
        out / "nemosand-tiny-00001-of-00002.gguf",
        [
            ("general.architecture", GGUF_TYPE_STRING, "bnk-test"),
            ("split.count", GGUF_TYPE_UINT16, 2),
            ("split.no", GGUF_TYPE_UINT16, 0),
        ],
        [("shard1.weight", (3, 4), GGML_TYPE_F32, f32([float(i) for i in range(1, 13)]))],
    )
    write_gguf(
        out / "nemosand-tiny-00002-of-00002.gguf",
        [
            ("general.architecture", GGUF_TYPE_STRING, "bnk-test"),
            ("split.count", GGUF_TYPE_UINT16, 2),
            ("split.no", GGUF_TYPE_UINT16, 1),
        ],
        [("shard2.weight", (2, 4), GGML_TYPE_F32, f32([float(i) for i in range(101, 109)]))],
    )
    write_gguf(
        out / "nemosand-truncated.gguf",
        [
            ("general.architecture", GGUF_TYPE_STRING, "bnk-test"),
            ("split.count", GGUF_TYPE_UINT16, 1),
            ("split.no", GGUF_TYPE_UINT16, 0),
        ],
        [("truncated.weight", (2, 4), GGML_TYPE_F32, f32([float(i) for i in range(201, 209)]))],
        truncate_payload_to=4,
    )
    print("wrote nemosand fixtures to", out)


if __name__ == "__main__":
    main()
