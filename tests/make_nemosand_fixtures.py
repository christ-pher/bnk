#!/usr/bin/env python3
"""Writes the tiny GGUF fixtures for tests/test_nemosand.cpp (--gguf-only and
--config-only).

    python3 tests/make_nemosand_fixtures.py OUT_DIR

Produces, in OUT_DIR:
  nemosand-tiny-00001-of-00002.gguf   split shard 1: "shard1.weight" F32 [3][4], values 1..12
  nemosand-tiny-00002-of-00002.gguf   split shard 2: "shard2.weight" F32 [2][4], values 101..108
  nemosand-truncated.gguf             single shard: "truncated.weight" F32 [2][4] declared,
                                      but the file stops 4 bytes into the payload
  nemosand-manifest.json              valid version-1 manifest (small synthetic shapes:
                                      E=8, n_cols=24, row_dim=768, kv 32x768, gate 3x8,
                                      recipient vocab 20, donor vocab 16) plus the
                                      nemosand-*.gguf/.json/.bin fixtures it references
                                      and one nemosand-manifest-<case>.json per rejection

Stdlib only (manual GGUF v3 writing, 32-byte alignment), so the fixtures are
deterministic and need neither gguf-py nor numpy.
"""
import argparse
import copy
import json
import struct
from pathlib import Path

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
ALIGN = 32

GGUF_TYPE_UINT16 = 2
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_FLOAT64 = 12

GGML_TYPE_F32 = 0
GGML_TYPE_Q8_0 = 8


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
        elif vtype == GGUF_TYPE_FLOAT32:
            hdr += struct.pack("<f", float(val))
        elif vtype == GGUF_TYPE_FLOAT64:
            hdr += struct.pack("<d", float(val))
        elif vtype == GGUF_TYPE_STRING:
            hdr += pack_str(str(val))
        elif vtype == GGUF_TYPE_ARRAY:
            elem_type, values = val
            hdr += struct.pack("<I", elem_type)
            hdr += struct.pack("<Q", len(values))
            for v in values:
                if elem_type == GGUF_TYPE_STRING:
                    hdr += pack_str(str(v))
                elif elem_type == GGUF_TYPE_UINT32:
                    hdr += struct.pack("<I", int(v))
                else:
                    raise ValueError(elem_type)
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

    # ---- --config-only fixtures ---------------------------------------------
    # Shapes: E=8, streams=3, ngram=4, heads=8, head_dim=32 -> 24 cols / 768 wide;
    # recipient vocab 20 tokens, donor vocab 16 tokens. Table: Q8_0 (34 bytes per
    # 32 values) 512 rows of head_dim=32 at row_base 1000.
    recipient_tokens = [f"<t{i}>" for i in range(20)]
    donor_tokens = [f"<d{i}>" for i in range(16)]

    def recipient_gguf(path, tokens, name):
        write_gguf(
            path,
            [
                ("general.architecture", GGUF_TYPE_STRING, "nemochonk"),
                ("general.name", GGUF_TYPE_STRING, name),
                ("nemochonk.embedding_length", GGUF_TYPE_UINT32, 8),
                ("nemochonk.block_count", GGUF_TYPE_UINT32, 4),
                ("nemochonk.vocab_size", GGUF_TYPE_UINT32, 20),
                ("nemochonk.wide.streams", GGUF_TYPE_UINT32, 3),
                ("nemochonk.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT64, 1e-5),
                ("tokenizer.ggml.model", GGUF_TYPE_STRING, "gpt2"),
                ("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, tokens)),
                ("tokenizer.ggml.bos_token_id", GGUF_TYPE_UINT32, 1),
                ("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, 2),
                ("tokenizer.ggml.padding_token_id", GGUF_TYPE_UINT32, 2),
            ],
            [("token_embd.weight", (20, 8), GGML_TYPE_F32, f32([0.0] * 160))],
        )

    recipient_gguf(out / "nemosand-recipient.gguf", recipient_tokens, "nemosand-test-recipient")
    recipient_gguf(out / "nemosand-recipient-copy.gguf", recipient_tokens, "nemosand-test-recipient-copy")
    recipient_gguf(out / "nemosand-recipient-other.gguf", [f"<x{i}>" for i in range(20)],
                   "nemosand-test-recipient-other")

    write_gguf(
        out / "nemosand-donor.gguf",
        [
            ("general.architecture", GGUF_TYPE_STRING, "deepseek41"),
            ("tokenizer.ggml.model", GGUF_TYPE_STRING, "llama"),
            ("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, donor_tokens)),
        ],
        [("token_embd.weight", (16, 8), GGML_TYPE_F32, f32([0.0] * 128))],
    )

    q8_row_bytes = 32 // 32 * 34
    write_gguf(
        out / "nemosand-table.gguf",
        [("general.architecture", GGUF_TYPE_STRING, "deepseek41-engram")],
        [
            ("blk.1.engram_embed.weight", (512, 32), GGML_TYPE_Q8_0, bytes(512 * q8_row_bytes)),
            ("bad_type.weight", (2, 768), GGML_TYPE_F32, f32([0.0] * (2 * 768))),
            ("bad_shape.weight", (10, 256), GGML_TYPE_Q8_0, bytes(10 * (256 // 32 * 34))),
        ],
    )

    offsets0 = [1000 + 10 * j for j in range(24)]
    primes0 = [11 + j for j in range(24)]
    offsets1 = [2000 + 10 * j for j in range(24)]
    primes1 = [11 + j for j in range(24)]
    multipliers0 = [1001, 2002, 3003, 4004]
    multipliers1 = [5005, 6006, 7007, 8008]

    def meta(**over):
        m = {
            "ple_layers": [1, 14],
            "layer_multipliers_u64": multipliers0 + multipliers1,
            "layer_multipliers": ["9999"] * 8,  # decoys: the _u64 array must win
            "head_offsets": offsets0 + offsets1,
            "head_vocab_sizes": primes0 + primes1,
            "kv_gate_info": {"rows": 1, "cols": 1},  # donor-side distractor, must be ignored
        }
        m.update(over)
        return m

    def write_meta(name, **over):
        (out / name).write_text(json.dumps(meta(**over)))

    write_meta("nemosand-meta.json")
    badrow_offsets = offsets0 + offsets1
    badrow_offsets[0] = 999  # below row_base 1000
    write_meta("nemosand-meta-badrow.json", head_offsets=badrow_offsets)
    write_meta("nemosand-meta-badlayer.json", ple_layers=[14, 1])
    strings_meta = meta(layer_multipliers=[str(v) for v in multipliers0 + multipliers1])
    del strings_meta["layer_multipliers_u64"]
    (out / "nemosand-meta-strings.json").write_text(json.dumps(strings_meta))
    overflow_meta = copy.deepcopy(strings_meta)
    overflow_meta["layer_multipliers"] = ["18446744073709551616"] + overflow_meta["layer_multipliers"][1:]
    (out / "nemosand-meta-overflow.json").write_text(json.dumps(overflow_meta))
    # Numeric 2^53+1 as a JSON number: the C++ Json parser stores it as a
    # double, where it rounds to 2^53, so the loader must reject it outright
    # (the exact value is only available in string form).
    write_meta("nemosand-meta-numoverflow.json",
               layer_multipliers_u64=[9007199254740993] + (multipliers0 + multipliers1)[1:])
    stringmax_meta = copy.deepcopy(strings_meta)
    stringmax_meta["layer_multipliers"] = ["18446744073709551615"] + stringmax_meta["layer_multipliers"][1:]
    (out / "nemosand-meta-stringmax.json").write_text(json.dumps(stringmax_meta))

    def int64s(values):
        return struct.pack(f"<{len(values)}q", *values)

    token_map = [i % 16 for i in range(20)]
    token_map[5] = -1  # an unmapped recipient token is allowed
    (out / "nemosand-token-map.bin").write_bytes(int64s(token_map))
    bad_map = list(token_map)
    bad_map[3] = 16  # == donor vocab size: out of range
    (out / "nemosand-token-map-bad.bin").write_bytes(int64s(bad_map))
    (out / "nemosand-token-map-short.bin").write_bytes(int64s(token_map[:19]))
    (out / "nemosand-kv.bin").write_bytes(bytes(32 * 768 * 2))
    (out / "nemosand-kv-short.bin").write_bytes(bytes(100))
    (out / "nemosand-gate.bin").write_bytes(f32([0.0] * (3 * 8)))
    (out / "nemosand-bridge.py").write_text("# dummy bridge script for the config fixtures\n")

    manifest = {
        "version": 1,
        "layer": 1,
        "table": {"path": "nemosand-table.gguf", "tensor": "blk.1.engram_embed.weight",
                  "row_base": 1000, "format": "auto"},
        "hash": {"metadata": "nemosand-meta.json", "metadata_layer": 1, "slot": 0,
                 "ngram": 4, "heads": 8, "head_dim": 32, "pad_id": 2, "pad_mapped": 2,
                 "window": 8, "mode": "true", "shuffle_seed": 42},
        "tokenizer": {"recipient_gguf": "nemosand-recipient.gguf", "donor_gguf": "nemosand-donor.gguf",
                      "token_map": "nemosand-token-map.bin", "token_map_size": 20,
                      "token_map_endian": "little", "bridge": ["python3", "nemosand-bridge.py"]},
        "adapter": {"kv": "nemosand-kv.bin", "kv_format": "f16", "kv_rows": 32, "kv_cols": 768,
                    "gate": "nemosand-gate.bin", "gate_format": "f32",
                    "gate_rows": 3, "gate_cols": 8, "endian": "little"},
        "runtime": {"enabled": True, "alpha": 0.8, "tau": 0.05, "smooth_temp": 0.0,
                    "keep": 1.0, "rms_eps": 1e-5, "stream_mask": [0, 0, 1],
                    "think_bridge_mode": 0},
    }

    def write_manifest(name, mutate):
        m = copy.deepcopy(manifest)
        mutate(m)
        (out / name).write_text(json.dumps(m))

    (out / "nemosand-manifest.json").write_text(json.dumps(manifest))
    write_manifest("nemosand-manifest-missing.json", lambda m: m["table"].update(path="missing-table.gguf"))
    write_manifest("nemosand-manifest-badtype.json", lambda m: m["table"].update(tensor="bad_type.weight"))
    write_manifest("nemosand-manifest-badshape.json", lambda m: m["table"].update(tensor="bad_shape.weight"))
    write_manifest("nemosand-manifest-fmt.json", lambda m: m["table"].update(format="mxfp4"))
    write_manifest("nemosand-manifest-adapter-shape.json", lambda m: m["adapter"].update(kv_rows=31))
    write_manifest("nemosand-manifest-adapter-bytes.json", lambda m: m["adapter"].update(kv="nemosand-kv-short.bin"))
    write_manifest("nemosand-manifest-badrow.json", lambda m: m["hash"].update(metadata="nemosand-meta-badrow.json"))
    write_manifest("nemosand-manifest-tokenmap-size.json",
                   lambda m: m["tokenizer"].update(token_map="nemosand-token-map-short.bin"))
    write_manifest("nemosand-manifest-tokenmap-range.json",
                   lambda m: m["tokenizer"].update(token_map="nemosand-token-map-bad.bin"))
    write_manifest("nemosand-manifest-strings.json", lambda m: m["hash"].update(metadata="nemosand-meta-strings.json"))
    write_manifest("nemosand-manifest-meta-layer.json",
                   lambda m: m["hash"].update(metadata="nemosand-meta-badlayer.json"))
    write_manifest("nemosand-manifest-meta-overflow.json",
                   lambda m: m["hash"].update(metadata="nemosand-meta-overflow.json"))
    write_manifest("nemosand-manifest-meta-numoverflow.json",
                   lambda m: m["hash"].update(metadata="nemosand-meta-numoverflow.json"))
    write_manifest("nemosand-manifest-meta-stringmax.json",
                   lambda m: m["hash"].update(metadata="nemosand-meta-stringmax.json"))
    write_manifest("nemosand-manifest-rowbase-big.json",
                   lambda m: m["table"].update(row_base=9007199254740993))
    write_manifest("nemosand-manifest-rms.json", lambda m: m["runtime"].update(rms_eps=2e-5))
    write_manifest("nemosand-manifest-keep.json", lambda m: m["runtime"].update(keep=0.5))

    def disable(m):
        # Every referenced file missing, and the remaining runtime fields
        # invalid on purpose: a disabled manifest must still load as inactive.
        m["table"]["path"] = "missing/table.gguf"
        m["hash"]["metadata"] = "missing/meta.json"
        m["tokenizer"].update(recipient_gguf="missing/r.gguf", donor_gguf="missing/d.gguf",
                              token_map="missing/map.bin", bridge=["python3", "missing/bridge.py"])
        m["adapter"].update(kv="missing/kv.bin", gate="missing/gate.bin")
        m["runtime"].update(think_bridge_mode=99, keep=0.5, rms_eps=7.0, stream_mask=[2.0, -1.0, 0.0])

    def disabled(m):
        disable(m)
        m["runtime"]["enabled"] = False

    def alpha0(m):
        disable(m)
        m["runtime"]["alpha"] = 0.0

    write_manifest("nemosand-manifest-disabled.json", disabled)
    write_manifest("nemosand-manifest-alpha0.json", alpha0)

    print("wrote nemosand fixtures to", out)


if __name__ == "__main__":
    main()
