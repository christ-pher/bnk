"""Tests for the NemoSand causal UTF-8 suffix bridge (serve/nemosand_bridge.py).

The recipient and donor tokenizers are small synthetic byte-level vocabularies
(built with serve.tokenizer.Tokenizer), so the tests need no model weights.
They pin: different recipient subword splits of identical UTF-8 bytes giving
identical donor ids, control-token deadness and reset, empty byte suffixes,
invalid UTF-8, request validation (empty/overlong context, relative position),
context truncation at a large global position, statelessness across two
consecutive decode calls, and the manifest-driven subprocess protocol.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
TESTS = Path(__file__).resolve().parent
for p in (str(REPO), str(TESTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from serve.tokenizer import Tokenizer, bytes_to_unicode  # noqa: E402
from serve.nemosand_bridge import Bridge, BridgeError  # noqa: E402

BYTE_ENC = bytes_to_unicode()
BYTE_TOKENS = [BYTE_ENC[i] for i in range(256)]


def tok_bytes(data: bytes) -> str:
    """The byte-level token string spelling `data`."""
    return "".join(BYTE_ENC[b] for b in data)


class Vocabs:
    """Synthetic recipient/donor tokenizers with overlapping byte pieces."""

    def __init__(self):
        # Recipient ids 0..255 are single bytes; then multi-byte pieces.
        r_tokens = list(BYTE_TOKENS)
        self.r_ab = len(r_tokens); r_tokens.append(tok_bytes(b"ab"))
        self.r_bc = len(r_tokens); r_tokens.append(tok_bytes(b"bc"))
        self.r_abc = len(r_tokens); r_tokens.append(tok_bytes(b"abc"))
        self.r_hello = len(r_tokens); r_tokens.append(tok_bytes(b"hello"))
        self.r_empty = len(r_tokens); r_tokens.append("")
        self.r_ctrl = len(r_tokens); r_tokens.append("<ctrl>")
        r_types = [1] * (len(r_tokens) - 1) + [3]
        r_merges = [tok_bytes(b"a") + " " + tok_bytes(b"b"),
                    tok_bytes(b"ab") + " " + tok_bytes(b"c"),
                    tok_bytes(b"b") + " " + tok_bytes(b"c")]
        self.recipient = Tokenizer(r_tokens, r_merges, r_types,
                                   {"<ctrl>": self.r_ctrl}, "")

        d_tokens = list(BYTE_TOKENS)
        self.d_ab = len(d_tokens); d_tokens.append(tok_bytes(b"ab"))
        self.d_abc = len(d_tokens); d_tokens.append(tok_bytes(b"abc"))
        self.d_hello = len(d_tokens); d_tokens.append(tok_bytes(b"hello"))
        self.d_eacute = len(d_tokens); d_tokens.append(tok_bytes("é".encode()))
        self.d_ctrl = len(d_tokens); d_tokens.append("<dctrl>")
        d_types = [1] * (len(d_tokens) - 1) + [3]
        d_merges = [tok_bytes(b"a") + " " + tok_bytes(b"b"),
                    tok_bytes(b"ab") + " " + tok_bytes(b"c"),
                    tok_bytes(b"h") + " " + tok_bytes(b"e"),
                    tok_bytes(b"he") + " " + tok_bytes(b"l"),
                    tok_bytes(b"hel") + " " + tok_bytes(b"l"),
                    tok_bytes(b"hell") + " " + tok_bytes(b"o"),
                    tok_bytes("é".encode()[:1]) + " " + tok_bytes("é".encode()[1:])]
        self.donor = Tokenizer(d_tokens, d_merges, d_types,
                               {"<dctrl>": self.d_ctrl}, "")


@pytest.fixture(scope="module")
def v():
    return Vocabs()


def request(items, req_id=1):
    return {"id": req_id, "items": items}


def item(context, global_pos=0, pos=None):
    return {"pos": len(context) - 1 if pos is None else pos,
            "global_pos": global_pos, "context": list(context)}


def one(bridge, context, global_pos=0):
    return bridge.handle_request(request([item(context, global_pos)]))["items"][0]


def test_different_splits_same_utf8_give_same_donor_ids(v):
    bridge = Bridge(v.recipient, v.donor, window_tokens=8)
    # Recipient splits "abc" as [ab, c] and as [a, bc]: the UTF-8 bytes are
    # identical, so the donor ids must be identical too.
    a = one(bridge, [v.r_ab, 99])          # "ab" + "c"
    b = one(bridge, [97, v.r_bc])          # "a" + "bc"
    assert a == {"pos": 1, "global_pos": 0, "dead": False, "donor": [v.d_abc]}
    assert b["donor"] == [v.d_abc]
    # A donor token spanning a multi-byte character decodes across recipient
    # byte pieces: "é" arrives as its two UTF-8 bytes in recipient ids.
    e = one(bridge, [0xC3, 0xA9])
    assert e["donor"] == [v.d_eacute]


def test_control_current_is_dead_and_older_control_resets(v):
    bridge = Bridge(v.recipient, v.donor, window_tokens=8)
    dead = one(bridge, [v.r_ctrl])
    assert dead["dead"] is True and dead["donor"] == []
    # A control token older than the current one resets the suffix start:
    # only the pieces after it contribute bytes.
    alive = one(bridge, [v.r_ctrl, v.r_ab, 99])
    assert alive["dead"] is False and alive["donor"] == [v.d_abc]


def test_empty_byte_suffix_is_dead(v):
    bridge = Bridge(v.recipient, v.donor, window_tokens=8)
    assert one(bridge, [v.r_empty])["dead"] is True
    # An empty piece before real bytes contributes nothing but is not dead.
    got = one(bridge, [v.r_empty, v.r_ab])
    assert got["dead"] is False and got["donor"] == [v.d_ab]


def test_invalid_utf8_trimmed_not_fatal(v):
    # Byte pieces split multi-byte characters across tokens, so a causal
    # suffix can end mid-character (or be a lone invalid byte). The bridge
    # drops the incomplete bytes instead of failing the request.
    bridge = Bridge(v.recipient, v.donor, window_tokens=8)
    got = one(bridge, [255])               # a lone 0xFF byte is not valid UTF-8
    assert got["dead"] is True and got["donor"] == []
    got = one(bridge, [97, 0xC3])          # truncated multi-byte sequence
    assert got["dead"] is False and got["donor"] == [97]


def test_request_validation(v):
    bridge = Bridge(v.recipient, v.donor, window_tokens=3)
    with pytest.raises(BridgeError, match="empty"):
        bridge.handle_request(request([item([])]))
    with pytest.raises(BridgeError, match="window|overlong"):
        bridge.handle_request(request([item([97, 98, 99, 100])]))
    with pytest.raises(BridgeError, match="pos"):
        bridge.handle_request(request([item([97, 98], pos=0)]))   # pos must be len-1
    with pytest.raises(BridgeError, match="pos"):
        bridge.handle_request(request([item([97], pos=1)]))
    with pytest.raises(BridgeError):
        bridge.handle_request(request([item([10 ** 9])]))         # unknown recipient id
    with pytest.raises(BridgeError):
        bridge.handle_request({"items": []})                      # missing id
    with pytest.raises(BridgeError):
        bridge.handle_request(request([{"pos": 0, "context": [97]}]))  # no global_pos
    with pytest.raises(BridgeError):
        Bridge(v.recipient, v.donor, window_tokens=8, think_bridge_mode=1)
    with pytest.raises(BridgeError):
        Bridge(v.recipient, v.donor, window_tokens=0)


def test_large_global_pos_with_truncated_window(v):
    bridge = Bridge(v.recipient, v.donor, window_tokens=4)
    # The native side truncates the context to the causal suffix window; the
    # relative pos stays small while the global position can be very large.
    got = one(bridge, [97, 98, 99, 100], global_pos=1_000_000_000)
    assert got == {"pos": 3, "global_pos": 1_000_000_000, "dead": False,
                   "donor": [v.d_abc, 100]}


def test_two_decode_calls_stateless(v):
    bridge = Bridge(v.recipient, v.donor, window_tokens=8)
    # Simulate the engine: history starts empty, the first generated token is
    # appended to the recipient history only after its request completes.
    history = []
    first = v.r_ab                       # generated token 1: "ab"
    got1 = one(bridge, history + [first], global_pos=len(history))
    assert got1["donor"] == [v.d_ab]
    history.append(first)
    second = 99                          # generated token 2: "c"
    ctx2 = history + [second]
    assert ctx2.count(first) == 1        # token 1 appears exactly once
    got2 = one(bridge, ctx2, global_pos=len(history))
    assert got2["donor"] == [v.d_abc]    # bytes "ab"+"c" from the supplied context
    # The bridge kept no donor history of its own: asking for the second token
    # alone yields only its own bytes, not the earlier request's bytes.
    alone = one(bridge, [second], global_pos=999)
    assert alone["donor"] == [99]


def test_items_returned_in_request_order(v):
    bridge = Bridge(v.recipient, v.donor, window_tokens=8)
    resp = bridge.handle_request(request([
        item([97], global_pos=10), item([v.r_ctrl], global_pos=11),
        item([v.r_hello], global_pos=12),
    ], req_id=7))
    assert resp["id"] == 7
    assert [i["global_pos"] for i in resp["items"]] == [10, 11, 12]
    assert resp["items"][0]["donor"] == [97]
    assert resp["items"][1]["dead"] is True
    assert resp["items"][2]["donor"] == [v.d_hello]


# ---------------------------------------------------------------------------
# Subprocess protocol: serve/nemosand_bridge.py <manifest> over stdin/stdout.
# ---------------------------------------------------------------------------

def write_vocab_gguf(path, tk: Tokenizer):
    import make_nemosand_fixtures as fx
    kv = [
        ("general.architecture", fx.GGUF_TYPE_STRING, "bnk-test"),
        ("tokenizer.ggml.model", fx.GGUF_TYPE_STRING, "gpt2"),
        ("tokenizer.ggml.tokens", fx.GGUF_TYPE_ARRAY, (fx.GGUF_TYPE_STRING, tk.tokens)),
        ("tokenizer.ggml.merges", fx.GGUF_TYPE_ARRAY,
         (fx.GGUF_TYPE_STRING, [f"{a} {b}" for (a, b) in sorted(tk.ranks, key=tk.ranks.get)])),
        ("tokenizer.ggml.token_type", fx.GGUF_TYPE_ARRAY, (fx.GGUF_TYPE_UINT32, list(tk.types))),
        ("tokenizer.ggml.bos_token_id", fx.GGUF_TYPE_UINT32, 1),
        ("tokenizer.ggml.eos_token_id", fx.GGUF_TYPE_UINT32, 2),
        ("tokenizer.ggml.padding_token_id", fx.GGUF_TYPE_UINT32, 2),
    ]
    write_gguf_bytes = fx.f32([0.0] * (len(tk.tokens) * 2))
    fx.write_gguf(path, kv, [("token_embd.weight", (len(tk.tokens), 2), fx.GGML_TYPE_F32, write_gguf_bytes)])


def test_subprocess_protocol(tmp_path, v):
    write_vocab_gguf(tmp_path / "recipient.gguf", v.recipient)
    write_vocab_gguf(tmp_path / "donor.gguf", v.donor)
    manifest = {
        "version": 1, "layer": 1,
        "hash": {"window": 4},
        "tokenizer": {"recipient_gguf": "recipient.gguf", "donor_gguf": "donor.gguf"},
        "runtime": {"think_bridge_mode": 0},
    }
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(manifest))
    proc = subprocess.Popen(
        [sys.executable, str(REPO / "serve" / "nemosand_bridge.py"), str(mpath)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        def call(req):
            proc.stdin.write(json.dumps(req) + "\n")
            proc.stdin.flush()
            return json.loads(proc.stdout.readline())

        resp = call(request([item([v.r_ab, 99], global_pos=42)], req_id=5))
        assert resp == {"id": 5, "items": [{"pos": 1, "global_pos": 42,
                                            "dead": False, "donor": [v.d_abc]}]}
        bad = call(request([item([255])], req_id=6))
        assert bad["id"] == 6 and bad["items"][0]["dead"] is True
        # The process stays stateless for later calls.
        again = call(request([item([v.r_ctrl])], req_id=7))
        assert again["items"][0]["dead"] is True
    finally:
        proc.stdin.close()
        assert proc.wait(timeout=30) == 0
