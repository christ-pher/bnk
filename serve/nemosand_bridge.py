"""Causal UTF-8 suffix retokenization bridge for the NemoSand PLE sidecar.

The bridge is a persistent, stateless subprocess. The native engine starts it
with a manifest path as its only argument and sends one JSON request line per
forward window:

    {"id": N, "items": [{"pos": R, "global_pos": P, "context": [recipient ids]}]}

Here R is the context-relative index of the current token (the last index of
the context) and P is its global position. The bridge answers with donor token
ids for the causal UTF-8 byte suffix ending at the current token:

    {"id": N, "items": [{"pos": R, "global_pos": P, "dead": false, "donor": [...]}]}

Only think_bridge_mode 0 is supported: the suffix is the last window_tokens
recipient pieces ending at the current token, reset after any control token.
A control token at the current position or an empty byte suffix is dead (an
empty donor list). Negative ids (image placeholder tokens) break the suffix
exactly like a control token and are dead at the current position. Invalid
UTF-8 and protocol violations are errors, reported
as {"id": N, "error": "..."} so the native side can throw with the message.
The bridge keeps no donor history between requests; every request carries its
full context.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

try:
    from serve.tokenizer import Tokenizer
except ImportError:  # Running as a plain script file: serve/ is on sys.path, not the repo root.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from serve.tokenizer import Tokenizer


class BridgeError(ValueError):
    """A bridge request violated the protocol or cannot be retokenized."""


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def recipient_is_control(recipient, token_id: int) -> bool:
    """True when a recipient id ends a retokenization suffix.

    Negative ids are image placeholders (the engine's is_image_id): they
    always break the suffix and are never looked up in the tokenizer, so an
    image current token is dead and an image token inside the history just
    resets the byte suffix. Tokenizer metadata errors (missing/short type
    tables, a malformed special map) also read as control rather than
    raising: the item then comes back dead instead of failing the window.
    """
    if token_id < 0:
        return True
    try:
        types = getattr(recipient, "types", None) or []
        if token_id < len(types) and types[token_id] in (3, 4):
            return True
        special = getattr(recipient, "special", None) or {}
        return token_id in special.values()
    except Exception:
        return True


class Bridge:
    """Mode-0 causal suffix bridge over one recipient and one donor tokenizer."""

    def __init__(self, recipient: Tokenizer, donor: Tokenizer,
                 window_tokens: int = 8, think_bridge_mode: int = 0) -> None:
        if think_bridge_mode != 0:
            raise BridgeError(
                f"nemosand bridge: think_bridge_mode must be 0 in this spike, got {think_bridge_mode!r}")
        if not _is_int(window_tokens) or window_tokens < 1:
            raise BridgeError(f"nemosand bridge: window_tokens must be positive, got {window_tokens!r}")
        self.recipient = recipient
        self.donor = donor
        self.window_tokens = window_tokens
        self.think_bridge_mode = think_bridge_mode

    def _is_control(self, token_id: int) -> bool:
        # Negative ids (image placeholders) and any tokenizer-metadata problem
        # read as control inside recipient_is_control; a positive id outside
        # the recipient vocabulary is a genuine protocol violation and handle
        # _item has already rejected it before this is consulted.
        return recipient_is_control(self.recipient, token_id)

    def handle_item(self, item) -> dict:
        if not isinstance(item, dict):
            raise BridgeError("nemosand bridge: each item must be an object")
        for key in ("pos", "global_pos", "context"):
            if key not in item:
                raise BridgeError(f"nemosand bridge: item is missing '{key}'")
        context = item["context"]
        if not isinstance(context, list) or not all(_is_int(t) for t in context):
            raise BridgeError("nemosand bridge: context must be a list of recipient token ids")
        if not context:
            raise BridgeError("nemosand bridge: empty context")
        if len(context) > self.window_tokens:
            raise BridgeError(
                f"nemosand bridge: context length {len(context)} exceeds the hash window {self.window_tokens}")
        pos = item["pos"]
        if not _is_int(pos) or pos != len(context) - 1:
            raise BridgeError(
                f"nemosand bridge: invalid pos {pos!r} for a context of length {len(context)}")
        global_pos = item["global_pos"]
        if not _is_int(global_pos) or global_pos < 0:
            raise BridgeError(f"nemosand bridge: invalid global_pos {global_pos!r}")
        for token_id in context:
            # Negative ids are image placeholders: legal here, handled as
            # suffix breaks / a dead current token by recipient_is_control.
            if token_id >= len(self.recipient.tokens):
                raise BridgeError(f"nemosand bridge: recipient token id {token_id} out of range")

        def dead() -> dict:
            return {"pos": pos, "global_pos": global_pos, "dead": True, "donor": []}

        if self._is_control(context[pos]):
            return dead()
        start = max(0, pos - (self.window_tokens - 1))
        for k in range(pos, start - 1, -1):
            if self._is_control(context[k]):
                start = k + 1
                break
        if start > pos:
            return dead()
        raw = b"".join(self.recipient.token_bytes[context[k]] for k in range(start, pos + 1))
        if not raw:
            return dead()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            # Byte pieces split multi-byte characters across tokens; the causal
            # suffix can start or end mid-character. Drop the incomplete bytes
            # at the edges instead of failing the whole request.
            text = raw.decode("utf-8", errors="ignore")
            if not text:
                return dead()
        donor_ids = list(self.donor.encode(text, parse_special=False))
        for donor_id in donor_ids:
            if not _is_int(donor_id) or not 0 <= donor_id < len(self.donor.tokens):
                raise BridgeError(f"nemosand bridge: donor token id {donor_id!r} out of range")
        if not donor_ids:
            return dead()
        return {"pos": pos, "global_pos": global_pos, "dead": False, "donor": donor_ids}

    def handle_request(self, request) -> dict:
        if not isinstance(request, dict):
            raise BridgeError("nemosand bridge: each request must be an object")
        if "id" not in request or not _is_int(request["id"]):
            raise BridgeError("nemosand bridge: request id must be an integer")
        items = request.get("items")
        if not isinstance(items, list):
            raise BridgeError("nemosand bridge: request items must be a list")
        return {"id": request["id"], "items": [self.handle_item(it) for it in items]}


def load_bridge(manifest_path: str) -> Bridge:
    """Loads the recipient and donor tokenizers named by a NemoSand manifest."""
    path = Path(manifest_path).expanduser()
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise BridgeError(f"nemosand bridge: cannot read manifest {manifest_path}: {e}") from e
    runtime = manifest.get("runtime") or {}
    mode = runtime.get("think_bridge_mode", 0)
    if mode != 0:
        raise BridgeError(f"nemosand bridge: think_bridge_mode must be 0 in this spike, got {mode!r}")
    window = (manifest.get("hash") or {}).get("window")
    tokenizer_cfg = manifest.get("tokenizer") or {}
    base = path.resolve().parent

    def resolve(rel):
        p = Path(rel)
        return p if p.is_absolute() else base / p

    try:
        recipient = Tokenizer.from_gguf(str(resolve(tokenizer_cfg["recipient_gguf"])))
        donor = Tokenizer.from_gguf(str(resolve(tokenizer_cfg["donor_gguf"])))
    except (KeyError, OSError) as e:
        raise BridgeError(f"nemosand bridge: cannot load tokenizers from manifest {manifest_path}: {e}") from e
    return Bridge(recipient, donor, window_tokens=window, think_bridge_mode=mode)


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: nemosand_bridge.py MANIFEST", file=sys.stderr)
        return 2
    try:
        bridge = load_bridge(args[0])
    except BridgeError as e:
        print(str(e), file=sys.stderr)
        return 2
    for line in sys.stdin:
        if not line.strip():
            continue
        request_id = None
        try:
            request = json.loads(line)
            if isinstance(request, dict) and _is_int(request.get("id")):
                request_id = request["id"]
            response = bridge.handle_request(request)
        except BridgeError as e:
            response = {"id": request_id, "error": str(e)}
        except ValueError as e:  # malformed JSON line
            response = {"id": None, "error": f"nemosand bridge: invalid JSON request: {e}"}
        except Exception as e:  # the process must answer, not vanish mid-request
            response = {"id": request_id, "error": f"nemosand bridge: {e}"}
        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
