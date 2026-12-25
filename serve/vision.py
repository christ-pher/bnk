"""Images in chat requests: found in the messages (OpenAI image_url parts, Anthropic image blocks), decoded,
resized for the vision encoder (Qwen2-VL's smart_resize: sides multiples of 32, the pixel count within the
token limits) and written as raw RGB files the engine reads when it encodes them. In the prompt an image is a
run of placeholder tokens, one per merged 32x32 block, all holding the image's id: -1 - (a hash of its pixels),
so the engine's prefix reuse tells images apart like tokens (src/vision/images.h).

DeepSeek-V4.1 (projector deepseek41v) sizes images its own way (deepseek_grid: 14-pixel patches, one cell per 3x3 of
them, at most 1,024 cells, grey letterboxing) and reads an image as a span of cells: a start cell, each row of the
grid followed by a newline cell, an end cell; the run of placeholder ids covers the whole span."""
from __future__ import annotations

import base64
import binascii
import collections
import hashlib
import io
import math
import os
import threading
import urllib.request

try:
    from PIL import Image
except ImportError:   # text-only installs: a request with images gets a clear error
    Image = None


class ImageError(ValueError):
    pass


def smart_resize(h: int, w: int, factor: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    """Qwen2-VL's sizing: both sides multiples of `factor`, the area within [min_pixels, max_pixels], the aspect
    ratio kept as closely as that allows."""
    if max(h, w) / max(1, min(h, w)) > 200:
        raise ImageError(f"image aspect ratio {max(h, w) / min(h, w):.0f}:1 is too extreme")
    hb = max(factor, round(h / factor) * factor)
    wb = max(factor, round(w / factor) * factor)
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb = max(factor, math.floor(h / beta / factor) * factor)
        wb = max(factor, math.floor(w / beta / factor) * factor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb = math.ceil(h * beta / factor) * factor
        wb = math.ceil(w * beta / factor) * factor
    return hb, wb


def deepseek_grid(w: int, h: int, patch: int = 14, merge: int = 3, max_cells: int = 1024,
                  min_pixels: int = 544 * 544) -> tuple[int, int, int, int]:
    """DeepSeek-V4.1's plan for a w x h image (inference/image_processor.py plan_image_grid, without a width/height
    ratio cap): (grid rows, grid columns, padded height, padded width). Small images grow to min_pixels; the span
    (rows * (columns + 1) + 2 cells) stays within max_cells."""
    if 0 < w * h < min_pixels:
        r = (min_pixels / (w * h)) ** 0.5
        w, h = int(w * r), int(h * r)
    bw, bh = math.ceil(w / patch) * patch, math.ceil(h / patch) * patch

    def grid(bh_, bw_):
        return math.ceil((bh_ // patch) / merge), math.ceil((bw_ // patch) / merge)

    gh, gw = grid(bh, bw)
    if gh * (gw + 1) + 2 > max_cells:
        ratio = h / w
        mw = math.sqrt((max_cells - 2) / ratio + 0.25) - 0.5
        mh = mw * ratio
        cell = patch * merge
        if mw < 1.0:     # very tall: one column
            bh, bw = (max_cells - 2) // 2 * cell, cell
        elif mh < 1.0:   # very wide: one row
            bh, bw = cell, (max_cells - 3) * cell
        else:
            beta = min(math.floor(mw) * cell / w, math.floor(mh) * cell / h)
            bh, bw = math.floor(h * beta / patch) * patch, math.floor(w * beta / patch) * patch
        gh, gw = grid(bh, bw)
        if gh * (gw + 1) + 2 > max_cells:
            raise ImageError(f"cannot fit a {w}x{h} image in {max_cells} cells")
    return gh, gw, bh, bw


def mistral_size(w: int, h: int, unit: int, max_size: int, max_tokens: int) -> tuple[int, int]:
    """mistral_common's ImageEncoder._image_to_num_tokens for a w x h image: (width, height) in pixels, whole
    unit x unit cells (patch 14 x merge 2); max_tokens (rows x (columns + 1)) shrinks it further when set."""
    ratio = max(h / max_size, w / max_size)
    if ratio > 1:
        w, h = max(round(w / ratio), 1), max(round(h / ratio), 1)
    gw, gh = (w - 1) // unit + 1, (h - 1) // unit + 1
    while gh * (gw + 1) > max_tokens and (gw > 1 or gh > 1):   # the server's cap (the reference has none)
        if gw >= gh:
            gw -= 1
        else:
            gh -= 1
    return gw * unit, gh * unit


def muse_glimmer_size(w: int, h: int, patch_hw: int, max_tokens: int) -> tuple[int, int]:
    """Muse-Glimmer's aspect-ratio-preserving sizing (transformers get_aspect_ratio_preserving_size /
    llama.cpp muse_glimmer_grid_size): returns (width, height) multiples of patch_hw (28) within max_tokens."""
    i_nph = h / patch_hw
    i_npw = w / patch_hw
    ratio = i_npw / i_nph if i_nph > 0.0 else 1.0
    if i_nph * i_npw > max_tokens:
        i_nph = math.sqrt(max_tokens / ratio)
        i_npw = i_nph * ratio
    hs = (math.floor(i_nph), math.ceil(i_nph))
    ws = (math.floor(i_npw), math.ceil(i_npw))
    target_ar = h / w
    best_nph, best_npw, best_d = -1, -1, 0.0
    for nph in hs:
        for npw in ws:
            if nph < 1 or npw < 1 or nph * npw > max_tokens:
                continue
            d = abs(nph / npw - target_ar)
            if best_nph < 0 or d < best_d or (d == best_d and nph * npw > best_nph * best_npw):
                best_nph, best_npw, best_d = nph, npw, d
    if best_nph < 0:
        best_nph = max(1, int(math.floor(i_nph + 0.5)))
        best_npw = max(1, int(math.floor(i_npw + 0.5)))
    return best_npw * patch_hw, best_nph * patch_hw


def call_order(messages) -> list:
    """DeepSeek-V4.1 renders parallel tool results in the order of the calls (encoding.py
    sort_tool_results_by_call_order): the messages with each run of user and tool messages' tool results put in that
    order, so that the images are listed in the order the template renders them."""
    out, order, i = list(messages or []), {}, 0
    while i < len(out):
        m = out[i]
        role = m.get("role") if isinstance(m, dict) else None
        if role == "assistant" and m.get("tool_calls"):
            order = {}
            for k, tc in enumerate(m["tool_calls"]):
                tid = tc.get("id") or (tc.get("function") or {}).get("id", "")
                if tid:
                    order[tid] = k
        if role not in ("user", "tool"):
            i += 1
            continue
        j = i
        while j < len(out) and isinstance(out[j], dict) and out[j].get("role") in ("user", "tool"):
            j += 1
        slots = [k for k in range(i, j) if out[k].get("role") == "tool"]
        if len(slots) > 1 and order:
            tools = sorted((out[k] for k in slots), key=lambda t: order.get(t.get("tool_call_id", ""), 0))
            for k, t in zip(slots, tools):
                out[k] = t
        i = j
    return out


def image_parts(messages) -> list:
    """The image sources of OpenAI-style messages in prompt order (as the chat template renders them): each an
    `image_url` URL string or an `image` part's source."""
    out = []
    for m in messages or []:
        c = m.get("content") if isinstance(m, dict) else None
        if not isinstance(c, list):
            continue
        for p in c:
            if not isinstance(p, dict):
                continue
            if p.get("type") == "image_url" or "image_url" in p:
                u = p.get("image_url")
                out.append(u.get("url") if isinstance(u, dict) else u)
            elif p.get("type") in ("image", "input_image") or "image" in p:
                out.append(p.get("image") or p.get("source") or p.get("url"))
    return out


def anthropic_image(block: dict) -> dict:
    """An Anthropic image block as an OpenAI image_url part."""
    src = block.get("source") or {}
    if src.get("type") == "base64":
        return {"type": "image_url", "image_url": {"url": f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"}}
    if src.get("type") == "url":
        return {"type": "image_url", "image_url": {"url": src.get("url", "")}}
    raise ImageError(f"unsupported image source type {src.get('type')!r}")


class Images:
    """Prepares images for the engine. Files live in `dir` (kept under `max_dir_bytes`, least recently used
    removed first); a recent source's preparation is remembered, so a conversation resending its images every
    turn decodes each once."""

    def __init__(self, dir: str, unit: int = 32, min_tokens: int = 8, max_tokens: int = 4096,
                 max_dir_bytes: int = 4 << 30, fetch_urls: bool = True, max_fetch_bytes: int = 32 << 20,
                 deepseek: dict | None = None, inkling: dict | None = None, mistral: dict | None = None,
                 muse: dict | None = None):
        self.dir = dir
        # Mistral 5 Nano (projector nemochonk): mistral_common's ImageEncoder sizing: the longer side at most
        # max_size, the merged grid ceil(side / (patch * merge)), the image stretched to exactly fill it; read as rows
        # of cells each followed by [IMG_BREAK] ([IMG_END] after the last)
        self.mistral = mistral
        # Meta Muse-Glimmer (projector muse-glimmer-1.5): aspect-ratio-preserving 28x28 cells (LANCZOS stretch),
        # wrapped in <|image_start|> ... <|image_end|>
        self.muse = muse
        self.deepseek = deepseek   # DeepSeek's grid: {"patch", "merge", "min_pixels"}; max_tokens caps its span
        # Inkling 2: any size (the encoder pads to whole 40-pixel cells with the reference's raw -1); only an image of
        # more than max_tokens cells is scaled down (aspect kept, to whole cells), as llama.cpp's preprocessor does
        self.inkling = inkling
        self.unit, self.min_tokens, self.max_tokens = unit, min_tokens, max_tokens
        self.max_dir_bytes = max_dir_bytes
        self.fetch_urls, self.max_fetch_bytes = fetch_urls, max_fetch_bytes
        os.makedirs(dir, exist_ok=True)
        self._recent: collections.OrderedDict[str, dict] = collections.OrderedDict()
        self._lock = threading.Lock()
        self._written = 0   # bytes written since the last sweep

    # ---- sources
    def _bytes(self, src) -> bytes:
        if isinstance(src, dict):   # an Anthropic-style source passed through
            return self._bytes(anthropic_image({"source": src})["image_url"]["url"])
        if not isinstance(src, str) or not src:
            raise ImageError("image without a URL or data")
        if src.startswith("data:"):
            head, _, data = src.partition(",")
            if ";base64" not in head:
                raise ImageError("only base64 data URLs are supported")
            try:
                return base64.b64decode(data, validate=False)
            except (binascii.Error, ValueError) as e:
                raise ImageError(f"bad base64 image data: {e}") from None
        if src.startswith(("http://", "https://")):
            if not self.fetch_urls:
                raise ImageError("image URLs are disabled (send the image as a data URL)")
            try:
                with urllib.request.urlopen(urllib.request.Request(src, headers={"User-Agent": "bnk"}), timeout=20) as r:
                    data = r.read(self.max_fetch_bytes + 1)
            except Exception as e:
                raise ImageError(f"cannot fetch the image {src[:200]}: {e}") from None
            if len(data) > self.max_fetch_bytes:
                raise ImageError(f"the image at {src[:200]} is larger than {self.max_fetch_bytes >> 20} MiB")
            return data
        try:   # bare base64 (some clients)
            return base64.b64decode(src, validate=True)
        except (binascii.Error, ValueError):
            raise ImageError(f"unsupported image reference {src[:80]!r} (data URL or http(s) URL)") from None

    def prepare(self, src) -> dict:
        """-> {"id", "path", "h", "w", "tokens"} for one image source."""
        if Image is None:
            raise ImageError("images need Pillow (pip install pillow)")
        raw = self._bytes(src)
        key = hashlib.sha256(raw).hexdigest()
        with self._lock:
            got = self._recent.get(key)
            if got and os.path.exists(got["path"]):
                self._recent.move_to_end(key)
                return got
        try:
            im = Image.open(io.BytesIO(raw))
            im.load()
        except Exception as e:
            raise ImageError(f"cannot decode the image: {e}") from None
        if im.mode in ("RGBA", "LA", "P"):   # transparency over white (screenshots, icons)
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im)
        im = im.convert("RGB")
        if self.mistral:
            u = self.mistral["patch"] * self.mistral["merge"]
            w, h = mistral_size(im.width, im.height, u, self.mistral["max_size"], self.max_tokens)
            if (w, h) != (im.width, im.height):   # cv2.INTER_AREA in the reference: box filter shrinking, bilinear growing
                shrink = w <= im.width and h <= im.height
                im = im.resize((w, h), Image.BOX if shrink else Image.BILINEAR)
            cells = (h // u) * (w // u + 1)
        elif self.muse:
            u = self.muse["patch"] * self.muse["merge"]
            w, h = muse_glimmer_size(im.width, im.height, u, self.max_tokens)
            if (w, h) != (im.width, im.height):
                im = im.resize((w, h), Image.LANCZOS)
            cells = (h // u) * (w // u)
        elif self.inkling:
            u = self.inkling["patch"] * self.inkling["merge"]
            w, h = im.width, im.height
            cells = math.ceil(w / u) * math.ceil(h / u)
            if cells > self.max_tokens:
                scale = math.sqrt(self.max_tokens * u * u / (math.ceil(w / u) * u * math.ceil(h / u) * u))
                w = max(u, int(w * scale) // u * u)
                h = max(u, int(h * scale) // u * u)
                while (w // u) * (h // u) > self.max_tokens:
                    if w >= h: w -= u
                    else: h -= u
                im = im.resize((w, h), Image.BILINEAR)
                cells = (w // u) * (h // u)
        elif self.deepseek:
            d = self.deepseek
            gh, gw, h, w = deepseek_grid(im.width, im.height, d["patch"], d["merge"], self.max_tokens, d["min_pixels"])
            if (h, w) != (im.height, im.width):   # letterboxed in grey, as the reference (ImageOps.pad)
                from PIL import ImageOps
                im = ImageOps.pad(im, (w, h), color=(127, 127, 127))
            cells = gh * (gw + 1) + 2
        else:
            u = self.unit
            h, w = smart_resize(im.height, im.width, u, self.min_tokens * u * u, self.max_tokens * u * u)
            if (h, w) != (im.height, im.width):
                im = im.resize((w, h), Image.BICUBIC)
            cells = (h // u) * (w // u)
        pix = im.tobytes()
        digest = hashlib.sha256(pix + f"{w}x{h}".encode()).digest()
        ident = -1 - (int.from_bytes(digest[:4], "little") & 0x3FFFFFFF)
        path = os.path.join(self.dir, f"{digest[:8].hex()}-{w}x{h}.rgb")
        if os.path.exists(path):
            os.utime(path)
        else:
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "wb") as f:
                f.write(pix)
            os.replace(tmp, path)
            self._written += len(pix)
        got = {"id": ident, "path": path, "h": h, "w": w, "tokens": cells}
        with self._lock:
            self._recent[key] = got
            while len(self._recent) > 256:
                self._recent.popitem(last=False)
            if self._written > self.max_dir_bytes // 8:
                self._written = 0
                self._sweep()
        return got

    def _sweep(self):
        files = []
        for n in os.listdir(self.dir):
            p = os.path.join(self.dir, n)
            try:
                st = os.stat(p)
            except OSError:
                continue
            files.append((st.st_mtime, st.st_size, p))
        total = sum(f[1] for f in files)
        for _, size, p in sorted(files):
            if total <= self.max_dir_bytes:
                break
            try:
                os.remove(p)
                total -= size
            except OSError:
                pass

    # ---- prompts
    def expand(self, ids: list[int], pad_id: int, messages) -> tuple[list[int], list[dict]]:
        """The rendered prompt's tokens with every image pad token (one per image, in prompt order) replaced by
        the image's run of placeholder ids, and the images the engine needs."""
        srcs = image_parts(messages)
        n_pad = sum(1 for t in ids if t == pad_id)
        if not srcs:
            if not n_pad:
                return ids, []
            # pads with no images behind them: a vision placeholder a model once emitted as text, replayed by the
            # client in its history ever since. Strip them and carry on as a plain text prompt — one stray token the
            # model emitted should not fail every later request in the conversation.
            return [t for t in ids if t != pad_id], []
        if n_pad != len(srcs):
            raise ImageError(f"the prompt has {n_pad} image placeholders for {len(srcs)} images")
        imgs = [self.prepare(s) for s in srcs]
        out, k = [], 0
        for t in ids:
            if t == pad_id:
                if self.muse and self.muse.get("start_id") is not None:
                    out.append(self.muse["start_id"])
                out.extend([imgs[k]["id"]] * imgs[k]["tokens"])
                if self.muse and self.muse.get("end_id") is not None:
                    out.append(self.muse["end_id"])
                k += 1
            else:
                out.append(t)
        uniq = {i["id"]: i for i in imgs}
        return out, [{"id": i["id"], "path": i["path"], "h": i["h"], "w": i["w"]} for i in uniq.values()]
