"""bnk HTTP server: OpenAI- and Anthropic-compatible APIs, live stats, and the web UI.

    python -m serve.server --model /path/model-00001-of-0000N.gguf [--mtp mtp.gguf] [--port 8080] [engine args...]
"""
from __future__ import annotations

import argparse
import ipaddress
import collections
import json
import os
import signal
import queue
import re
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .chat import (ChatTemplate, InklingParser, MistralParser, MuseGlimmerParser, OutputParser, dsml_v41_template,
                   make_parser, shield_special_tokens)
from .console import LEVELS, Console
from .conversations import Conversations
from .engine import Engine, EngineError, EnginePair
from . import responses
from .loop_guard import WRAP_UP, ThinkingLoopGuard, at_clean_boundary, content_guard
from .telemetry import Telemetry
from .gguf_meta import read_metadata
from .vision import ImageError, Images, anthropic_image, call_order, image_parts
from .tokenizer import StreamDecoder, Tokenizer
from .usage import Usage
from .security import ROLES, SESSION_S, Security

MAX_BODY = int(os.environ.get("BNK_MAX_BODY_MB", "64")) * 1024 * 1024   # a request body (images included)
SESSION_COOKIE = "bnk_session"
# open without a key: the dashboard's files, the health check, and signing in itself
PUBLIC = {"/health", "/api/auth/status", "/api/auth/login", "/api/auth/logout"}
# the dashboard's page: scripts and styles only from the server itself (styles inline: the charts set them)
CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
       "font-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; "
       "form-action 'self'")

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web" / "dist"      # the built dashboard (serve/web: npm run build)
REQ = threading.local()           # per-request context: which API it came through


class State:
    def __init__(self, args):
        self.args = args
        self.tok = Tokenizer.from_gguf(args.model, cache_dir=str(Path(args.cache_dir).expanduser()))
        self.config = json.loads(Path(args.config).read_text()) if args.config else {}
        # --effort / BNK_EFFORT: the default thinking level (over the config's) for requests that name none
        if args.effort:
            self.config["chat_template_kwargs"] = {**(self.config.get("chat_template_kwargs") or {}),
                                                   "reasoning_effort": args.effort}
        # a config's own chat template (repository path) in place of the GGUF's: templates/README.md
        if self.config.get("chat_template_file"):
            tf = ROOT.parent / self.config["chat_template_file"]
            self.tok.chat_template = tf.read_text()
            print(f"bnk: chat template: {tf.relative_to(ROOT.parent)}", flush=True)
        source = dsml_v41_template(self.tok.chat_template, self.tok.model_name)
        self.template_fixed = source != self.tok.chat_template
        if self.template_fixed:
            print("bnk: chat template: DeepSeek-V4.1's tool-call spelling (<｜DSML｜ calls>) applied to the GGUF's V4 "
                  "template", flush=True)
        self.template = ChatTemplate(source)
        self.model_id = args.model_id or Path(args.model).name.split("-0000")[0].replace(".gguf", "")
        self.recent = collections.deque(maxlen=200)   # finished requests, for the monitor
        self.started = time.time()
        self.active = None                               # the request being served
        self.waiting = 0
        self.lock = threading.Lock()
        self.im_start = self.tok.id_of("<|im_start|>")
        # DeepSeek-V4.1 has no <|im_start|>: its turns start at <｜User｜> / <｜Assistant｜> (the snapshots below)
        self.ds_user = self.tok.id_of("<｜User｜>") if self.im_start is None else None
        self.ds_assistant = self.tok.id_of("<｜Assistant｜>") if self.im_start is None else None
        self.ink_user = self.tok.id_of("<|message_user|>")   # Inkling 2's user turns
        self.mistral_inst = self.tok.id_of("[INST]")          # Mistral 5's user turns
        self.muse_start = self.tok.id_of("<|start|>")         # Muse-Glimmer's message turns
        # images (--mmproj): prepared here, encoded by the engine; their raw pixels go to a folder it reads
        self.images = None
        self.image_pad = self.tok.id_of("<|image_pad|>")
        ds = None
        ink = False
        mis = None
        muse_vis = None
        if args.mmproj:
            md = read_metadata(args.mmproj, {"clip.projector_type", "clip.vision.projector_type", "clip.vision.patch_size",
                                             "clip.vision.image_size",
                                             "clip.vision.projector.scale_factor", "clip.vision.image_min_pixels",
                                             "clip.vision.spatial_merge_size"})
            proj_t = md.get("clip.projector_type", md.get("clip.vision.projector_type"))
            if proj_t == "inkling2v":   # Inkling 2: its template's image token, any size
                self.image_pad = self.tok.id_of("<|unused_200054|>")
                ink = True
            if proj_t == "nemochonk":   # Mistral 5 Nano: its template's [IMG], mistral_common's sizing
                self.image_pad = self.tok.id_of("[IMG]")
                mis = {"patch": int(md.get("clip.vision.patch_size", 14)), "merge": int(md.get("clip.vision.spatial_merge_size", 2)),
                       "max_size": int(md.get("clip.vision.image_size", 1540))}
            if proj_t == "deepseek41v":   # DeepSeek-V4.1: its own grid, at most 1,024 cells
                self.image_pad = self.tok.id_of("<｜deepseek_image｜>")
                ds = {"patch": int(md.get("clip.vision.patch_size", 14)), "merge": int(md.get("clip.vision.projector.scale_factor", 3)),
                      "min_pixels": int(md.get("clip.vision.image_min_pixels", 544 * 544))}
            if proj_t in ("muse-glimmer-1.5", "muse-glimmer"):   # Meta Muse-Glimmer: <|patch|> -> <|image_start|> ... <|image_end|>
                self.image_pad = self.tok.id_of("<|patch|>")
                muse_vis = {"patch": int(md.get("clip.vision.patch_size", 14)),
                            "merge": int(md.get("clip.vision.spatial_merge_size", 2)),
                            "start_id": self.tok.id_of("<|image_start|>"),
                            "end_id": self.tok.id_of("<|image_end|>")}
        if args.mmproj and self.image_pad is not None:
            self.images = Images(str(Path(args.cache_dir).expanduser() / "images"),
                                 max_tokens=min(args.image_max_tokens, 1024) if ds else (min(args.image_max_tokens, 4096) if muse_vis else args.image_max_tokens),
                                 fetch_urls=os.environ.get("BNK_IMAGE_URLS", "1") != "0", deepseek=ds,
                                 inkling={"patch": int(md.get("clip.vision.patch_size", 20)),
                                          "merge": int(md.get("clip.vision.spatial_merge_size", 2))} if ink else None,
                                 mistral=mis, muse=muse_vis)
        # stop tokens: EOS plus the chat turn end (<|im_end|> for Qwen, <|eot|>/<|end_of_text|> for Muse-Glimmer)
        self.stop_ids = sorted({t for t in [self.tok.ids.get("eos_token_id"), self.tok.ids.get("eot_token_id"),
                                            self.tok.id_of("<|im_end|>"), self.tok.id_of("<|endoftext|>"),
                                            self.tok.id_of("<|eot|>"), self.tok.id_of("<|end_of_text|>")]
                                if t is not None})
        # sampling defaults: the model file's recommendation, then the model config (configs/<model>.json);
        # a request's own fields always win
        samp = self.tok.sampling
        self.defaults = {"temperature": float(samp.get("temp", 1.0)), "top_k": int(samp.get("top_k", 20)),
                         "top_p": float(samp.get("top_p", 0.95)), "min_p": 0.0, "presence_penalty": 0.0,
                         "repetition_penalty": 1.0}
        self.defaults.update(self.config.get("sampling", {}))
        spec = self.config.get("speculation", {})
        self.draft_defaults = {k: spec[k] for k in ("draft", "draft_min_p") if k in spec}
        # the DFlash2 drafter (configs/*.json "dflash": a file name in the cache directory, or a path; BNK_DFLASH=0
        # drafts with the MTP instead): its own cut-off ("dflash_min_p") replaces draft_min_p
        self.dflash = None
        dfl = self.config.get("dflash")
        if dfl and os.environ.get("BNK_DFLASH", "1") != "0":
            cands = ([dfl] if os.path.isabs(dfl) else [
                os.path.join(os.path.expanduser(args.cache_dir), dfl),
                os.path.join(os.path.dirname(os.path.abspath(args.model)), dfl),
            ])
            found = next((p for p in cands if os.path.exists(p)), None)
            if found:
                self.dflash = found
                if "dflash_min_p" in spec:
                    self.draft_defaults["draft_min_p"] = spec["dflash_min_p"]
            else:
                print(f"bnk: note: no DFlash2 drafter at {cands[0]}; running without DFlash2", flush=True)
        # a LoRA adapter applied at run time by the dense engine (configs/*.json "lora": a file name in the cache
        # directory, or a path; "lora_scale" multiplies it): docs/LORA.md
        self.lora = None
        lora = self.config.get("lora")
        if lora:
            lora = os.path.expanduser(lora)
            lora = lora if os.path.isabs(lora) else os.path.join(os.path.expanduser(args.cache_dir), lora)
            if not os.path.exists(lora):
                raise SystemExit(f"bnk: the config's LoRA adapter {lora} is missing (docs/LORA.md has the download)")
            self.lora = lora
        # the guard: --no-think-guard, else BNK_THINK_GUARD, else the model config, else on
        if args.think_guard is None and os.environ.get("BNK_THINK_GUARD"):
            args.think_guard = os.environ["BNK_THINK_GUARD"] != "0"
        if args.think_guard is None:
            args.think_guard = bool(self.config.get("thinking_loop_guard", True))
        if args.content_guard is None and os.environ.get("BNK_CONTENT_GUARD"):
            args.content_guard = os.environ["BNK_CONTENT_GUARD"] != "0"
        if args.content_guard is None:
            args.content_guard = bool(self.config.get("content_loop_guard", True))
        eargs = ["--model", args.model, "--ctx", str(args.ctx), "--park-gib", str(args.park_gib),
                 "--slots", str(args.slots)]
        # parked conversations on disk too (the DeepSeek engine; docs/DS-PARK-PLAN.md): BNK_PARK_DISK_GIB=0 turns it off
        if args.park_gib > 0:
            eargs += ["--park-dir", str(Path(args.cache_dir).expanduser() / "park"),
                      "--park-disk-gib", os.environ.get("BNK_PARK_DISK_GIB", "32")]
        if args.gpus:
            eargs += ["--gpus", args.gpus]
        if args.split:
            eargs += ["--split", args.split]
        if args.ple_gguf:
            eargs += ["--ple-gguf", args.ple_gguf]
        if args.mmproj:
            eargs += ["--mmproj", args.mmproj]
        # the cold-experts file (configs/*.json "cold_experts": a file name in the cache directory, or a path)
        cold = self.config.get("cold_experts")
        if cold and os.environ.get("BNK_COLD_EXPERTS", "1") != "0":
            cold = cold if os.path.isabs(cold) else os.path.join(os.path.expanduser(args.cache_dir), cold)
            if os.path.exists(cold):
                eargs += ["--cold-experts", cold]
            else:
                print(f"bnk: note: no cold-experts file at {cold}; running without (tools/requant_experts writes it)", flush=True)
        if self.dflash:
            eargs += ["--dflash", self.dflash]
        if self.lora:
            eargs += ["--lora", self.lora]
            if "lora_scale" in self.config:
                eargs += ["--lora-scale", str(self.config["lora_scale"])]
        # hot-loadable rank-1 abliteration (docs/ABLIT-HOTLOAD.md): regular model stays loaded by default;
        # the 8 KiB .bnka direction vector is hot-loaded into the running engine on demand (first request for the
        # abliterated model id, or POST /api/ablit/load) unless --ablit-preload / "preload": true loads it at start.
        ab_cfg = self.config.get("ablit")
        if isinstance(ab_cfg, str):
            ab_cfg = {"path": ab_cfg}
        elif not isinstance(ab_cfg, dict):
            ab_cfg = {}
        ab_path = args.ablit_vec or os.environ.get("BNK_ABLIT_VEC", "") or ab_cfg.get("path", "")
        if ab_path:
            ab_path = os.path.expanduser(ab_path)
            if not os.path.isabs(ab_path):
                ab_path = os.path.join(os.path.expanduser(args.cache_dir), ab_path)
        ab_model_id = args.ablit_model_id or ab_cfg.get("model_id") or f"{self.model_id}-abliterated"
        ab_aliases = list(ab_cfg.get("aliases") or [])
        if not ab_aliases:
            if "qwen4" in self.model_id.lower():
                ab_aliases = ["qwen4-abl", "qwen4-huihui"]
            elif "deepseek" in self.model_id.lower():
                ab_aliases = ["ds-1214-abl", "ds-mxfp4-abl", "deepseek-abliterated", "deepseek-abl"]
        ab_alpha = args.ablit_alpha if args.ablit_alpha is not None else ab_cfg.get("alpha")
        ab_preload = bool(args.ablit_preload or ab_cfg.get("preload", False))
        self.ablit_lock = threading.Lock()
        self.ablit = {
            "path": ab_path or None,
            "model_id": ab_model_id,
            "aliases": ab_aliases,
            "alpha": float(ab_alpha) if ab_alpha is not None else None,
            "preload": ab_preload,
            "enabled": bool(ab_path),
            "loaded": False,
            "layer_lo": None,
            "layer_hi": None,
            "default_alpha": None,
            "default_active": False,
        }
        if ab_preload and ab_path:
            if not os.path.exists(ab_path):
                raise SystemExit(f"bnk: abliteration vector {ab_path} is missing (tools/extract_ablit.py writes it)")
            eargs += ["--ablit", ab_path]
        if args.mtp:
            eargs += ["--mtp", args.mtp, "--draft", str(args.draft)]
            if args.draft_vocab:
                eargs += ["--draft-vocab", args.draft_vocab]
        if args.profile:
            eargs += ["--profile", args.profile]
        if args.counts:
            eargs += ["--counts", args.counts]
        eargs += self.config.get("engine_args", [])
        # First-class engine flags on server.py / run.sh (appended after config engine_args so CLI always wins)
        if args.cache_gib:
            eargs += ["--cache-gib", args.cache_gib]
        if args.threads is not None:
            eargs += ["--threads", str(args.threads)]
        if args.offload:
            eargs += ["--offload"]
        if args.kv8:
            eargs += ["--kv8", "1"]
        if args.kv_type:
            eargs += ["--kv-type", args.kv_type]
        if args.vram_reserve_gib is not None:
            eargs += ["--vram-reserve-gib", str(args.vram_reserve_gib)]
        if args.adapt_every is not None:
            eargs += ["--adapt-every", str(args.adapt_every)]
        if args.adapt_swaps is not None:
            eargs += ["--adapt-swaps", str(args.adapt_swaps)]
        if args.no_graphs:
            eargs += ["--no-graphs"]
        eargs += args.engine_args
        self.telemetry = Telemetry()
        self.console = Console(self.telemetry.bus, args.log_level)
        engine_env = self.config.get("engine_env", {})
        if not isinstance(engine_env, dict) or any(
            not re.fullmatch(r"BNK_[A-Z0-9_]+", key) or not isinstance(value, str)
            for key, value in engine_env.items()
        ):
            raise ValueError("engine_env must map BNK_ variable names to strings")
        engine_env = {key: value for key, value in engine_env.items() if key not in os.environ}
        if args.kv8 or args.kv_type == "q8":
            engine_env["BNK_CHONK_Q8"] = "1"
        elif args.kv_type == "f16":
            engine_env["BNK_CHONK_Q8"] = "0"
        if args.offload:
            engine_env["BNK_CHONK_OFFLOAD"] = "1"
        # what the stats report as this server's identity (benchmarks key their results by it): the config's name and
        # the engine variables in effect (the config's, and BNK_ ones from the environment, which win)
        self.config_name = Path(args.config).stem if args.config else None
        self.engine_env = {**{k: v for k, v in os.environ.items() if k.startswith("BNK_")}, **engine_env}
        on_log = lambda line: self.telemetry.bus.publish("log", {"t": time.time(), "line": line})   # noqa: E731
        if args.ink_split_gpu and not self.template.inkling:
            print("bnk: note: --ink-split-gpu applies to Inkling only; ignored for this model", flush=True)
        if args.ink_split_gpu and self.template.inkling:
            # one engine per GPU (EnginePair): each on its own card with one conversation slot and a context one card
            # holds beside the weights and the drafter (--split-ctx; docs/CEILINGS.md has the trade)
            def one(k):
                ea = _set_opt(_set_opt(_set_opt(list(eargs), "--gpus", str(k)), "--slots", "1"),
                              "--ctx", str(min(args.ctx, args.split_ctx)))
                log = args.log if not args.log or k == 0 else re.sub(r"(\.log)?$", f"-gpu{k}.log", args.log, count=1)
                return Engine(args.engine, ea, log_path=log, env={**engine_env, "BNK_INK_TP": "0"},
                              on_telemetry=lambda m, k=k: self.telemetry.on_engine(m, source=k), on_log=on_log)
            self.engine = EnginePair([one(0), one(1)])
            print(f"bnk: Inkling split over two GPUs: two engines, one conversation each, context "
                  f"{min(args.ctx, args.split_ctx)} (--ink-split-gpu)", flush=True)
        else:
            self.engine = Engine(args.engine, eargs, log_path=args.log, env=engine_env,
                                 on_telemetry=self.telemetry.on_engine, on_log=on_log)
        self.responses = responses.ResponseStore()   # /v1/responses kept for previous_response_id
        self.convs = Conversations(self.tok, self.im_start, self.telemetry.bus.publish, parking=args.park_gib > 0)
        self.telemetry.decoding = self.convs.decoding
        # token usage across runs and models (the Usage page): per config, else per model id
        self.usage = Usage(str(Path(args.cache_dir).expanduser() / "usage.sqlite"),
                           Path(args.config).stem if args.config else self.model_id, self.model_id)
        # API keys and the key requirement (the Security page; serve/security.py)
        self.security = Security(Path(args.cache_dir).expanduser() / "security.json", args.api_key)


def _set_opt(args: list[str], flag: str, value: str) -> list[str]:
    """`args` with `flag value` replaced (every occurrence) or appended."""
    out, i, seen = [], 0, False
    while i < len(args):
        if args[i] == flag and i + 1 < len(args):
            if not seen:
                out += [flag, value]
                seen = True
            i += 2
            continue
        out.append(args[i])
        i += 1
    return out if seen else out + [flag, value]


S: State | None = None


def now() -> int:
    return int(time.time())


def reasoning_capabilities() -> dict:
    """Reasoning / thinking levels natively supported by the loaded model's chat template, plus the active default.
    Advertised on GET /v1/models and GET /api/stats so clients and UIs can render the model's real levels & labels."""
    tmpl = getattr(S, "template", None)
    tmpl_src = getattr(getattr(S, "tok", None), "chat_template", None) or ""
    defaults = (getattr(S, "config", None) or {}).get("chat_template_kwargs") or {}

    is_inkling = bool(getattr(tmpl, "inkling", False))
    is_mistral = bool(getattr(tmpl, "mistral", False))
    is_muse = bool(getattr(tmpl, "muse", False))
    is_deepseek = ("DSML" in tmpl_src) or bool(getattr(tmpl, "native_system", False))
    is_qwen4 = bool(getattr(tmpl, "qwen4", False))

    rng = None
    off_id = "none"
    if is_inkling:
        can_disable = True
        levels = [
            {"id": "none", "label": "None"},
            {"id": "minimal", "label": "Minimal"},
            {"id": "low", "label": "Low"},
            {"id": "medium", "label": "Medium"},
            {"id": "high", "label": "High"},
            {"id": "xhigh", "label": "XHigh"},
            {"id": "max", "label": "Max"},
        ]
        rng = {"min": 0, "max": 99}
        tpl_default = "high"
    elif is_mistral:
        can_disable = False
        levels = [
            {"id": "low", "label": "Low"},
            {"id": "high", "label": "High"},
            {"id": "max", "label": "Max"},
        ]
        tpl_default = "high"
    elif is_muse:
        can_disable = False
        levels = [
            {"id": "low", "label": "Low"},
            {"id": "medium", "label": "Medium"},
            {"id": "high", "label": "High"},
            {"id": "xhigh", "label": "XHigh"},
        ]
        tpl_default = "xhigh"
    elif is_deepseek:
        can_disable = True
        levels = [
            {"id": "none", "label": "Off"},
            {"id": "low", "label": "Low", "budget": 50},
            {"id": "high", "label": "High", "budget": 75},
            {"id": "max", "label": "Max", "budget": 100},
        ]
        rng = {"min": 1, "max": 100}
        tpl_default = "high"
    elif is_qwen4:
        can_disable = True
        off_id = "off"
        levels = [
            {"id": "off", "label": "Off"},
            {"id": "low", "label": "Low"},
            {"id": "high", "label": "High"},
            {"id": "xhigh", "label": "XHigh"},
        ]
        tpl_default = "high"
    elif "reasoning_effort" in tmpl_src:
        can_disable = True
        levels = [
            {"id": "none", "label": "Off"},
            {"id": "low", "label": "Low"},
            {"id": "medium", "label": "Medium"},
            {"id": "xhigh", "label": "XHigh"},
        ]
        tpl_default = "xhigh"
    elif "enable_thinking" in tmpl_src or "<think>" in tmpl_src:
        can_disable = True
        levels = [
            {"id": "none", "label": "Off"},
            {"id": "on", "label": "On"},
        ]
        tpl_default = "on"
    else:
        return {"supported": False, "can_disable": False, "default": None, "levels": []}

    eff = defaults.get("reasoning_effort")
    en = defaults.get("enable_thinking")
    if en is False and can_disable:
        active = off_id
    elif eff not in (None, ""):
        norm = eff.strip().lower() if isinstance(eff, str) else eff
        if norm in ("none", "off"):
            active = off_id if can_disable else levels[0]["id"]
        elif norm == "on":
            active = tpl_default
        else:
            num = (norm if isinstance(norm, int) and not isinstance(norm, bool)
                   else (int(norm) if isinstance(norm, str) and norm.isdigit() else None))
            if rng is not None and num is not None:
                active = str(min(max(num, rng["min"]), rng["max"]))
            elif any(l["id"] == "on" for l in levels):
                active = "on"
            else:
                mapped = template_effort(norm)
                active = str(mapped) if mapped not in (None, "") else tpl_default
    else:
        active = tpl_default

    out = {"supported": True, "can_disable": can_disable, "default": active, "levels": levels}
    if rng is not None:
        out["range"] = rng
    return out


def model_info(mid: str | None = None) -> dict:
    """One entry of GET /v1/models, advertising the active per-conversation context window and reasoning levels."""
    item = {"id": mid or S.model_id, "object": "model", "created": now(), "owned_by": "bnk"}
    ctx = S.engine.info.get("n_ctx")
    if not ctx and getattr(S, "args", None) is not None:
        split = getattr(S.args, "ink_split_gpu", False) and getattr(getattr(S, "template", None), "inkling", False)
        ctx = min(S.args.ctx, S.args.split_ctx) if split else getattr(S.args, "ctx", None)
    if ctx:
        ctx = int(ctx)
        item["max_model_len"] = ctx
        item["context_length"] = ctx
        item["context_window"] = ctx
    item["reasoning"] = reasoning_capabilities()
    return item


def models_list() -> list[dict]:
    """All models served on GET /v1/models: the regular default model, plus any enabled/loaded hot-load variant."""
    out = [model_info()]
    ab = getattr(S, "ablit", None)
    if ab and (ab.get("enabled") or ab.get("loaded")) and ab.get("model_id") and ab["model_id"] != S.model_id:
        entry = model_info(ab["model_id"])
        entry["hot_loaded"] = bool(ab.get("loaded"))
        out.append(entry)
    return out


def ablit_status() -> dict:
    ab = getattr(S, "ablit", None) or {}
    info = getattr(getattr(S, "engine", None), "info", None) or {}
    return {
        "supported": bool(info.get("ablit_supported", False)),
        "loaded": bool(ab.get("loaded", False)),
        "enabled": bool(ab.get("enabled", False)),
        "model_id": ab.get("model_id"),
        "aliases": list(ab.get("aliases") or []),
        "path": ab.get("path"),
        "alpha": ab.get("alpha"),
        "default_alpha": ab.get("default_alpha"),
        "layer_lo": ab.get("layer_lo"),
        "layer_hi": ab.get("layer_hi"),
        "default_active": bool(ab.get("default_active", False)),
    }


def _resolve_ablit_path(p: str) -> str:
    p = os.path.expanduser(p)
    if not os.path.isabs(p):
        cache_dir = getattr(getattr(S, "args", None), "cache_dir", "~/.cache/bnk")
        p = os.path.join(os.path.expanduser(cache_dir), p)
    return p


def ensure_ablit_loaded(path: str | None = None, model_id: str | None = None, aliases: list[str] | None = None,
                        alpha: float | None = None, default_active: bool | None = None) -> dict:
    """Hot-loads the .bnka abliteration direction into the running engine (idempotent if already loaded)."""
    ab = getattr(S, "ablit", None)
    if ab is None:
        raise ValueError("abliteration hot-load is not initialized on this server")
    with S.ablit_lock:
        target = _resolve_ablit_path(path) if path else ab.get("path")
        if not target:
            raise ValueError("no abliteration vector (.bnka) configured or provided")
        if not os.path.isfile(target):
            raise FileNotFoundError(f"abliteration vector file not found: {target}")
        need_load = (not ab["loaded"]) or (path is not None and os.path.realpath(target) != os.path.realpath(ab["path"] or ""))
        if need_load:
            res = S.engine.load_ablit(target)
            ab["path"] = res.get("path") or target
            ab["loaded"] = True
            ab["enabled"] = True
            ab["layer_lo"] = res.get("layer_lo")
            ab["layer_hi"] = res.get("layer_hi")
            ab["default_alpha"] = res.get("default_alpha")
            msg = (f"hot-loaded abliteration {ab['model_id']} from {Path(ab['path']).name} "
                   f"(layers {ab['layer_lo']}-{ab['layer_hi']}, alpha {ab['default_alpha']})")
            if getattr(S, "console", None) is not None:
                S.console.line(S.console._c("36", "⚡ ") + msg)
            if getattr(S, "telemetry", None) is not None:
                S.telemetry.bus.publish("log", {"t": time.time(), "line": "bnk: " + msg})
        if model_id:
            ab["model_id"] = str(model_id)
        if aliases is not None:
            ab["aliases"] = [str(a) for a in aliases]
        if alpha is not None:
            a_val = float(alpha)
            if a_val <= 0:
                raise ValueError("alpha must be > 0")
            ab["alpha"] = a_val
        if default_active is not None:
            ab["default_active"] = bool(default_active)
        ab["enabled"] = True
        return ablit_status()


def unload_ablit() -> dict:
    """Hot-unloads the abliteration direction from the running engine (regular model and conversations stay intact)."""
    ab = getattr(S, "ablit", None)
    if ab is None:
        raise ValueError("abliteration hot-load is not initialized on this server")
    with S.ablit_lock:
        if ab["loaded"]:
            S.engine.unload_ablit()
        ab["loaded"] = False
        ab["enabled"] = False
        ab["default_active"] = False
        msg = "unloaded abliteration (regular model active)"
        if getattr(S, "console", None) is not None:
            S.console.line(S.console._c("36", "⚡ ") + msg)
        if getattr(S, "telemetry", None) is not None:
            S.telemetry.bus.publish("log", {"t": time.time(), "line": "bnk: " + msg})
        return ablit_status()


def resolve_variant(body: dict) -> tuple[str, float]:
    """Resolves (model_id, ablit_alpha) for an incoming API request, hot-loading the abliteration vector on demand."""
    ab = getattr(S, "ablit", None)
    if not ab:
        return S.model_id, 0.0
    req_model = str(body.get("model") or "").strip()
    req_low = req_model.lower()
    explicit_alpha = body.get("ablit_alpha")
    if explicit_alpha is not None:
        a = float(explicit_alpha)
        if a == 0.0:
            return S.model_id, 0.0
        if a < 0.0:
            raise ValueError("ablit_alpha must be >= 0")
        ensure_ablit_loaded()
        return ab["model_id"], a
    names = {ab["model_id"].lower(), *(x.lower() for x in ab.get("aliases") or [])} if ab.get("model_id") else set()
    want_abl = False
    if (ab.get("enabled") or ab.get("loaded")) and req_low in names:
        want_abl = True
    elif ab.get("default_active") and req_low != S.model_id.lower():
        want_abl = True
    if not want_abl:
        return S.model_id, 0.0
    st = ensure_ablit_loaded()
    eff_alpha = st["alpha"] if st["alpha"] is not None else st["default_alpha"]
    return ab["model_id"], float(eff_alpha)


# ------------------------------------------------------------------------------------------- generation
def sampling_from(body: dict) -> dict:
    d = S.defaults
    p = {
        "temperature": float(body.get("temperature", d["temperature"])),
        "top_k": int(body.get("top_k", d["top_k"])),
        "top_p": float(body.get("top_p", d["top_p"])),
        "min_p": float(body.get("min_p", d["min_p"])),
        "presence_penalty": float(body.get("presence_penalty", d["presence_penalty"])),
        "repetition_penalty": float(body.get("repetition_penalty", d["repetition_penalty"])),
    }
    if body.get("seed") is not None:
        p["seed"] = int(body["seed"])
    for k in ("draft", "draft_min_p"):   # speculative decoding knobs (the model config sets their defaults)
        v = body.get(k, S.draft_defaults.get(k))
        if v is not None:
            p[k] = v
    return p


def run(prompt_ids: list[int], params: dict, max_tokens: int, stops: list[str], thinking: bool, emit, tools=None,
        key: dict | None = None):
    """Drives one engine request. `emit(kind, text)` receives reasoning/content pieces as they decode. `key`: the
    caller's API key record, for the usage counts per key (None: no key).
    Returns (content, reasoning, tool_calls, finish_reason, usage, timings).

    Thinking-loop guard: while the model reasons, its tokens go through a ThinkingLoopGuard. When it reports a
    loop, generation runs on to the end of the line or sentence, the engine request is cancelled, and a second one
    continues from everything generated so far plus a short wrap-up that closes the reasoning, so the model writes
    its answer in the output budget left. The engine reuses its state (the new prompt extends what it has seen),
    so the hand-over costs one short prefill however long the conversation.

    Time slices: when other requests wait for the engine (several agents sharing it), a request that has generated
    for --slice seconds gives its turn up the same way (cancel, queue again behind them, continue from everything
    generated so far). The engine parks its conversation meanwhile, so coming back costs well under a second and
    one long generation no longer holds every other agent up."""
    dec = StreamDecoder(S.tok)
    parser = make_parser(S.template, thinking, tools, tok=S.tok)
    wrap_up = (WRAP_UP.replace("\n</think>\n\n", InklingParser.WRAP_CLOSE) if S.template.inkling else
               WRAP_UP.replace("\n</think>\n\n", MistralParser.WRAP_CLOSE) if S.template.mistral else
               WRAP_UP.replace("\n</think>\n\n", MuseGlimmerParser.WRAP_CLOSE) if getattr(S.template, "muse", False) else
               WRAP_UP)
    guard = ThinkingLoopGuard() if (thinking and S.args.think_guard) else None
    cguard = content_guard() if S.args.content_guard else None
    content_loop = False
    force_at = int(os.environ.get("BNK_THINK_GUARD_TEST", "0"))   # testing: report a loop after N thinking tokens
    text_so_far = ""
    reasoning_tail = ""
    finish = "length"
    done_msg = {}
    rid = None
    t0 = time.time()
    counted = True
    generated: list[int] = []
    tail: list[int] = []          # what follows the prompt in the engine's history: generated tokens, wrap-ups
    interventions = 0
    slices = 0
    stopped = False
    first_prefill: dict = {}
    gen_ms = 0.0
    slice_s = S.args.slice

    def stream(ids: list[int], allow_guard: bool) -> str:
        """One engine request; returns 'stop' (a stop string), 'loop' (the guard), 'yield' (its time slice is up
        and others wait), or the engine's reason."""
        nonlocal rid, counted, done_msg, text_so_far, stopped, reasoning_tail, first_prefill, gen_ms, content_loop
        extra = {}
        # snapshot the engine state where the prompt's last turn begins: the next request in this conversation
        # shares everything before it (even when the client re-renders this turn's answer differently)
        # and where the first turn after a leading system message begins: other conversations with the same
        # system prompt (an agent's workers) start from that snapshot instead of reading it again
        cps = []
        if S.im_start is not None and allow_guard:
            last = len(ids) - 1 - ids[::-1].index(S.im_start) if S.im_start in ids else -1
            if ids and ids[0] == S.im_start and S.im_start in ids[1:]:
                first = ids.index(S.im_start, 1)
                if 0 < first < last:
                    cps.append(first)
            if last > 0:
                cps.append(last)
        elif S.template.mistral and allow_guard and ids:
            # Mistral 5: the prompt ends at the last [/INST] or [/TOOL_RESULTS] (the model opens its own [THINK]): a
            # snapshot there, and before the first [INST] (after the system prompt, the tools and the settings:
            # other conversations with the same system prompt)
            if S.mistral_inst is not None and S.mistral_inst in ids:
                first = ids.index(S.mistral_inst)
                if 0 < first < len(ids) - 1:
                    cps.append(first)
            cps.append(len(ids))
        elif S.template.inkling and allow_guard and ids:
            # Inkling 2: its prompt ends at the last message (the model writes its own <|message_model|> header):
            # a snapshot there (the next turn re-renders this answer without its thinking, sharing all before it)
            # and before the first user message (other conversations with the same system prompt)
            if S.ink_user is not None and S.ink_user in ids:
                first = ids.index(S.ink_user)
                if 0 < first < len(ids) - 1:
                    cps.append(first)
            cps.append(len(ids))
        elif getattr(S.template, "muse", False) and allow_guard and S.muse_start is not None and S.muse_start in ids:
            # Muse-Glimmer: turns begin at <|start|>; snapshot after the system block (second <|start|>) and at the
            # final <|start|>assistant prompt boundary for instant multi-turn and shared-system-prompt reuse
            last = len(ids) - 1 - ids[::-1].index(S.muse_start)
            first = ids.index(S.muse_start)
            if first + 1 < len(ids) and S.muse_start in ids[first + 1:]:
                second = ids.index(S.muse_start, first + 1)
                if 0 < second < last:
                    cps.append(second)
            if last > 0:
                cps.append(last)
        elif S.ds_assistant is not None and allow_guard and S.ds_assistant in ids:
            # DeepSeek: before the last <｜Assistant｜> (the next turn re-renders this answer without its reasoning,
            # so it shares everything up to there) and before the first <｜User｜> (after the system prompt).
            # Without these a DeepSeek conversation had no snapshot and every new user turn read it all again.
            last = len(ids) - 1 - ids[::-1].index(S.ds_assistant)
            if S.ds_user is not None and S.ds_user in ids:
                first = ids.index(S.ds_user)
                if 0 < first < last:
                    cps.append(first)
            if last > 0:
                cps.append(last)
        if cps:
            extra["checkpoints"] = cps
        gen = S.engine.generate(ids, {**params, **extra, "max_tokens": max_tokens - len(generated), "stop_ids": S.stop_ids},
                                on_start=lambda r: S.convs.status(cid, "reading", r))
        wrap_pending, wrap_deadline, outcome = False, 0, None
        slice_t0 = time.time()
        for ev in gen:
            rid = ev.get("_rid")
            t = ev.get("type")
            if t == "prefill":
                S.convs.status(cid, "generating", rid)
                if not first_prefill:   # the prompt's own read (not a resumed slice's): it may set the record
                    S.telemetry.prompt_read(len(prompt_ids) - (ev.get("reused") or 0), ev.get("ms") or 0)
                    S.usage.add(key=key, requests=1, input=len(prompt_ids), cached=min(ev.get("reused") or 0, len(prompt_ids)))
                first_prefill = first_prefill or ev
                slice_t0 = time.time()
                with S.lock:
                    if counted:
                        S.waiting -= 1
                        counted = False
                    S.active = {"id": rid, "started": t0, "prompt_tokens": len(prompt_ids),
                                "reused": first_prefill.get("reused"), "prefill_ms": first_prefill.get("ms"),
                                "gen_tokens": len(generated)}
            elif t == "tokens":
                if stopped:
                    continue
                generated.extend(ev["ids"])
                tail.extend(ev["ids"])
                S.usage.add(key=key, output=len(ev["ids"]))
                S.convs.produced(cid, len(ev["ids"]))
                with S.lock:
                    if S.active:
                        S.active["gen_tokens"] += len(ev["ids"])
                in_thinking = parser.mode == "reasoning"
                use_tok_parser = (not stops and isinstance(parser, OutputParser)
                                  and (parser.think_end_id is not None or parser.dsml_id is not None))
                if use_tok_parser:
                    emitted = parser.feed_tokens(ev["ids"], dec)
                    piece = "".join(txt for kind, txt in emitted if kind == "reasoning")
                else:
                    piece = dec.feed(ev["ids"])
                    if stops:
                        text_so_far += piece
                        hit = min((text_so_far.find(x) for x in stops if x and x in text_so_far), default=-1)
                        if hit >= 0:
                            cut = len(text_so_far) - hit
                            piece = piece[:max(0, len(piece) - cut)]
                            stopped = True
                            outcome = "stop"
                            S.engine.cancel(rid)
                    emitted = parser.feed(piece)
                for kind, txt in emitted:
                    emit(kind, txt)
                if cguard and not in_thinking and outcome is None and cguard.push(ev["ids"]):
                    outcome, content_loop = "length", True
                    S.engine.cancel(rid)
                if allow_guard and guard and in_thinking and parser.mode == "reasoning" and outcome is None:
                    reasoning_tail = (reasoning_tail + piece)[-200:]
                    if not wrap_pending and (guard.push(ev["ids"]) or (force_at and guard.count >= force_at)):
                        wrap_pending, wrap_deadline = True, len(generated) + 48
                    if wrap_pending and (at_clean_boundary(reasoning_tail) or len(generated) >= wrap_deadline):
                        outcome = "loop"
                        S.engine.cancel(rid)
                if (outcome is None and slice_s > 0 and time.time() - slice_t0 >= slice_s
                        and S.engine.waiters() > 0):
                    outcome = "yield"
                    S.engine.cancel(rid)
            elif t == "done":
                done_msg = ev
                gen_ms += ev.get("gen_ms") or 0
                if outcome is None:
                    outcome = ev.get("reason", "stop")
            elif t == "error":
                raise EngineError(ev.get("message", "engine error"))
        return outcome

    eff_model = getattr(REQ, "model_id", None) or getattr(S, "model_id", "")
    variant = eff_model if (params.get("ablit") or 0) != 0 else ""
    cid = S.convs.begin(prompt_ids, variant) if variant else S.convs.begin(prompt_ids)
    with S.lock:
        S.waiting += 1
    try:
        allow_guard = True
        while True:
            outcome = stream(prompt_ids + tail, allow_guard)
            if outcome == "yield" and len(generated) < max_tokens:
                slices += 1
                S.convs.status(cid, "queued")
                with S.lock:
                    if S.active and S.active["id"] == rid:
                        S.active = None
                    S.waiting += 1
                    counted = True
                continue
            if outcome == "loop":
                interventions += 1
                allow_guard = False
                room = max_tokens - len(generated)
                S.console.line(S.console._c("33", "↻ ") + f"thinking loop after {guard.count:,} thinking tokens "
                               f"({guard.last_ratio:.0%} repeated): closing the reasoning, {room:,} tokens left to answer")
                S.telemetry.bus.publish("log", {"t": time.time(), "line": f"thinking loop guard: intervened after "
                                                                           f"{guard.count} thinking tokens"})
                for kind, txt in parser.feed(dec.flush() + wrap_up):
                    emit(kind, txt)
                tail.extend(S.tok.encode(wrap_up))
                if room > 0:
                    continue
                outcome = "length"
            break
        if outcome == "yield":
            outcome = "length"
        if outcome == "stop" and stopped:
            finish = "stop"
        else:
            finish = {"stop": "stop", "length": "length", "cancel": "stop", "context": "length"}.get(outcome, "stop")
    except BaseException:
        if rid:
            S.engine.cancel(rid)
        raise
    finally:
        with S.lock:
            if counted:
                S.waiting -= 1
            if S.active and S.active["id"] == rid:
                S.active = None
        if sys.exc_info()[0] is not None:   # failed or cancelled: the conversation is free again
            S.convs.status(cid, "idle")
    for kind, txt in parser.feed(dec.flush()):
        emit(kind, txt)
    rest, content, calls = parser.finish()
    for kind, txt in rest:
        emit(kind, txt)
    if content_loop and calls:
        # a looping answer repeats its call: identical calls carry nothing, the client gets each distinct one once
        seen, distinct = set(), []
        for c in calls:
            key = (c["function"]["name"], c["function"]["arguments"])
            if key not in seen:
                seen.add(key)
                distinct.append(c)
        calls = distinct
    if calls:
        finish = "tool_calls"
    if content_loop:
        S.console.line(S.console._c("33", "↻ ") + f"answer loop after {len(generated):,} tokens "
                       f"({cguard.last_ratio:.0%} of the last {cguard.window:,} repeated): ended as {finish}"
                       + (f", {len(calls)} distinct tool call(s) kept" if calls else ""))
        S.telemetry.bus.publish("log", {"t": time.time(), "line": f"answer loop guard: ended the request after "
                                                                   f"{len(generated)} tokens"})
    truncated = parser.partial_call if (calls or finish == "length") else ""
    if truncated:
        # the generation was cut off inside a tool call: the client gets the content before it (and the complete
        # calls before it, if any), not the call's markup as text (a coding agent would read that as a broken
        # answer, or apply half an edit). Markup that never closed in an answer that stopped on its own stays in
        # the content: that is the model's own malformed output, and hiding it would hide the problem.
        if not calls:
            content = parser.clean_content.rstrip()
        S.console.line(S.console._c("33", "✂ ") + f"tool call cut off at {len(generated):,} tokens "
                       f"({len(truncated):,} characters of markup dropped)")
    usage = {"prompt_tokens": len(prompt_ids), "completion_tokens": len(generated),
             "total_tokens": len(prompt_ids) + len(generated)}
    timings = {k: done_msg.get(k) for k in ("prefill_ms", "prefill_tps", "gen_ms", "tps", "reused", "rounds",
                                             "tokens_per_round", "accepted", "drafted", "expert_miss_rate",
                                             "verify_ms", "draft_ms", "cpu_expert_ms",
                                             "lookup_rounds", "lookup_drafted", "lookup_accepted")}
    if first_prefill:   # the prompt's own read, not a resumed slice's
        ms = first_prefill.get("ms") or 0
        fresh = len(prompt_ids) - (first_prefill.get("reused") or 0)
        timings.update(prefill_ms=ms, reused=first_prefill.get("reused"), prefill_tps=fresh / (ms / 1000) if ms else 0)
    if slices or interventions:
        timings.update(gen_ms=gen_ms, tps=(len(generated) - 1) / (gen_ms / 1000) if gen_ms and generated else 0)
    if slices:
        timings["slices"] = slices + 1
    if getattr(REQ, "tokenize_ms", None) is not None:
        timings["tokenize_ms"] = round(REQ.tokenize_ms, 3)
        REQ.tokenize_ms = None
    if interventions:
        timings["thinking_loop_guard"] = interventions
    if content_loop:
        timings["content_loop_guard"] = 1
    if truncated:
        timings["truncated_tool_call"] = len(truncated)
    rec = {"id": rid, "time": time.time(), "api": getattr(REQ, "api", ""), "model": eff_model,
           "prompt_tokens": len(prompt_ids),
           "gen_tokens": usage["completion_tokens"], "finish": finish, "temperature": params.get("temperature"),
           "max_tokens": max_tokens, "thinking": thinking, "loop_guard": interventions, "conversation": cid,
           "wall_s": time.time() - t0, **timings}
    S.recent.append(rec)
    S.telemetry.bus.publish("request", rec)
    S.convs.end(cid, tail, rec)
    return content, parser.reasoning_all, calls, finish, usage, timings


TITLE_RE = re.compile(r"you are a title generator|generate a (?:short |brief )?title for this conversation", re.I)


def title_request(body: dict) -> bool:
    """A client's conversation-title request (opencode sends one with each session's first message). The model
    thinks before a title like any other answer, and given a task ("build ...") it sometimes plans the task itself
    first: thousands of tokens, minutes beside the real request. Titles need no thinking, whatever the client asks."""
    if body.get("tools") or os.environ.get("BNK_TITLE_THINK") == "1":
        return False
    for m in body.get("messages", []):
        c = m.get("content")
        text = c if isinstance(c, str) else " ".join(p.get("text", "") for p in c or [] if isinstance(p, dict))
        if TITLE_RE.search(text[:2000]):
            return True
    return False


def template_effort(eff):
    """A thinking level (OpenAI's minimal / low / medium / high / xhigh, max, or a number 1-100) in the model
    template's own terms, so a config or request can use any of them on any model."""
    num = eff if isinstance(eff, int) and not isinstance(eff, bool) else (int(eff) if isinstance(eff, str) and eff.isdigit() else None)
    tmpl = getattr(S, "template", None)
    tmpl_src = getattr(getattr(S, "tok", None), "chat_template", None) or ""
    if getattr(tmpl, "inkling", False):
        # Inkling 2: a number in [0, 0.99] or none / minimal / low / medium / high / xhigh / max
        if num is not None:
            return min(max(num, 0), 99) / 100
        return eff if eff in ("none", "minimal", "low", "medium", "high", "xhigh", "max") else "high"
    if getattr(tmpl, "mistral", False):
        # Mistral 5: low / high / max (default high); no level turns thinking off
        if num is not None:
            return "low" if num <= 50 else "high" if num < 90 else "max"
        return {"none": "low", "minimal": "low", "medium": "high", "xhigh": "max"}.get(eff, eff if eff in ("low", "high", "max") else "high")
    if getattr(tmpl, "muse", False):
        # Muse-Glimmer 1.5: low / medium / high / xhigh (default xhigh)
        if num is not None:
            return "low" if num <= 25 else "medium" if num <= 55 else "high" if num < 85 else "xhigh"
        return {"none": "low", "minimal": "low", "max": "xhigh"}.get(
            eff, eff if eff in ("low", "medium", "high", "xhigh") else "xhigh")
    if "DSML" in tmpl_src or getattr(tmpl, "native_system", False):
        # DeepSeek-V4.1: an integer budget 1-100 or low / high / max (50 / 75 / 100)
        if num is not None:
            return str(min(max(num, 1), 100))
        return {"minimal": "25", "medium": "62", "xhigh": "max"}.get(eff, eff)
    if getattr(tmpl, "qwen4", False):
        # Qwen4: low / high / xhigh (off is enable_thinking false); anything else is an error in its template
        if num is not None:
            return "low" if num <= 50 else "high" if num < 90 else "xhigh"
        return {"minimal": "low", "medium": "high", "max": "xhigh"}.get(eff, eff if eff in ("low", "high", "xhigh") else "high")
    # Qwen3.8 (and its post-trains): low / medium / xhigh
    if num is not None:
        return "low" if num <= 50 else "medium" if num < 75 else "xhigh"
    return {"minimal": "low", "high": "xhigh", "max": "xhigh"}.get(eff, eff)


def chat_prompt(body: dict) -> tuple[list[int], bool]:
    # the config's defaults (vLLM's --default-chat-template-kwargs: {"enable_thinking": false} for a model tuned
    # without thinking), then the request's
    defaults = dict(S.config.get("chat_template_kwargs") or {})
    req = body.get("chat_template_kwargs") or {}
    kwargs = {**defaults, **req}
    thinking = req.get("enable_thinking", body.get("enable_thinking", defaults.get("enable_thinking", True)))
    asked = "enable_thinking" in req or "enable_thinking" in body
    # the thinking level: the request's (its chat_template_kwargs, else a top-level reasoning_effort: pi sends that
    # for a thinking level on a "reasoning": true model), else the config's default
    if req.get("reasoning_effort") not in (None, ""):
        eff, from_request = req["reasoning_effort"], True
    elif body.get("reasoning_effort") not in (None, ""):
        eff, from_request = body["reasoning_effort"], True
    else:
        eff, from_request = defaults.get("reasoning_effort"), False
    kwargs.pop("reasoning_effort", None)
    eff = eff.strip().lower() if isinstance(eff, str) else eff
    if from_request:
        # a level asks for thinking over a config default of off, unless the request says enable_thinking itself;
        # "none" / "off" turns it off
        if eff in ("none", "off"):
            thinking = False
        elif not asked:
            thinking = True
    elif eff in ("none", "off") and not asked:   # a config default of "none"/"off": off, as enable_thinking false
        thinking = False
    if eff not in (None, "", "none", "off", "on"):
        kwargs["reasoning_effort"] = template_effort(eff)
    title = title_request(body)
    if title:
        thinking = False
    if getattr(S.template, "qwen4", False) and not thinking:
        kwargs.pop("reasoning_effort", None)   # Qwen4's template refuses a level with enable_thinking false
    if getattr(S.template, "inkling", False) and not thinking:
        kwargs["reasoning_effort"] = "none"   # Inkling's effort 0 (its card: the minimum still reasons a little)
    if getattr(S.template, "mistral", False) and not thinking:
        kwargs["reasoning_effort"] = "low"    # Mistral 5 always reasons; low is the least
    if getattr(S.template, "muse", False):
        if not thinking:
            kwargs["reasoning_effort"] = "low"
        elif "reasoning_effort" not in kwargs:
            kwargs["reasoning_effort"] = "xhigh"
        bos_id = getattr(S.tok, "ids", {}).get("bos_token_id")
        if bos_id is not None and hasattr(S.tok, "tokens") and 0 <= bos_id < len(S.tok.tokens):
            kwargs.setdefault("bos_token", S.tok.tokens[bos_id])
        else:
            kwargs.setdefault("bos_token", "<|begin_of_text|>")
    kwargs["enable_thinking"] = bool(thinking)
    messages = body.get("messages", [])
    if getattr(S.template, "native_system", False):   # DeepSeek's order of parallel tool results (and of the images in them)
        messages = call_order(messages)
    safe_messages, literal_map = shield_special_tokens(messages, getattr(S.tok, "special_re", None))
    text = S.template.render(safe_messages, tools=body.get("tools"), add_generation_prompt=True, **kwargs)
    # the rendered prompt decides, not the request: some templates (CYBER-FROST's) always open a think block
    tail = text[max(text.rfind("<|im_start|>assistant"), text.rfind("<｜Assistant｜>")):]
    thinking = "<think>" in tail and "</think>" not in tail
    if getattr(S.template, "inkling", False):   # the model opens its own thinking block; at effort 0 it seldom does
        thinking = kwargs.get("reasoning_effort") not in ("none", 0, 0.0)
    if getattr(S.template, "mistral", False):   # the model opens its own [THINK] at every level
        thinking = True
    if getattr(S.template, "muse", False):   # Muse-Glimmer opens its own to=self<|message|> reasoning channel
        thinking = True
    if title and thinking and not getattr(S.template, "inkling", False) and not getattr(S.template, "mistral", False) and not getattr(S.template, "muse", False):   # such a template's title request: an empty think block, as Qwen's own no-think renders
        text, thinking = text + "\n</think>\n\n", False
    t0 = time.perf_counter()
    ids = S.tok.encode_chat(text, literal_map=literal_map) if literal_map else S.tok.encode_chat(text)
    # each image's pad token becomes its run of placeholder ids (one per merged 32x32 block)
    REQ.images = []
    if S.images:
        ids, REQ.images = S.images.expand(ids, S.image_pad, messages)
    elif image_parts(messages):
        raise ImageError("this model has no vision encoder (no mmproj in its config)")
    REQ.tokenize_ms = (time.perf_counter() - t0) * 1e3   # reported in the response's timings
    return ids, thinking


# ------------------------------------------------------------------------------------------- HTTP
def _is_ip(s: str) -> bool:
    try:
        ipaddress.ip_address(s)
        return True
    except ValueError:
        return False


class BodyError(Exception):
    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code, self.msg = code, msg


class Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        """A client that drops its connection (a closed tab, an idle keep-alive) is not an error worth a traceback."""
        if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError, TimeoutError)):
            return
        super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "bnk"
    sys_version = ""       # no Python version in the Server header
    timeout = 120          # a client that stalls mid-request (headers, body) is dropped; streams write well within it
    _no_cors = False       # sign-in and security routes: the dashboard's own origin only
    _sid = None            # the dashboard session this request came with (set by _who)

    def log_message(self, fmt, *a):
        if S.args.verbose or S.args.log_level == "debug":
            S.console.line("http: %s %s" % (self.address_string(), fmt % a))

    # ---- access (serve/security.py)
    def _cookie(self, name: str) -> str:
        for part in (self.headers.get("Cookie") or "").split(";"):
            k, _, v = part.strip().partition("=")
            if k == name:
                return v
        return ""

    def _proxied(self) -> bool:
        """The connection comes from a trusted reverse proxy: its forwarding headers are believed."""
        if not hasattr(self, "_via_proxy"):
            self._via_proxy = S.security.trusted_proxy(self.client_address[0])
        return self._via_proxy

    def _addr(self) -> str:
        """The client's address: the proxy's word for it when the proxy is trusted (else every visitor through
        Cloudflare would share one address, and one bad key would lock them all out)."""
        if self._proxied():
            xff = [x.strip() for x in (self.headers.get("X-Forwarded-For") or "").split(",") if x.strip()]
            for cand in (self.headers.get("CF-Connecting-IP"), self.headers.get("X-Real-IP"), xff[-1] if xff else None):
                if cand and _is_ip(cand.strip()):
                    return cand.strip()
        return self.client_address[0]

    def _https(self) -> bool:
        if not self._proxied():
            return False
        if (self.headers.get("X-Forwarded-Proto") or "").split(",")[0].strip().lower() == "https":
            return True
        return '"https"' in (self.headers.get("CF-Visitor") or "")

    def _same_origin(self) -> bool:
        """The browser's Origin, when it sends one, is this server: no other site's page made the request.
        Behind a trusted proxy the public name counts too (X-Forwarded-Host: a proxy that rewrites Host)."""
        o = self.headers.get("Origin")
        if o is None:
            return True
        hosts = {self.headers.get("Host", "")}
        if self._proxied() and self.headers.get("X-Forwarded-Host"):
            hosts.add(self.headers["X-Forwarded-Host"].split(",")[0].strip())
        return any(h and o in (f"http://{h}", f"https://{h}") for h in hosts)

    def _from_dashboard(self) -> bool:
        # the custom header makes a cross-site browser request preflight, which these routes never pass
        return self._same_origin() and self.headers.get("X-Bnk-Client") == "dashboard"

    def _credentials(self) -> str:
        h = (self.headers.get("Authorization") or "").strip()
        if h[:7].lower() == "bearer ":
            return h[7:].strip()
        return (self.headers.get("x-api-key") or "").strip()

    def _who(self) -> tuple[dict | None, str, bool]:
        """(the caller's key record or None, how: "key" | "session" | "", whether credentials were sent)."""
        key = self._credentials()
        if key:   # a wrong key is refused even beside a good session cookie
            return S.security.check_key(key), "key", True
        tok = self._cookie(SESSION_COOKIE)
        if tok:
            rec, self._sid = S.security.check_session(tok)
            return rec, ("session" if rec else ""), False   # an expired cookie is not an attack
        return None, "", False

    def _deny(self, code: int, msg: str, extra=()):
        self._json(code, {"error": {"message": msg, "type": "auth" if code in (401, 403) else "rate_limit"}}, extra)
        return False

    def _gate(self, admin: bool = False, dashboard: bool = False) -> bool:
        """Whether this /v1 or /api request may go on; it is answered (401/403/429) when not. `dashboard`: the
        dashboard's data (/api), admin keys only - user keys are for the API (/v1) alone."""
        sec = S.security
        self.caller = None
        if not sec.active():
            if admin and not self._from_dashboard():
                return self._deny(403, "security settings are changed from the dashboard")
            return True
        addr = self._addr()
        if sec.blocked(addr):
            return self._deny(429, "too many failed attempts: wait a few minutes", [("Retry-After", "300")])
        rec, how, sent = self._who()
        if rec is None:
            if sent:
                sec.failed(addr)
            return self._deny(401, "invalid API key" if sent else "an API key is required "
                              "(Authorization: Bearer <key>, or x-api-key)", [("WWW-Authenticate", 'Bearer realm="bnk"')])
        # the session cookie rides along on its own: anything it does beyond reading must come from the dashboard
        if how == "session" and (self.command != "GET" or admin) and not self._from_dashboard():
            return self._deny(403, "cross-site request refused")
        if (admin or dashboard) and rec.get("role") != "admin":
            return self._deny(403, "this needs an admin key" if admin else "user keys are for the API (/v1) only")
        self.caller = rec
        return True

    def _usage_key(self) -> dict | None:
        """The API key this request's tokens count under on the Usage page: the key that passed the gate, or, with
        the key requirement off, a valid key the client sent anyway (None: no key)."""
        rec = getattr(self, "caller", None)
        if rec is None and not S.security.active() and self._credentials():
            rec = S.security.check_key(self._credentials())
        return {"id": rec.get("id"), "name": rec.get("name")} if rec else None

    def _new_session(self, kid: str) -> tuple[str, str]:
        """A sign-in for this browser: the record on the server, the cookie in the answer."""
        token = S.security.issue_session(kid, self._addr(), self.headers.get("User-Agent") or "")
        return self._session_cookie(token, SESSION_S)

    def _session_cookie(self, token: str, max_age: int) -> tuple[str, str]:
        secure = "; Secure" if self._https() else ""   # over https (via the proxy) the cookie never goes out in clear
        return ("Set-Cookie", f"{SESSION_COOKIE}={token}; Path=/; Max-Age={max_age}; HttpOnly; SameSite=Strict{secure}")

    # ---- helpers
    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        super().end_headers()

    def _cors(self):
        if self._no_cors:
            return
        allowed = S.security.origins()
        origin = self.headers.get("Origin")
        if "*" in allowed:
            self.send_header("Access-Control-Allow-Origin", "*")
        elif origin and origin in allowed:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        else:
            return
        # never Allow-Credentials: other sites' pages cannot use the dashboard's session
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Max-Age", "600")

    def _json(self, code, obj, extra=()):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        for k, v in extra:
            self.send_header(k, v)
        self._cors()
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> dict:
        """The request's JSON object; BodyError (with its HTTP status) for anything else."""
        if self.headers.get("Transfer-Encoding"):
            raise BodyError(411, "chunked request bodies are not supported: send Content-Length")
        raw = (self.headers.get("Content-Length") or "0").strip()
        if not raw.isdigit():
            raise BodyError(400, "bad Content-Length")
        n = int(raw)
        if n > MAX_BODY:
            raise BodyError(413, f"request body over {MAX_BODY >> 20} MiB (BNK_MAX_BODY_MB)")
        data = self.rfile.read(n)
        if len(data) < n:
            raise BodyError(400, "request body shorter than its Content-Length")
        try:
            obj = json.loads(data or b"{}")
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise BodyError(400, "invalid JSON") from None
        if not isinstance(obj, dict):
            raise BodyError(400, "the request body must be a JSON object")
        return obj

    def _sse_start(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self._cors()
        self.end_headers()
        self.close_connection = True
        # SSE comment pings while nothing else is sent (queued behind another request, a long prompt being read):
        # clients drop a stream whose body is silent for a while (Node's undici after 300 s: UND_ERR_BODY_TIMEOUT)
        self._wlock = threading.Lock()
        self._last_write = time.time()
        self._hb_stop = threading.Event()
        threading.Thread(target=self._heartbeat, daemon=True).start()

    def _heartbeat(self, every: float = 15.0):
        while not self._hb_stop.wait(5.0):
            if time.time() - self._last_write >= every:
                try:
                    self._write(b": ping\n\n")
                except (BrokenPipeError, ConnectionResetError, OSError, ValueError):
                    self._hb_stop.set()   # the client is gone: the dashboard stream's loop ends on it
                    return

    def _write(self, data: bytes):
        with self._wlock:
            self.wfile.write(data)
            self.wfile.flush()
            self._last_write = time.time()

    def finish(self):
        if getattr(self, "_hb_stop", None) is not None:
            self._hb_stop.set()
        super().finish()

    def _sse(self, obj, event: str | None = None):
        s = (f"event: {event}\n" if event else "") + "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"
        self._write(s.encode())

    # ---- routes
    def _route(self) -> str:
        path = self.path.split("?")[0]
        self._no_cors = path.startswith(("/api/security", "/api/auth"))
        self._sid = None   # a kept-alive connection serves several requests
        return path

    def do_OPTIONS(self):
        self._route()
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        path = self._route()
        try:
            self._get(path)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            traceback.print_exc()
            try:
                self._json(500, {"error": {"message": str(e), "type": type(e).__name__}})
            except Exception:
                pass

    def do_DELETE(self):
        path = self._route()
        try:
            if not self._gate():
                return
            if path.startswith("/v1/responses/"):
                rid = path[len("/v1/responses/"):]
                if S.responses.delete(rid):
                    return self._json(200, {"id": rid, "object": "response", "deleted": True})
                return self._json(404, {"error": {"message": "no such response", "type": "invalid_request_error"}})
            self._json(404, {"error": {"message": "not found"}})
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _get(self, path: str):
        if path == "/health":
            up = S.engine.alive() and S.engine.ready.is_set()   # not while the engine is (re)loading
            return self._json(200 if up else 503, {"status": "ok" if up else "down"})
        if path == "/api/auth/status":
            return self._json(200, self._auth_status())
        if not (path.startswith("/v1/") or path.startswith("/api/")):
            # the dashboard: files of the build, and index.html for anything else (client-side routes)
            return self._static(path.lstrip("/") or "index.html")
        if not self._gate(admin=path.startswith("/api/security"), dashboard=path.startswith("/api/")):
            return
        if path == "/v1/models":
            return self._json(200, {"object": "list", "data": models_list()})
        if path == "/api/ablit":
            return self._json(200, ablit_status())
        if path.startswith("/v1/responses/"):
            got = S.responses.get(path[len("/v1/responses/"):])
            if not got:
                return self._json(404, {"error": {"message": "no such response", "type": "invalid_request_error"}})
            return self._json(200, got[0])
        if path == "/api/stats":
            return self._json(200, self._overview())
        if path == "/api/stream":
            return self._stream()
        if path == "/api/usage":
            rep = S.usage.report()
            # each key's state now: its role and prefix while it exists, revoked once it is gone
            live = {k["id"]: k for k in S.security.public()["keys"]}
            if S.security.forced:
                live["cli"] = {"role": "admin", "prefix": ""}
            for k in rep["keys"]:
                cur = live.get(k["key_id"])
                k["role"], k["prefix"] = (cur or {}).get("role"), (cur or {}).get("prefix")
                k["revoked"] = bool(k["key_id"]) and cur is None
            return self._json(200, rep)
        if path == "/api/layers":
            q = dict(x.split("=", 1) for x in self.path.partition("?")[2].split("&") if "=" in x)
            w = q.get("window", "life")
            try:
                sec = None if w == "life" else float(w)
            except ValueError:
                sec = -1.0
            if sec is not None and not 0 < sec <= 10 * 365 * 86400:
                return self._json(400, {"error": {"message": "window: seconds, or life"}})
            return self._json(200, S.telemetry.layer_window(sec))
        if path == "/api/security":
            return self._json(200, self._security_view())
        return self._json(404, {"error": {"message": "not found"}})

    def _security_view(self) -> dict:
        view = S.security.public()
        for x in view["sessions"]:
            x["current"] = x["id"] == self._sid
        return {**view, "request": {"peer": self.client_address[0], "client": self._addr(),
                                                   "proxied": self._proxied(), "https": self._https()}}

    def _auth_status(self) -> dict:
        active = S.security.active()
        rec, _, _ = self._who()
        return {"active": active, "authenticated": rec is not None or not active,
                "role": rec["role"] if rec else (None if active else "admin"),
                "name": rec["name"] if rec else None, "forced": S.security.forced}

    def _login(self):
        """The dashboard trades a key for a session cookie (HttpOnly: page scripts never see the key again)."""
        if not self._from_dashboard():
            return self._deny(403, "sign in from the dashboard")
        addr = self._addr()
        if S.security.blocked(addr):
            return self._deny(429, "too many failed attempts: wait a few minutes", [("Retry-After", "300")])
        body = self._body()
        rec = S.security.check_key(str(body.get("key") or "").strip())
        if rec is None:
            S.security.failed(addr)
            return self._deny(401, "invalid key")
        if rec.get("role") != "admin":   # the dashboard is the owner's: user keys reach the API only
            return self._deny(403, "this key is for the API only: sign in with an admin key")
        return self._json(200, {"ok": True, "role": rec["role"], "name": rec["name"]}, [self._new_session(rec["id"])])

    def _logout(self):
        if not self._from_dashboard():
            return self._deny(403, "sign out from the dashboard")
        tok = self._cookie(SESSION_COOKIE)
        if tok:   # the record goes, so a copy of this cookie stops working too
            _, sid = S.security.check_session(tok)
            if sid:
                S.security.end_session(sid)
        return self._json(200, {"ok": True}, [self._session_cookie("", 0)])

    def _security_post(self, path: str, body: dict):
        sec = S.security
        try:
            if path == "/api/security/keys":
                role = body.get("role", "user")
                rec, key = sec.create_key(body.get("name", ""), role if role in ROLES else "")
                return self._json(200, {"key": rec, "secret": key})
            if path == "/api/security/keys/revoke":
                sec.revoke(str(body.get("id", "")))
                return self._json(200, self._security_view())
            if path == "/api/security/enabled":
                on = body.get("enabled")
                if not isinstance(on, bool):
                    raise ValueError("enabled: true or false")
                was = sec.active()
                sec.set_enabled(on)
                extra = []
                if on and not was:   # whoever turns it on stays signed in (as the first admin key)
                    first = sec.first_admin()
                    kid = first["id"] if first else ("cli" if sec.forced else None)
                    if kid:
                        extra.append(self._new_session(kid))
                return self._json(200, self._security_view(), extra)
            if path == "/api/security/proxies":
                sec.set_proxies(body.get("proxies"))
                return self._json(200, self._security_view())
            if path == "/api/security/origins":
                sec.set_origins(body.get("origins"))
                return self._json(200, self._security_view())
            if path == "/api/security/logout-all":
                sec.logout_all(keep=self._sid)   # every browser but this one
                return self._json(200, self._security_view())
            if path == "/api/security/sessions/revoke":
                if not sec.end_session(str(body.get("id", ""))):
                    raise KeyError("no such session")
                return self._json(200, self._security_view())
        except ValueError as e:
            return self._json(400, {"error": {"message": str(e)}})
        except KeyError as e:
            return self._json(404, {"error": {"message": e.args[0] if e.args else "not found"}})
        return self._json(404, {"error": {"message": "not found"}})

    def _overview(self) -> dict:
        with S.lock:
            waiting = S.waiting
        info = S.engine.info
        return {"model": S.model_id, "uptime": time.time() - S.started, "started": S.started,
                "alive": S.engine.alive(), "waiting": waiting, "defaults": S.defaults,
                "ablit": ablit_status(),
                "engine": {"n_ctx": info.get("n_ctx"), "n_vocab": info.get("n_vocab"), "mtp": info.get("mtp"),
                           "name": info.get("model"), "args": S.engine.args, "config": S.config_name,
                           "env": S.engine_env,
                           "effort": (S.config.get("chat_template_kwargs") or {}).get("reasoning_effort"),
                           "reasoning": reasoning_capabilities()},
                "gpu": S.telemetry.gpu.static, "live": S.telemetry.live(),
                "history": list(S.telemetry.history), "recent": list(S.recent),
                "conversations": S.convs.snapshot(),
                "log": list(S.engine.log_tail)[-200:]}

    def _stream(self):
        """Server-sent events: `init` (everything), then `live` (~4/s), `sample` (1/s), `request`, `log`."""
        q = S.telemetry.bus.subscribe()
        try:
            self._sse_start()
            self._sse(self._overview(), "init")
            while True:   # the heartbeat keeps proxies and the browser from timing the stream out
                try:
                    event, data = q.get(timeout=10)
                    self._sse(data, event)
                except queue.Empty:
                    if self._hb_stop.is_set():
                        break
                    if S.security.active() and self._who()[0] is None:
                        break
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            S.telemetry.bus.unsubscribe(q)

    def _static(self, name):
        root = WEB.resolve()
        p = (WEB / name).resolve()
        if not p.is_relative_to(root) or not p.is_file():
            p = root / "index.html"
            if not p.is_file():
                return self._json(404, {"error": {"message": "dashboard not built: cd serve/web && npm run build"}})
        data = p.read_bytes()
        ctype = {".html": "text/html; charset=utf-8", ".js": "application/javascript", ".css": "text/css",
                 ".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon", ".woff2": "font/woff2",
                 ".json": "application/json"}.get(p.suffix, "application/octet-stream")
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        # hashed build assets never change; the page itself is always revalidated
        self.send_header("Cache-Control", "public, max-age=31536000, immutable" if "/assets/" in str(p) else "no-cache")
        if p.suffix == ".html":
            self.send_header("Content-Security-Policy", CSP)
            self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        path = self._route()
        REQ.api = {"/v1/chat/completions": "openai", "/v1/completions": "completions",
                   "/v1/messages": "anthropic", "/v1/responses": "responses"}.get(path, path)
        if self.headers.get("X-Bnk-Client") == "dashboard":
            REQ.api = "dashboard"
        try:
            if path in ("/api/auth/login", "/api/auth/logout"):
                return self._login() if path.endswith("login") else self._logout()
            if not self._gate(admin=path.startswith("/api/security"), dashboard=path.startswith("/api/")):
                return
            # a browser page posting anything but JSON (a form, text/plain) skips the CORS preflight: refuse it
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if self.headers.get("Origin") is not None and ctype != "application/json":
                return self._json(415, {"error": {"message": "send Content-Type: application/json"}})
            body = self._body()
        except BodyError as e:
            self.close_connection = True   # the unread rest of the body would be taken for the next request
            return self._json(e.code, {"error": {"message": e.msg}})
        except (BrokenPipeError, ConnectionResetError):
            return
        try:
            if path.startswith("/api/security/"):
                return self._security_post(path, body)
            if path == "/api/ablit/load":
                try:
                    return self._json(200, ensure_ablit_loaded(
                        path=body.get("path"), model_id=body.get("model_id"), aliases=body.get("aliases"),
                        alpha=body.get("alpha"), default_active=body.get("default")))
                except (ValueError, FileNotFoundError, EngineError) as e:
                    return self._json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
            if path == "/api/ablit/unload":
                try:
                    return self._json(200, unload_ablit())
                except (ValueError, EngineError) as e:
                    return self._json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
            if path == "/v1/chat/completions":
                return self._chat(body)
            if path == "/v1/completions":
                return self._completions(body)
            if path == "/v1/messages":
                return self._anthropic(body)
            if path == "/v1/responses":
                return self._responses(body)
            if path == "/api/reset":
                return self._json(200, {"ok": True})
            self._json(404, {"error": {"message": "not found"}})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            traceback.print_exc()
            try:
                self._json(500, {"error": {"message": str(e), "type": type(e).__name__}})
            except Exception:
                pass

    # ---- OpenAI chat
    def _chat(self, body):
        try:
            prompt, thinking = chat_prompt(body)
        except ImageError as e:
            return self._json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
        if len(prompt) >= S.engine.info.get("n_ctx", 1 << 30):
            return self._json(400, {"error": {"message": f"prompt of {len(prompt)} tokens exceeds the context"}})
        max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or S.args.max_tokens)
        stops = body.get("stop") or []
        if isinstance(stops, str):
            stops = [stops]
        params = sampling_from(body)
        try:
            model, ablit_alpha = resolve_variant(body)
        except (ValueError, FileNotFoundError, EngineError) as e:
            return self._json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
        if ablit_alpha != 0.0:
            params["ablit"] = ablit_alpha
        REQ.model_id = model
        if REQ.images:
            params["images"] = REQ.images
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = now()
        if not body.get("stream"):
            content, reasoning, calls, finish, usage, timings = run(prompt, params, max_tokens, stops, thinking,
                                                                    lambda k, t: None, tools=body.get("tools"), key=self._usage_key())
            msg = {"role": "assistant", "content": content if (content or not calls) else None}
            if reasoning:
                msg["reasoning_content"] = reasoning
            if calls:
                msg["tool_calls"] = calls
            return self._json(200, {"id": cid, "object": "chat.completion", "created": created, "model": model,
                                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                                    "usage": usage, "timings": timings})
        self._sse_start()
        base = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model}
        self._sse({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""},
                                        "finish_reason": None}]})

        def emit(kind, txt):
            if not txt:
                return
            key = "reasoning_content" if kind == "reasoning" else "content"
            self._sse({**base, "choices": [{"index": 0, "delta": {key: txt}, "finish_reason": None}]})

        content, reasoning, calls, finish, usage, timings = run(prompt, params, max_tokens, stops, thinking, emit,
                                                                tools=body.get("tools"), key=self._usage_key())
        if calls:
            self._sse({**base, "choices": [{"index": 0, "delta": {"tool_calls": [
                {"index": i, **c} for i, c in enumerate(calls)]}, "finish_reason": None}]})
        self._sse({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "timings": timings})
        if (body.get("stream_options") or {}).get("include_usage"):
            self._sse({**base, "choices": [], "usage": usage})
        self._write(b"data: [DONE]\n\n")

    # ---- OpenAI completions
    def _completions(self, body):
        prompt = body.get("prompt", "")
        if isinstance(prompt, list):
            prompt = prompt[0] if prompt and isinstance(prompt[0], str) else ""
        ids = S.tok.encode(prompt)
        max_tokens = int(body.get("max_tokens") or 256)
        stops = body.get("stop") or []
        if isinstance(stops, str):
            stops = [stops]
        params = sampling_from(body)
        try:
            model, ablit_alpha = resolve_variant(body)
        except (ValueError, FileNotFoundError, EngineError) as e:
            return self._json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
        if ablit_alpha != 0.0:
            params["ablit"] = ablit_alpha
        REQ.model_id = model
        cid = "cmpl-" + uuid.uuid4().hex[:24]
        if not body.get("stream"):
            content, _, _, finish, usage, timings = run(ids, params, max_tokens, stops, False, lambda k, t: None,
                                                        key=self._usage_key())
            return self._json(200, {"id": cid, "object": "text_completion", "created": now(), "model": model,
                                    "choices": [{"index": 0, "text": content, "finish_reason": finish}],
                                    "usage": usage, "timings": timings})
        self._sse_start()

        def emit(kind, txt):
            if txt:
                self._sse({"id": cid, "object": "text_completion", "created": now(), "model": model,
                           "choices": [{"index": 0, "text": txt, "finish_reason": None}]})

        _, _, _, finish, usage, _ = run(ids, params, max_tokens, stops, False, emit, key=self._usage_key())
        self._sse({"id": cid, "object": "text_completion", "created": now(), "model": model,
                   "choices": [{"index": 0, "text": "", "finish_reason": finish}], "usage": usage})
        self._write(b"data: [DONE]\n\n")

    # ---- OpenAI Responses (serve/responses.py translates it to and from the chat path)
    def _responses(self, body):
        try:
            prev = None
            if body.get("previous_response_id"):
                got = S.responses.get(str(body["previous_response_id"]))
                if not got:
                    raise responses.RequestError(f"previous response {body['previous_response_id']!r} not found "
                                                 "(not stored, or dropped from the server's store)",
                                                 "previous_response_id")
                prev = got[1]
            tr = responses.translate(body, prev)
        except responses.RequestError as e:
            return self._json(e.code, e.payload())
        try:
            prompt, thinking = chat_prompt(tr.chat)
        except ImageError as e:
            return self._json(400, {"error": {"message": str(e), "type": "invalid_request_error", "param": "input"}})
        if len(prompt) >= S.engine.info.get("n_ctx", 1 << 30):
            return self._json(400, {"error": {"message": f"prompt of {len(prompt)} tokens exceeds the context",
                                              "type": "invalid_request_error", "code": "context_length_exceeded"}})
        max_tokens = tr.max_tokens or S.args.max_tokens
        params = sampling_from(body)
        try:
            model, ablit_alpha = resolve_variant(body)
        except (ValueError, FileNotFoundError, EngineError) as e:
            return self._json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
        if ablit_alpha != 0.0:
            params["ablit"] = ablit_alpha
        REQ.model_id = model
        if REQ.images:
            params["images"] = REQ.images
        stream = bool(body.get("stream"))
        out = responses.Builder(body, model, tr.tools,
                                send=(lambda ev: self._sse(ev, ev["type"])) if stream else None)
        if stream:
            self._sse_start()
            out.start()
        try:
            content, reasoning, calls, finish, usage, timings = run(
                prompt, params, max_tokens, [], thinking, out.piece if stream else (lambda k, t: None),
                tools=tr.chat.get("tools"), key=self._usage_key())
        except (BrokenPipeError, ConnectionResetError):
            raise
        except Exception as e:
            if not stream:
                raise
            traceback.print_exc()
            return out.failed(str(e))
        rtok = len(S.tok.encode(reasoning)) if reasoning else 0
        resp = out.finish(content, reasoning, calls, finish, usage, (timings or {}).get("reused"), rtok)
        if body.get("store", True):
            S.responses.put(resp, tr.history + [responses.assistant_message(content, reasoning, calls)])
        if not stream:
            return self._json(200, {**resp, "timings": timings})

    # ---- Anthropic messages
    def _anthropic(self, body):
        msgs = []
        system = body.get("system")
        if system:
            msgs.append({"role": "system", "content": system if isinstance(system, str) else
                         "\n".join(b.get("text", "") for b in system if b.get("type") == "text")})
        for m in body.get("messages", []):
            c = m.get("content")
            if isinstance(c, str):
                msgs.append({"role": m["role"], "content": c})
                continue
            text, reasoning, calls, results = [], "", [], []
            images = []   # OpenAI parts, in order with the text (a message with images keeps its content a list)
            for b in c or []:
                t = b.get("type")
                if t == "text":
                    text.append(b.get("text", ""))
                    images.append({"type": "text", "text": b.get("text", "")})
                elif t == "image":
                    try:
                        images.append(anthropic_image(b))
                    except ImageError as e:
                        return self._json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": str(e)}})
                elif t == "thinking":
                    reasoning += b.get("thinking", "")
                elif t == "tool_use":
                    calls.append({"id": b.get("id"), "type": "function",
                                  "function": {"name": b.get("name"), "arguments": b.get("input") or {}}})
                elif t == "tool_result":
                    rc = b.get("content")
                    if isinstance(rc, list):
                        if any(x.get("type") == "image" for x in rc):   # a screenshot tool: the parts stay a list
                            try:
                                rc = [anthropic_image(x) if x.get("type") == "image" else {"type": "text", "text": x.get("text", "")}
                                      for x in rc if x.get("type") in ("text", "image")]
                            except ImageError as e:
                                return self._json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": str(e)}})
                        else:
                            rc = "\n".join(x.get("text", "") for x in rc if x.get("type") == "text")
                    results.append(rc or "")
            if results:
                for r in results:
                    msgs.append({"role": "tool", "content": r})
                if any(p["type"] != "text" for p in images):
                    msgs.append({"role": "user", "content": images})
                elif text:
                    msgs.append({"role": "user", "content": "\n".join(text)})
                continue
            mm = {"role": m["role"], "content": images if any(p["type"] != "text" for p in images) else "\n".join(text)}
            if reasoning:
                mm["reasoning_content"] = reasoning
            if calls:
                mm["tool_calls"] = calls
            msgs.append(mm)
        tools = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                                   "parameters": t.get("input_schema", {})}}
                 for t in body.get("tools") or []]
        thinking = (body.get("thinking") or {}).get("type") == "enabled"
        oa = {"messages": msgs, "tools": tools or None, "chat_template_kwargs": {"enable_thinking": thinking}}
        try:
            prompt, thinking = chat_prompt(oa)
        except ImageError as e:
            return self._json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": str(e)}})
        max_tokens = int(body.get("max_tokens") or S.args.max_tokens)
        params = sampling_from(body)
        try:
            model, ablit_alpha = resolve_variant(body)
        except (ValueError, FileNotFoundError, EngineError) as e:
            return self._json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": str(e)}})
        if ablit_alpha != 0.0:
            params["ablit"] = ablit_alpha
        REQ.model_id = model
        if REQ.images:
            params["images"] = REQ.images
        stops = body.get("stop_sequences") or []
        mid = "msg_" + uuid.uuid4().hex[:24]

        def to_blocks(content, reasoning, calls):
            blocks = []
            if reasoning:
                blocks.append({"type": "thinking", "thinking": reasoning, "signature": ""})
            if content:
                blocks.append({"type": "text", "text": content})
            for c in calls:
                blocks.append({"type": "tool_use", "id": c["id"].replace("call_", "toolu_"), "name": c["function"]["name"],
                               "input": json.loads(c["function"]["arguments"])})
            return blocks

        stop_map = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}
        if not body.get("stream"):
            content, reasoning, calls, finish, usage, _ = run(prompt, params, max_tokens, stops, thinking,
                                                              lambda k, t: None, tools=body.get("tools"), key=self._usage_key())
            return self._json(200, {"id": mid, "type": "message", "role": "assistant", "model": model,
                                    "content": to_blocks(content, reasoning, calls),
                                    "stop_reason": stop_map.get(finish, "end_turn"), "stop_sequence": None,
                                    "usage": {"input_tokens": usage["prompt_tokens"],
                                              "output_tokens": usage["completion_tokens"]}})
        self._sse_start()
        self._sse({"type": "message_start", "message": {"id": mid, "type": "message", "role": "assistant",
                                                        "model": model, "content": [], "stop_reason": None,
                                                        "usage": {"input_tokens": len(prompt), "output_tokens": 0}}},
                  "message_start")
        st = {"idx": -1, "kind": None}

        def emit(kind, txt):
            if not txt:
                return
            if st["kind"] != kind:
                if st["kind"] is not None:
                    self._sse({"type": "content_block_stop", "index": st["idx"]}, "content_block_stop")
                st["idx"] += 1
                st["kind"] = kind
                blk = {"type": "thinking", "thinking": ""} if kind == "reasoning" else {"type": "text", "text": ""}
                self._sse({"type": "content_block_start", "index": st["idx"], "content_block": blk},
                          "content_block_start")
            delta = {"type": "thinking_delta", "thinking": txt} if kind == "reasoning" else {"type": "text_delta",
                                                                                              "text": txt}
            self._sse({"type": "content_block_delta", "index": st["idx"], "delta": delta}, "content_block_delta")

        content, reasoning, calls, finish, usage, _ = run(prompt, params, max_tokens, stops, thinking, emit,
                                                          tools=body.get("tools"), key=self._usage_key())
        if st["kind"] is not None:
            self._sse({"type": "content_block_stop", "index": st["idx"]}, "content_block_stop")
        for c in calls:
            st["idx"] += 1
            self._sse({"type": "content_block_start", "index": st["idx"],
                       "content_block": {"type": "tool_use", "id": c["id"].replace("call_", "toolu_"),
                                         "name": c["function"]["name"], "input": {}}}, "content_block_start")
            self._sse({"type": "content_block_delta", "index": st["idx"],
                       "delta": {"type": "input_json_delta", "partial_json": c["function"]["arguments"]}},
                      "content_block_delta")
            self._sse({"type": "content_block_stop", "index": st["idx"]}, "content_block_stop")
        self._sse({"type": "message_delta", "delta": {"stop_reason": stop_map.get(finish, "end_turn"),
                                                      "stop_sequence": None},
                   "usage": {"output_tokens": usage["completion_tokens"]}}, "message_delta")
        self._sse({"type": "message_stop"}, "message_stop")


def main():
    global S
    ap = argparse.ArgumentParser(description="bnk inference server")
    ap.add_argument("--model", required=True, help="first GGUF shard of the model")
    ap.add_argument("--mtp", default="", help="MTP draft layer GGUF (speculative decoding)")
    ap.add_argument("--ple-gguf", default="", help="GGUF holding the PLE table (when the model has none, or to replace its own)")
    ap.add_argument("--mmproj", default="", help="the vision encoder GGUF (images in chat requests)")
    ap.add_argument("--image-max-tokens", type=int, default=int(os.environ.get("BNK_IMAGE_MAX_TOKENS", "4096")),
                    help="largest image in tokens (one per 32x32 pixels; bigger images are scaled down)")
    ap.add_argument("--draft", type=int, default=3)
    ap.add_argument("--draft-vocab", default="", help="int32 token ids the drafter may propose (faster drafts)")
    ap.add_argument("--ctx", type=int, default=262144, help="maximum context (the model's native 256K by default)")
    ap.add_argument("--profile", default="", help="expert ranking for the initial VRAM cache")
    ap.add_argument("--counts", default="", help="file to learn expert routing counts in")
    ap.add_argument("--engine", default=str(ROOT.parent / "build" / "bnk"))
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    # BNK_API_KEY is a client-side variable (the key a client sends); the server never reads it as an admin key
    ap.add_argument("--api-key", default=os.environ.get("BNK_SERVER_API_KEY", ""))
    ap.add_argument("--max-tokens", type=int, default=8192, help="default completion budget")
    ap.add_argument("--slice", type=float, default=float(os.environ.get("BNK_SLICE_S", "10")),
                    help="seconds a request generates before giving its turn to waiting ones (0 = never)")
    ap.add_argument("--slots", type=int, default=int(os.environ.get("BNK_SLOTS", "3")),
                    help="conversations decoded at once, batched (several agents); 1 = one at a time")
    ap.add_argument("--park-gib", type=float, default=float(os.environ.get("BNK_PARK_GIB", "24")),
                    help="host RAM for parked conversations (several clients taking turns; 0 = off)")
    ap.add_argument("--ink-split-gpu", action="store_true", default=os.environ.get("BNK_INK_SPLIT_GPU", "0") == "1",
                    help="Inkling: one engine per GPU instead of tensor parallel over both (two agents ~+47%% together, "
                         "one ~-11%%, one conversation per GPU, context --split-ctx; BNK_INK_SPLIT_GPU=1)")
    ap.add_argument("--split-ctx", type=int, default=int(os.environ.get("BNK_INK_SPLIT_CTX", "131072")),
                    help="the context of each engine with --ink-split-gpu (one GPU holds ~128K beside Inkling's weights)")
    ap.add_argument("--gpus", default=os.environ.get("BNK_GPUS", "all"),
                    help="CUDA devices to run on, e.g. 0,1 (several: the layers are split between them); all = every GPU")
    ap.add_argument("--split", default=os.environ.get("BNK_SPLIT_LAYERS", ""),
                    help="first layer of each GPU after the first, e.g. 25 (default: balanced by memory)")
    ap.add_argument("--cache-gib", default=os.environ.get("BNK_CACHE_GIB", ""),
                    help="per-GPU VRAM expert cache budget in GiB (e.g. 8 or 7.5,10.5 or 0 for 100%% RAM/CPU offload; default: auto)")
    ap.add_argument("--threads", type=int, default=None,
                    help="CPU worker threads for offloaded/missed experts (default: auto / 24)")
    ap.add_argument("--offload", action="store_true",
                    help="force hybrid VRAM/RAM expert offloading (NemoChonk auto-enables this when experts do not fit in VRAM)")
    ap.add_argument("--kv8", action="store_true",
                    help="use 8-bit Q8 K/V attention cache instead of FP16 (works across Qwen, dense, and NemoChonk)")
    ap.add_argument("--kv-type", choices=("f16", "q8", "fp8", "nvfp4", "bnkv", "bnkv3", "bnko", "bnkv6", "bnkv5"), default="",
                    help="K/V cache cell format (f16, q8, fp8, nvfp4, bnkv, bnkv3, bnko, bnkv6, bnkv5)")
    ap.add_argument("--vram-reserve-gib", type=float, default=None,
                    help="VRAM reserve to leave free per GPU in GiB")
    ap.add_argument("--adapt-every", type=int, default=None,
                    help="decode forwards between adaptive expert cache updates (0 = static cache)")
    ap.add_argument("--adapt-swaps", type=int, default=None,
                    help="max expert swaps started per adaptive cache update")
    ap.add_argument("--no-graphs", action="store_true",
                    help="disable CUDA graph capture for decode")
    ap.add_argument("--config", default="",
                    help="model config JSON (configs/*.json): sampling, speculation, guard, engine_args, server_args")
    ap.add_argument("--effort", default=os.environ.get("BNK_EFFORT", ""),
                    help="default thinking level for requests that send none (low / high / xhigh, none = off; mapped "
                         "to the model's own levels; a request's level still wins), over the config's; BNK_EFFORT")
    ap.add_argument("--no-think-guard", dest="think_guard", action="store_false", default=None,
                    help="disable the thinking-loop guard (it closes reasoning that keeps repeating itself)")
    ap.add_argument("--no-content-guard", dest="content_guard", action="store_false", default=None,
                    help="disable the answer's loop guard (it ends an answer that keeps repeating itself as `length`)")
    ap.add_argument("--model-id", default="")
    ap.add_argument("--ablit-vec", default="", help="hot-loadable rank-1 abliteration vector (.bnka, tools/extract_ablit.py)")
    ap.add_argument("--ablit-model-id", default="", help="model ID advertised for the hot-loaded abliterated variant")
    ap.add_argument("--ablit-alpha", type=float, default=None, help="override abliteration projection strength (default: from .bnka)")
    ap.add_argument("--ablit-preload", action="store_true", help="preload the .bnka vector at startup instead of lazy hot-loading on first request")
    ap.add_argument("--cache-dir", default="~/.cache/bnk")
    ap.add_argument("--log", default="", help="engine log file")
    ap.add_argument("--verbose", action="store_true", help="log HTTP requests")
    ap.add_argument("--log-level", choices=LEVELS, default=os.environ.get("BNK_LOG_LEVEL", "info"),
                    help="terminal output: quiet, info (requests + live status), debug (+ telemetry, engine log)")
    ap.add_argument("engine_args", nargs="*", help="extra engine arguments (after --)")
    # the config's "server_args" are read as if typed before the command line, so the command line still wins
    known, _ = ap.parse_known_args()
    server_args = []
    if known.config:
        server_args = json.loads(Path(known.config).read_text()).get("server_args", [])
        if not isinstance(server_args, list) or not all(isinstance(a, str) for a in server_args):
            ap.error(f"{known.config}: server_args must be a list of strings")
        if any(a.split("=")[0] in ("--config", "--model") for a in server_args):
            ap.error(f"{known.config}: server_args cannot set --config or --model")
    args = ap.parse_args(server_args + sys.argv[1:])
    S = State(args)
    print(f"bnk: starting the engine for {S.model_id} ...", flush=True)
    if args.log_level != "quiet":
        publish = S.engine.on_log

        def on_log(line: str):
            if not S.engine.ready.is_set():   # the engine's load progress, until it is ready, timed from its start
                t0 = S.engine.started_at
                print(f"  [{time.time() - t0:6.1f} s] {line}" if t0 else f"  {line}", flush=True)
            publish(line)
        S.engine.on_log = on_log
    def on_restart(code):
        print(f"bnk: the engine exited (code {code}); restarting it - parked conversations are gone, their next "
              f"turns read their prompts again", flush=True)
        with S.convs.lock:
            S.convs.on_gpu.clear()
    S.engine.on_restart = on_restart
    S.engine.start()
    S.convs.slots = S.engine.slots()
    info = S.engine.info
    if info.get("ablit_loaded"):
        S.ablit["loaded"] = True
        S.ablit["layer_lo"] = info.get("ablit_layer_lo")
        S.ablit["layer_hi"] = info.get("ablit_layer_hi")
        S.ablit["default_alpha"] = info.get("ablit_alpha")
    print(f"bnk: ready after {time.time() - S.engine.started_at:.1f} s - {info.get('model')} | context {info.get('n_ctx')} | MTP {'on' if info.get('mtp') else 'off'}"
          f" | loop guards: thinking {'on' if args.think_guard else 'off'}, answer {'on' if args.content_guard else 'off'}"
          f" | tokenizer {S.tok.backend}", flush=True)
    if S.ablit.get("enabled"):
        st_lbl = "preloaded" if S.ablit["loaded"] else "hot-load on demand"
        print(f"bnk: abliterated variant {S.ablit['model_id']} ({st_lbl}, vector {S.ablit['path']}); "
              f"default stays {S.model_id}", flush=True)
    d = S.defaults
    print(f"bnk: defaults - temperature {d['temperature']} · top_p {d['top_p']} · top_k {d['top_k']}"
          + (f" · draft {S.draft_defaults.get('draft')} (cutoff {S.draft_defaults.get('draft_min_p')})" if S.draft_defaults else "")
          + (f" · config {Path(args.config).name}" if args.config else ""), flush=True)
    srv = Server((args.host, args.port), Handler)
    srv.daemon_threads = True
    print(f"bnk: listening on http://{args.host}:{args.port}  (UI at /, OpenAI API at /v1)", flush=True)
    sec = S.security.public()
    print(f"bnk: API keys {'required' if sec['active'] else 'not required'}"
          + (" (--api-key)" if sec["forced"] else "") + f" - {len(sec['keys'])} stored, Security page or "
          f"python -m serve.security", flush=True)
    def on_term(*_):   # SIGTERM like Ctrl-C: the engine gets its quit and keeps its conversations (DeepSeek: to disk)
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        S.security.flush()
        S.engine.stop()


if __name__ == "__main__":
    main()
