#!/usr/bin/env python3
"""bnk <-> LLaDA3.0-Live GGUF Web & Delegation Bridge.

Runs inclusionAI/LLaDA3.0-Live natively via GGML / llama.cpp on a dedicated GPU
(typically GPU 2 in a 2+1 V100 split) while wiring its full-duplex browser UI and
asynchronous <delegation> tasks directly to a running bnk server on GPUs 0,1
(Qwen4, Mistral 5 Nano, Inkling 2 Mini, Flash-Next, Muse-Glimmer, etc.).

Keeps the upstream LLaDA3.0-Live checkout completely unmodified.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import ipaddress
import json
import logging
import os
from pathlib import Path
import queue
import re
import sys
import time
from urllib.parse import urlsplit
import uuid

import numpy as np
import requests


def _add_runtime_paths(voice_repo: Path, llama_cpp: Path) -> None:
    for p in (
        voice_repo / "gguf",
        voice_repo / "hf",
        voice_repo,
        llama_cpp,
        llama_cpp / "gguf-py",
    ):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


def fetch_bnk_models(bnk_url: str, api_key: str = "", timeout: float = 2.0) -> list[str]:
    """Query bnk's GET /v1/models and return advertised model IDs (empty if unreachable)."""
    if not bnk_url:
        return []
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        r = requests.get(f"{bnk_url.rstrip('/')}/v1/models", headers=headers, timeout=timeout)
        r.raise_for_status()
        data = r.json().get("data") or []
        return [str(item["id"]) for item in data if isinstance(item, dict) and item.get("id")]
    except Exception:
        return []


def run_bnk_delegation(
    bnk_url: str,
    model: str,
    goal: str,
    *,
    api_key: str = "",
    effort: str = "",
    max_tokens: int = 1024,
    timeout: float = 180.0,
) -> tuple[str, str]:
    """Execute a delegated task against bnk's OpenAI chat completions endpoint.

    Returns (spoken_summary, full_text).
    """
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    system_msg = (
        "You are the background reasoning assistant for a live full-duplex voice assistant (LLaDA-Live). "
        "Answer the delegated user request accurately and concisely in plain spoken language without "
        "markdown tables, code fences, or bullet symbols unless the user explicitly asked for code. "
        "Reply in the same language as the request."
    )
    payload: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": goal},
        ],
        "max_tokens": max_tokens,
        "stream": False,
    }
    if effort:
        payload["reasoning_effort"] = effort
    r = requests.post(
        f"{bnk_url.rstrip('/')}/v1/chat/completions",
        headers=headers,
        json=payload,
        timeout=timeout,
    )
    r.raise_for_status()
    body = r.json()
    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError(f"bnk returned no choices: {str(body)[:240]}")
    msg = choices[0].get("message") or {}
    content = (msg.get("content") or "").strip()
    if not content:
        content = "(no response text returned)"
    # Keep injected voice summary compact so the Thinker speaks promptly without filling its 8K context.
    summary = re.sub(r"\s+", " ", content).strip()
    if len(summary) > 1200:
        summary = summary[:1197].rstrip() + "..."
    return summary, content


def format_delegation_injection(task_id: str, goal: str, result: str, *, status: str = "completed") -> str:
    """Format a completed/failed task event for LLaDA3.0-Live's Call.step(..., prefix=...)."""
    # Strip any ChatML / audio boundary tokens so DuplexProtocol._content() never rejects the injection.
    safe_result = re.sub(r"<\|(?:im_start|im_end|audio_start|audio_pad|audio_end)\|>", "", result)
    safe_goal = re.sub(r"<\|(?:im_start|im_end|audio_start|audio_pad|audio_end)\|>", "", goal)
    payload = {
        "task_id": task_id,
        "status": status,
        "goal": safe_goal,
        "result": safe_result,
        "message": (
            "Please briefly speak the result to the user."
            if status == "completed"
            else "The background task failed; briefly tell the user."
        ),
    }
    return json.dumps(payload, ensure_ascii=False) + "\n"


def is_allowed_host(host: str | None, port: int, bind_host: str, public_origins: set[str]) -> bool:
    """Allow loopback, configured public origins, or direct LAN/private IPs when bound to 0.0.0.0."""
    if not host:
        return False
    if host in {f"localhost:{port}", f"127.0.0.1:{port}", f"[::1]:{port}", "localhost", "127.0.0.1", "[::1]"}:
        return True
    if host in public_origins:
        return True
    if bind_host in ("0.0.0.0", "::"):
        hostname = host.rsplit(":", 1)[0].strip("[]") if ":" in host and not host.endswith("]") else host.strip("[]")
        try:
            ip = ipaddress.ip_address(hostname)
            return not ip.is_global   # allows RFC1918 LAN, loopback, link-local, and 100.64.0.0/10 Tailscale CGNAT
        except ValueError:
            return hostname.endswith(".local") or hostname.endswith(".ts.net")
    return False


def is_allowed_origin(origin: str | None, host: str | None, public_origins: set[str]) -> bool:
    if not origin:
        return True
    parsed = urlsplit(origin)
    if parsed.scheme not in ("http", "https"):
        return False
    return parsed.netloc == host or parsed.netloc in public_origins


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--voice-repo", type=Path, required=True, help="Path to inclusionAI/LLaDA3.0-Live checkout")
    ap.add_argument("--llama-cpp", type=Path, required=True, help="Path to pinned llama.cpp-live checkout")
    ap.add_argument("--model-root", type=Path, help="Path to LLaDA3.0-Live-GGUF weights directory")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--self-check", action="store_true", help="Run LLaDA duplex timing probe and exit")
    ap.add_argument("--no-self-check", action="store_true", help="Skip Web startup timing probe")
    ap.add_argument("--audio", type=Path, help="Offline WAV replay instead of Web server")
    ap.add_argument("--output", type=Path, help="Output WAV path when using --audio")
    ap.add_argument("--tail", type=int, default=40)
    ap.add_argument("--sample", type=Path, help="Optional sample WAV for the Web UI")

    ap.add_argument("--device", default="auto", help="GGML device: auto, cpu, cuda, or listed device name")
    ap.add_argument("--audio-device", default=None, help="Override placement for audio encoder & Talker")
    ap.add_argument("--profile", default="Q8_0", help="Thinker GGUF profile (default: Q8_0)")
    ap.add_argument(
        "--talker-profile",
        choices=["original", "Q4_0", "Q4_0_MTP", "Q5_0", "Q8_0"],
        default="original",
        help="Talker GGUF profile (default: original)",
    )
    ap.add_argument("--audio-profile", choices=["original", "Q8_0"], default="original")
    ap.add_argument("--gpu-layers", type=int, default=None, help="Override automatic GPU layer placement")
    ap.add_argument("--vram-mib", type=int, default=None, help="Cap VRAM planner budget in MiB")
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--voice-context", type=int, default=256)
    ap.add_argument("--threads", type=int, default=6)

    ap.add_argument("--host", default="0.0.0.0", help="Web server bind address (default: 0.0.0.0)")
    ap.add_argument("--port", type=int, default=18884, help="Web server port (default: 18884)")
    ap.add_argument(
        "--public-origin",
        action="append",
        default=[],
        help="Extra allowed Host / Origin netloc (e.g. voice.example.com or 192.168.1.20:18884)",
    )
    ap.add_argument("--bnk-url", default=os.environ.get("BNK_URL", "http://127.0.0.1:8080"),
                    help="bnk server URL for background task delegation (empty disables delegation)")
    ap.add_argument("--bnk-api-key", default=os.environ.get("BNK_API_KEY", ""),
                    help="Optional Bearer API key for bnk delegation calls")
    ap.add_argument("--delegation-effort", default=os.environ.get("BNK_VOICE_DELEGATION_EFFORT", "low"),
                    help="reasoning_effort sent to bnk for delegated voice tasks (default: low)")
    ap.add_argument("--delegation-max-tokens", type=int, default=1024)
    ap.add_argument("--no-delegation", action="store_true", help="Keep delegation in preview-only mode")
    return ap


async def serve_voice_web(args, tokenizer, model, talker, backend_label: str) -> None:
    from websockets.asyncio.server import serve
    from websockets.datastructures import Headers
    from websockets.exceptions import ConnectionClosed
    from websockets.http11 import Response

    from hf_duplex import SAMPLES, timed_step
    from llada_live_tts.instruct import select_instruct
    from web import WEB, call_error
    from web.audio_input import AdaptiveSilenceGate, SILENCE_DB_RANGE, silence_settings
    from web.playback import PlaybackWindow

    def _silence_cfg(msg):
        return silence_settings(
            msg.get("silence_gate", True),
            msg.get("silence_threshold_db", -60),
            msg.get("silence_auto", True),
            msg.get("silence_auto_min_db", -30),
        )

    talker.prewarm()
    cfg = json.loads((args.model_root / "thinker" / "config.json").read_text())["duplex"]
    default_prompt = cfg["system_prompt"]
    bnk_url = "" if args.no_delegation else (args.bnk_url or "").strip()

    def current_status(busy: bool) -> dict:
        models = fetch_bnk_models(bnk_url, args.bnk_api_key) if bnk_url else []
        delegation_ready = bool(models)
        return dict(
            frontend=f"LLaDA3 Live · {backend_label}",
            tts=f"LLaDA-Live Talker (MTP) · {getattr(talker, 'backend', 'GGML')}",
            chunk_ms=[400],
            playback_lead_ms=400,
            worker_ready=delegation_ready,
            automatic_delegation=delegation_ready,
            backend_models=models,
            default_model=models[0] if models else None,
            bnk_url=bnk_url or None,
            silence_gate_default=True,
            silence_threshold_range_db=SILENCE_DB_RANGE,
            input_settings_default=AdaptiveSilenceGate(_silence_cfg({})).snapshot(),
            recording_mode="local",
            sample_available=args.sample is not None,
            supports_custom_system_prompt=True,
            default_system_prompt=dict(text=default_prompt),
            system_prompt_presets={
                "delegate": default_prompt,
                **cfg.get("additional_system_prompts", {}),
            },
            ready=not busy,
        )

    assets = {"/": ("text/html", (WEB / "index.html").read_bytes())}
    for name in ("call.css", "call.js", "audio-worklet.js", "i18n.js"):
        mime = "text/css" if name.endswith(".css") else "text/javascript"
        assets["/static/" + name] = (mime, (WEB / "static" / name).read_bytes())
    if args.sample:
        assets["/api/sample"] = ("audio/wav", args.sample.read_bytes())

    public_origins = {urlsplit(o).netloc or o for o in args.public_origin if o}
    busy = False

    class BridgeConversation:
        def __init__(self, ws):
            self.ws = ws
            self.playback = PlaybackWindow()
            self.audio: asyncio.Queue = asyncio.Queue(maxsize=8)
            self.turns: asyncio.Queue = asyncio.Queue(maxsize=8)
            self.injections: list[str] = []
            self.bg_tasks: set[asyncio.Task] = set()
            self.fragments = None
            self.pending: list[int] = []
            self.attributes: list[str] = []
            self.muted_turn = False
            self.listening = False
            self.delegation = "preview"
            self.backend_model = ""

        async def send(self, kind: str, **fields):
            await self.ws.send(json.dumps(dict(type=kind, **fields), ensure_ascii=False))

        def finish(self):
            if self.fragments is not None:
                self.fragments.put_nowait(None)
                self.fragments = None
            self.pending.clear()
            self.attributes.clear()

        async def interrupt(self, reason: str):
            self.finish()
            self.muted_turn = reason == "manual"
            await self.playback.cancel(self.playback.epoch + 1)
            await self.send("cancel_audio", epoch=self.playback.epoch, reason=reason)

        async def _execute_delegation(self, task_id: str, goal: str, backend_model: str):
            await self.send(
                "task",
                task=dict(
                    task_id=task_id,
                    revision=1,
                    status="running",
                    goal=goal,
                    backend_model=backend_model,
                    message=f"Delegating to {backend_model}...",
                ),
            )
            try:
                summary, full_text = await asyncio.to_thread(
                    run_bnk_delegation,
                    bnk_url,
                    backend_model,
                    goal,
                    api_key=args.bnk_api_key,
                    effort=args.delegation_effort,
                    max_tokens=args.delegation_max_tokens,
                )
                self.injections.append(format_delegation_injection(task_id, goal, summary, status="completed"))
                await self.send(
                    "task",
                    task=dict(
                        task_id=task_id,
                        revision=1,
                        status="completed",
                        goal=goal,
                        backend_model=backend_model,
                        backend_model_used=backend_model,
                        foreground_summary=summary,
                        result=full_text,
                        message="Completed",
                    ),
                )
            except Exception as exc:
                err = str(exc)
                logging.warning("bnk delegation failed (%s): %s", backend_model, err)
                self.injections.append(format_delegation_injection(task_id, goal, err, status="failed"))
                await self.send(
                    "task",
                    task=dict(
                        task_id=task_id,
                        revision=1,
                        status="failed",
                        goal=goal,
                        backend_model=backend_model,
                        message=f"Backend error: {err[:180]}",
                    ),
                )

        async def receive(self, gate):
            seq = 0
            async for data in self.ws:
                if isinstance(data, bytes):
                    if data == b"\0":
                        data = bytes(4 * SAMPLES)
                    if len(data) != 4 * SAMPLES:
                        raise ValueError("Expected one 400 ms PCM frame")
                    samples = np.frombuffer(data, dtype="<f4")
                    if not np.isfinite(samples).all():
                        raise ValueError("Invalid samples")
                    wave, stats = gate.process(samples)
                    self.audio.put_nowait((seq, time.monotonic(), wave))
                    await self.send("accepted", seq=seq, **stats)
                    seq += 1
                    continue
                msg = json.loads(data)
                kind = msg["type"]
                if kind == "stop":
                    return
                if kind == "interrupt":
                    await self.interrupt("manual")
                elif kind == "playback":
                    await self.playback.acknowledge(
                        msg["speech_id"], msg["epoch"], msg["played_samples"]
                    )
                elif kind == "input_settings":
                    gate.configure(_silence_cfg(msg))
                    await self.send("input_settings", settings=gate.snapshot())
                elif kind == "inject_task_result":
                    tid = str(msg.get("task_id") or uuid.uuid4().hex)
                    goal = str(msg.get("goal") or "")
                    result = str(msg.get("result") or "")
                    status = "failed" if msg.get("status") == "failed" else "completed"
                    self.injections.append(format_delegation_injection(tid, goal, result, status=status))
                    await self.send(
                        "task",
                        task=dict(
                            task_id=tid,
                            revision=int(msg.get("revision") or 1),
                            status=status,
                            goal=goal,
                            backend_model=str(msg.get("backend_model") or "app"),
                            foreground_summary=result[:1200],
                            result=result,
                            message="Completed" if status == "completed" else "Failed",
                        ),
                    )
                elif kind != "ping":
                    raise ValueError("Unsupported control")

        async def think(self, call, executor):
            loop = asyncio.get_running_loop()
            while True:
                seq, arrival, wave = await self.audio.get()
                queued = (time.monotonic() - arrival) * 1000
                prefix = ""
                if self.injections:
                    prefix = "".join(self.injections)
                    self.injections.clear()
                event = await loop.run_in_executor(executor, timed_step, call, wave, prefix)
                state, end = event["state"], event["turn_eos"]
                goals = [task["content"] for task in event["delegations"]]
                await self.send(
                    "chunk",
                    seq=seq,
                    state=state,
                    raw=event["raw"],
                    attributes=event["attributes"],
                    delegations=goals,
                    turn_eos=end,
                    latency_ms=queued + event["step_ms"],
                    queue_ms=queued,
                )
                for goal in goals:
                    tid = uuid.uuid4().hex
                    if self.delegation == "execute" and bnk_url and self.backend_model:
                        t = asyncio.create_task(self._execute_delegation(tid, goal, self.backend_model))
                        self.bg_tasks.add(t)
                        t.add_done_callback(self.bg_tasks.discard)
                    elif self.delegation == "preview":
                        await self.send(
                            "task",
                            task=dict(task_id=tid, revision=1, status="preview", goal=goal),
                        )
                if state == "listen" and not self.listening:
                    await self.interrupt("model_listen")
                self.listening = state == "listen"
                if state in ("response", "backchannel") and not self.muted_turn:
                    self.attributes.extend(event["attributes"])
                    self.pending.extend(event["text_token_ids"])
                    text = tokenizer.decode(self.pending, skip_special_tokens=False)
                    if text and not text.endswith("\ufffd"):
                        self.pending.clear()
                        if self.fragments is None and text.strip():
                            lang = "chinese" if re.search(r"[\u3400-\u9fff]", text) else "english"
                            self.fragments = queue.SimpleQueue()
                            self.turns.put_nowait(
                                (
                                    self.playback.epoch,
                                    seq,
                                    self.fragments,
                                    lang,
                                    select_instruct(self.attributes),
                                )
                            )
                        if self.fragments is not None:
                            self.fragments.put_nowait(text)
                            await self.send(
                                "text", text=text, audio_seq=seq, state=state, turn_eos=end
                            )
                if end or event["delegation_started"] or state in ("listen", "silence"):
                    self.finish()
                    self.muted_turn = False

        async def speak(self, executor):
            loop = asyncio.get_running_loop()
            while True:
                epoch, seq, fragments, lang, instruct = await self.turns.get()
                if epoch != self.playback.epoch:
                    continue
                sid = uuid.uuid4().hex
                await self.send("speech_started", speech_id=sid, epoch=epoch)
                stream = talker.synthesize_stream(
                    iter(fragments.get, None), language=lang, instruct=instruct
                )
                total = 0
                try:
                    while epoch == self.playback.epoch:
                        pcm = await loop.run_in_executor(executor, next, stream, None)
                        if pcm is None:
                            break
                        total += pcm.size
                        packet = dict(
                            type="audio",
                            speech_id=sid,
                            epoch=epoch,
                            sample_rate=24000,
                            samples=pcm.size,
                            audio_samples_end=total,
                            source_audio_seq=seq,
                        )
                        if not await self.playback.admit(packet):
                            break
                        packet["pcm_f32_base64"] = base64.b64encode(
                            pcm.astype("<f4", copy=False)
                        ).decode()
                        await self.send("audio_packet", packet=packet)
                finally:
                    await loop.run_in_executor(executor, stream.close)
                if epoch == self.playback.epoch:
                    await self.send(
                        "audio_packet", packet=dict(type="done", epoch=epoch, speech_id=sid)
                    )
                    await self.send("speech_finished", speech_id=sid, epoch=epoch)

        async def run(self):
            start = json.loads(await asyncio.wait_for(self.ws.recv(), 10))
            requested_mode = start.get("delegation_mode", "execute" if bnk_url else "preview")
            if start.get("type") != "start" or start.get("chunk_ms") != 400:
                raise ValueError("Expected a 400 ms start message")
            models = fetch_bnk_models(bnk_url, args.bnk_api_key) if bnk_url else []
            if requested_mode == "execute" and models:
                self.delegation = "execute"
                req_model = start.get("backend_model")
                self.backend_model = req_model if req_model in models else models[0]
            elif requested_mode == "disabled":
                self.delegation = "disabled"
            else:
                self.delegation = "preview"

            gate = AdaptiveSilenceGate(_silence_cfg(start))
            prompt = start.get("system_prompt") or None

            def open_call():
                return model.new_duplex_session(
                    tokenizer, system_prompt=prompt, mode="ar", sampling="greedy"
                )

            loop = asyncio.get_running_loop()
            with ThreadPoolExecutor(1) as thinker_pool, ThreadPoolExecutor(1) as speaker_pool:
                before = time.monotonic()
                with await loop.run_in_executor(thinker_pool, open_call) as call:
                    await self.send(
                        "ready",
                        session_id=uuid.uuid4().hex,
                        chunk_ms=400,
                        sample_rate=16000,
                        recording_mode="local",
                        delegation_mode=self.delegation,
                        backend_model=self.backend_model or None,
                        preview_only=self.delegation == "preview",
                        playback_lead_ms=400,
                        input_settings=gate.snapshot(),
                        system_prefill_ms=(time.monotonic() - before) * 1000,
                        system_prompt=dict(
                            call.prompt, source="custom" if prompt else "default"
                        ),
                    )
                    tasks = [
                        asyncio.create_task(c)
                        for c in (
                            self.receive(gate),
                            self.think(call, thinker_pool),
                            self.speak(speaker_pool),
                        )
                    ]
                    try:
                        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                        for task in done:
                            task.result()
                    finally:
                        self.finish()
                        for task in (*tasks, *self.bg_tasks):
                            task.cancel()
                        await asyncio.gather(*tasks, *self.bg_tasks, return_exceptions=True)
                        await loop.run_in_executor(thinker_pool, lambda: None)

    def process_request(ws, req):
        route = urlsplit(req.path).path
        host = req.headers.get("Host")
        if not is_allowed_host(host, args.port, args.host, public_origins):
            return ws.respond(403, "Unknown host")
        if route == "/api/conversation":
            if not is_allowed_origin(req.headers.get("Origin"), host, public_origins):
                return ws.respond(403, "Unknown origin")
            return None
        if route == "/api/status":
            mime, data = "application/json", json.dumps(current_status(busy)).encode()
        elif route == "/health":
            mime, data = "application/json", json.dumps({"ok": True, "busy": busy}).encode()
        elif route in assets:
            mime, data = assets[route]
        else:
            return ws.respond(404, "Not found")
        headers = Headers(
            {
                "Content-Type": mime,
                "Content-Length": str(len(data)),
                "Connection": "close",
                "Cache-Control": "no-store",
            }
        )
        return Response(200, "OK", headers, data)

    async def handler(ws):
        nonlocal busy
        if busy:
            await ws.send(json.dumps(dict(type="error", message="Another call is already active")))
            return
        busy = True
        session = BridgeConversation(ws)
        try:
            await session.run()
        except ConnectionClosed:
            pass
        except Exception as error:
            logging.exception("Voice call failed")
            if ws.close_code is None:
                await session.send("error", message=call_error(error, "Voice call failed; check server log."))
        finally:
            busy = False

    async with serve(handler, args.host, args.port, process_request=process_request, max_size=131072):
        models = fetch_bnk_models(bnk_url, args.bnk_api_key) if bnk_url else []
        deleg_desc = f"delegation -> {bnk_url} ({', '.join(models)})" if models else (
            f"delegation -> {bnk_url} (waiting for bnk /v1/models)" if bnk_url else "delegation: preview-only"
        )
        print(
            f"bnk-voice: listening on http://{args.host}:{args.port}/ ({backend_label}; {deleg_desc})",
            flush=True,
        )
        await asyncio.Future()


def main() -> None:
    args = build_parser().parse_args()
    _add_runtime_paths(args.voice_repo.resolve(), args.llama_cpp.resolve())

    from native import devices

    if args.list_devices:
        print(json.dumps(devices(), ensure_ascii=False))
        return
    if not args.model_root:
        raise SystemExit("--model-root is required")

    from placement import placement
    from session import Thinker
    from speech import Talker

    plan = placement(args, bool(args.output or args.self_check or not args.audio))
    print(json.dumps({"placement": vars(plan)}), file=sys.stderr, flush=True)
    model = Thinker(
        args.model_root,
        args.profile,
        plan.encoder,
        plan.gpu_layers,
        args.threads,
        context=args.context,
        audio_profile=args.audio_profile,
        thinker_device=plan.thinker,
    )

    if args.audio:
        from hf_duplex import audio_chunks, selected_prompt, timed_step

        args.system_prompt = None
        args.prompt_preset = None
        prompt = selected_prompt(args, args.model_root / "thinker")
        with model.new_duplex_session(system_prompt=prompt) as call:
            frames = audio_chunks(args.audio, args.tail)
            if not args.output:
                for pcm in frames:
                    print(json.dumps(timed_step(call, pcm), ensure_ascii=False))
                return
            import soundfile as sf
            from run_duplex import speech_fragments

            voice = Talker(args.model_root, plan.talker, args.threads, args.talker_profile, args.voice_context)
            text = speech_fragments(call, frames, model.tokenizer)
            stats: dict = {}
            with sf.SoundFile(args.output, "x", 24000, 1, format="WAV", subtype="PCM_16") as f:
                for packet in voice.synthesize_stream(text, language="english", seed=43, stats_out=stats):
                    f.write(packet.reshape(-1))
            print(json.dumps(stats))
        return

    voice = Talker(args.model_root, plan.talker, args.threads, args.talker_profile, args.voice_context)
    if not args.no_self_check:
        from preflight import self_check

        result = self_check(model, voice)
        result.update(encoder=model.audio.engine.device, talker=voice.engine.device)
        print(
            json.dumps({"self_check": result}),
            file=sys.stdout if args.self_check else sys.stderr,
            flush=True,
        )
        if args.self_check:
            raise SystemExit(2 if result["cycles_over_budget"] else 0)
        if result["cycles_over_budget"]:
            print("Warning: duplex work exceeded 400 ms. Playback may lag.", file=sys.stderr)

    label = f"GGUF · {args.profile} / {args.audio_profile} / {args.talker_profile}"
    asyncio.run(serve_voice_web(args, model.tokenizer, model, voice, label))


if __name__ == "__main__":
    main()
