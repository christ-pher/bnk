"""The bnk engine as a child process speaking the line protocol (src/server/serve.cpp)."""
from __future__ import annotations

import collections
import json
import os
import queue
import subprocess
import threading
import time
import uuid

from .telemetry import merge_snapshots


class EngineError(RuntimeError):
    pass


class Engine:
    def __init__(self, exe: str, args: list[str], log_path: str | None = None, env: dict | None = None,
                 on_telemetry=None, on_log=None):
        self.exe, self.args, self.log_path = exe, args, log_path
        self.proc = None
        self.ready = threading.Event()
        self.info = {}
        self.queues: dict[str, queue.Queue] = {}
        # up to slots() generations at once (the engine batches them), first come first served (a request that
        # yields its turn queues behind the ones already waiting)
        self._turn = threading.Condition()
        self._line: collections.deque = collections.deque()
        self._running = 0     # requests the engine is serving now (up to its conversation slots, batched)
        self.qlock = threading.Lock()
        self.wlock = threading.Lock()   # stdin is unbuffered: two huge prompt lines written at once interleave in
                                        # the pipe, the engine parses neither, and the requests wait forever
        self.started_at = None
        self.log_tail = collections.deque(maxlen=400)
        self.env = env
        self.on_telemetry = on_telemetry   # called with every telemetry snapshot
        self.on_log = on_log               # called with every engine log line
        self.on_restart = None             # called with the exit code when the engine died and is restarted
        self.last_telemetry: dict = {}
        self.stopping = False
        self.restarts = 0
        self._ablit_path: str | None = None

    def start(self, timeout: float = 900):
        log = open(self.log_path, "ab") if self.log_path else subprocess.DEVNULL
        env = dict(os.environ)
        if self.env:
            env.update(self.env)
        # each process has its own readiness: the readers of one that died cannot mark a new one ready
        ready = self.ready = threading.Event()
        served = threading.Event()   # its ready message came (`ready` is also set when its output ends)
        proc = self.proc = subprocess.Popen([self.exe, "serve", *self.args], stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0, env=env)
        self.started_at = time.time()
        threading.Thread(target=self._read_out, args=(proc, ready, served), daemon=True).start()
        err = threading.Thread(target=self._read_err, args=(proc, ready, log, served), daemon=True)
        err.start()
        if not ready.wait(timeout):
            proc.kill()   # else it outlives the server holding both GPUs and the next start fails in cudaMalloc
            raise EngineError("the engine did not become ready:\n" + "\n".join(list(self.log_tail)[-20:]))
        if not served.is_set():
            # its output ended without a ready message: it died during startup (e.g. cudaMalloc failed while the
            # previous engine's VRAM was still being freed). Its pipes close before it is reaped, so poll() can
            # still say running here: wait for the exit and the last log lines instead of reporting it ready
            try:
                code = proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                code = proc.wait()
            err.join(timeout=5)
            raise EngineError(f"the engine exited during startup (code {code}):\n" + "\n".join(list(self.log_tail)[-20:]))
        msg = f"bnk: ready after {time.time() - self.started_at:.1f} s"
        self.log_tail.append(msg)
        if log is not subprocess.DEVNULL:
            log.write((msg + "\n").encode())
            log.flush()

    def _restart(self, proc):
        """The engine died while serving (e.g. it exits when the GPU context is lost): start a new one. Parked
        conversations are gone, so their next turns read their prompts again."""
        code = proc.wait()
        while not self.stopping:
            self.restarts += 1
            if self.on_restart:
                self.on_restart(code)
            try:
                self.start()
                if self._ablit_path:
                    self.load_ablit(self._ablit_path)
                return
            except Exception as e:   # e.g. the GPU is not usable yet: try again shortly
                self.log_tail.append(f"bnk: engine restart failed: {e}")
                time.sleep(10)

    def _read_err(self, proc, ready, log, served=None):
        t0 = self.started_at
        for line in iter(proc.stderr.readline, b""):
            s = line.decode("utf-8", errors="replace").rstrip()
            if served is not None and not served.is_set() and log is not subprocess.DEVNULL:
                # the load's timeline in the engine log: seconds since the engine started, until it is ready
                line = f"[{time.time() - t0:6.1f} s] ".encode() + line
            self.log_tail.append(s)
            if "the GPU context is lost" in s:   # exiting: no new requests to it
                ready.clear()
            if self.on_log:
                self.on_log(s)
            if log is not subprocess.DEVNULL:
                log.write(line)
                log.flush()
        ready.set()

    def _read_out(self, proc, ready, became_ready):
        served = False   # this process became ready
        for line in iter(proc.stdout.readline, b""):
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = msg.get("type")
            if t == "ready":
                self.info = msg
                served = True
                became_ready.set()
                ready.set()
                continue
            if t == "telemetry":
                self.last_telemetry = msg
                if self.on_telemetry:
                    self.on_telemetry(msg)
                continue
            if not msg.get("id") and t == "error":   # (a request line it could not parse: shown in the log panel,
                self.log_tail.append(f"bnk: engine error: {msg.get('message', '')}")   # not dropped unseen)
            key = msg.get("id") or "_misc"
            with self.qlock:
                q = self.queues.get(key)
            if q is not None:
                q.put(msg)
        ready.set()
        with self.qlock:
            for q in self.queues.values():
                q.put({"type": "error", "message": "the engine process exited (restarting it)", "exited": True})
        if served and not self.stopping:   # died after startup: bring up a new one
            threading.Thread(target=self._restart, args=(proc,), daemon=True).start()

    def _send(self, obj):
        if self.proc is None or self.proc.poll() is not None:
            raise EngineError("the engine is not running")
        try:
            with self.wlock:   # one complete line at a time, whatever else thread is sending
                self.proc.stdin.write((json.dumps(obj) + "\n").encode())
                self.proc.stdin.flush()
        except OSError as e:   # it is exiting (a broken pipe would read as a dropped client upstream)
            raise EngineError(f"the engine is not running ({e})") from None

    def _wait_engine(self, dead=None, timeout: float = 900) -> bool:
        """Waits for a running, ready engine (not `dead`, a process that failed): while one is restarted."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc is not dead and self.alive() and self.ready.is_set():
                return True
            time.sleep(0.5)
        return False

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stats(self) -> dict:
        """The engine's last telemetry snapshot (it pushes one every 250 ms while working, 1 s while idle)."""
        return self.last_telemetry

    def slots(self) -> int:
        """Requests the engine serves at once (its conversation slots; decoded together in batched rounds)."""
        return max(1, int(self.info.get("slots", 1) or 1))

    def _acquire(self):
        me = object()
        with self._turn:
            self._line.append(me)
            while self._running >= self.slots() or self._line[0] is not me:
                self._turn.wait()
            self._line.popleft()
            self._running += 1

    def _release(self):
        with self._turn:
            self._running -= 1
            self._turn.notify_all()

    def waiters(self) -> int:
        """Requests waiting for the engine."""
        return len(self._line)

    def generate(self, prompt: list[int], params: dict, on_start=None):
        """Yields engine events for one request: prefill, tokens..., done (or error). `on_start(rid)` is called
        when the request gets the engine (after waiting its turn). A request the engine took but had not started
        when it died (it was exiting) goes to the engine that replaces it."""
        self._acquire()
        rid, used = None, None   # used: the process the first attempt went to
        try:
            for attempt in range(2):
                rid = uuid.uuid4().hex[:12]   # a new id per attempt: a dead process's reader posts to the ids it knew
                q = queue.Queue()
                with self.qlock:
                    self.queues[rid] = q
                if not self._wait_engine(dead=used):   # while one is restarted
                    raise EngineError("the engine is not running")
                used = self.proc
                if on_start:
                    on_start(rid)
                try:
                    self._send({"op": "generate", "id": rid, "prompt": prompt, **params})
                except EngineError:
                    if attempt:
                        raise
                    continue
                started = False
                idle_since = None
                while True:
                    try:
                        msg = q.get(timeout=5)
                    except queue.Empty:
                        # an answer that never comes (a line the engine could not parse): give up once the engine
                        # has reported serving nothing for a minute while this request still waits, rather than
                        # hold a turn slot forever. Not a plain timeout: a long prompt's read (a 1M-token prompt
                        # takes tens of minutes) sends this request nothing until it ends, but keeps active >= 1
                        if (self.last_telemetry or {}).get("active", 1) == 0:
                            idle_since = idle_since or time.monotonic()
                            if time.monotonic() - idle_since > 60:
                                self.cancel(rid)
                                raise EngineError("the engine is idle but never answered this request (it was lost)") from None
                        else:
                            idle_since = None
                        continue
                    if msg.get("exited") and not started and not attempt:
                        break   # retry
                    started = True
                    msg["_rid"] = rid
                    yield msg
                    if msg.get("type") in ("done", "error"):
                        return
                with self.qlock:
                    self.queues.pop(rid, None)
        finally:
            self._release()
            with self.qlock:
                self.queues.pop(rid, None)

    def cancel(self, rid: str):
        try:
            self._send({"op": "cancel", "id": rid})
        except EngineError:
            pass

    def _control(self, op: str, extra: dict | None = None, timeout: float = 60.0) -> dict:
        """Sends a synchronous control op (load_ablit, unload_ablit, reset) and waits for its reply."""
        if not self._wait_engine(timeout=timeout):
            raise EngineError("the engine is not running")
        rid = uuid.uuid4().hex[:12]
        q: queue.Queue = queue.Queue()
        with self.qlock:
            self.queues[rid] = q
        try:
            self._send({"op": op, "id": rid, **(extra or {})})
            try:
                msg = q.get(timeout=timeout)
            except queue.Empty:
                raise EngineError(f"{op}: timed out waiting for the engine") from None
            if msg.get("type") == "error":
                raise EngineError(msg.get("message", f"{op} failed"))
            return msg
        finally:
            with self.qlock:
                self.queues.pop(rid, None)

    def load_ablit(self, path: str, timeout: float = 60.0) -> dict:
        msg = self._control("load_ablit", {"path": path}, timeout=timeout)
        self._ablit_path = msg.get("path") or path
        self.info["ablit_loaded"] = True
        self.info["ablit_alpha"] = msg.get("default_alpha")
        self.info["ablit_layer_lo"] = msg.get("layer_lo")
        self.info["ablit_layer_hi"] = msg.get("layer_hi")
        self.info["ablit_path"] = self._ablit_path
        return msg

    def unload_ablit(self, timeout: float = 60.0) -> dict:
        msg = self._control("unload_ablit", timeout=timeout)
        self._ablit_path = None
        self.info["ablit_loaded"] = False
        self.info.pop("ablit_path", None)
        return msg

    def stop(self):
        self.stopping = True
        if self.alive():
            try:
                self._send({"op": "quit"})
                self.proc.wait(timeout=60)   # the DeepSeek engine writes its conversations to disk first
            except Exception:
                self.proc.kill()


class _AllReady:
    """`ready` of an EnginePair: set when every engine is."""
    def __init__(self, engines):
        self.engines = engines

    def is_set(self) -> bool:
        return all(e.ready.is_set() for e in self.engines)

    def wait(self, timeout=None) -> bool:
        return all(e.ready.wait(timeout) for e in self.engines)


class EnginePair:
    """One engine per GPU behind the interface of a single Engine (BNK_INK_SPLIT_GPU=1 / --ink-split-gpu).

    Inkling's decode is bound by its chain of small kernels and exchanges rather than by the weights, so tensor
    parallel over two V100s gains only ~20% over one card; two engines, one per card, serve two conversations at once
    at nearly the full single-card speed each (measured: two agents 104 -> ~153 tok/s together, one agent 87 -> ~77;
    docs/CEILINGS.md). Each conversation goes to the engine that already holds the longest prefix of its prompt (its
    K/V and snapshots live there) while that engine has a free slot, else to a free engine (two benchmarks with one
    system prompt used to queue on one GPU while the other idled), so an agent's later turns reuse its context."""

    AFFINITY_MIN = 1024   # a shared prefix this long keeps a conversation on its engine while it has a free slot
    HISTORY = 8           # prompts remembered per engine
    TURN_SLACK = 32       # a later turn may differ from the earlier prompt's last tokens (template, stripped thinking)

    def __init__(self, engines: list[Engine]):
        self.engines = engines
        self.ready = _AllReady(engines)
        self.lock = threading.Lock()
        self.recent = [collections.deque(maxlen=self.HISTORY) for _ in engines]
        self.busy = [0] * len(engines)
        self.owner = {}   # request id -> engine index (for cancel)

    # -- the single-engine interface the server uses
    @property
    def info(self) -> dict:
        i = dict(self.engines[0].info)
        if i:
            i["slots"] = sum(e.slots() for e in self.engines)
            i["split_gpus"] = len(self.engines)
        return i

    @property
    def args(self):
        return [e.args for e in self.engines]

    @property
    def started_at(self):
        return self.engines[0].started_at

    @property
    def log_tail(self):
        out = []
        for k, e in enumerate(self.engines):
            out += [f"[GPU {k}] {line}" for line in e.log_tail]
        return out

    @property
    def on_log(self):
        return self.engines[0].on_log

    @on_log.setter
    def on_log(self, fn):
        for e in self.engines:
            e.on_log = fn

    @property
    def on_restart(self):
        return self.engines[0].on_restart

    @on_restart.setter
    def on_restart(self, fn):
        for e in self.engines:
            e.on_restart = fn

    def start(self, timeout: float = 900):
        errs = []

        def run(e):
            try:
                e.start(timeout)
            except Exception as x:   # noqa: BLE001 - reported below
                errs.append(x)
        ts = [threading.Thread(target=run, args=(e,), daemon=True) for e in self.engines]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        if errs:
            raise errs[0]

    def stop(self):
        for e in self.engines:
            e.stop()

    def alive(self) -> bool:
        return all(e.alive() for e in self.engines)

    def stats(self) -> dict:
        return merge_snapshots([e.stats() for e in self.engines], 0)

    def slots(self) -> int:
        return sum(e.slots() for e in self.engines)

    def waiters(self) -> int:
        return sum(e.waiters() for e in self.engines)

    @staticmethod
    def _common(a: list[int], b: list[int]) -> int:
        n = min(len(a), len(b))
        i = 0
        while i < n and a[i] == b[i]:
            i += 1
        return i

    def pick(self, prompt: list[int]) -> int:
        """The engine for a request: the one holding the longest prefix of its prompt (>= AFFINITY_MIN) if it has a
        free slot; else a free engine (the longest prefix first, then the less loaded: re-reading the prompt there
        beats waiting behind another conversation); else, all full, the affinity engine or the least loaded."""
        with self.lock:
            n = len(self.engines)
            match = [max((self._common(prompt, p) for p in rec), default=0) for rec in self.recent]
            load = [self.busy[k] + self.engines[k].waiters() for k in range(n)]
            free = [self.busy[k] < self.engines[k].slots() for k in range(n)]
            best = max(range(n), key=lambda k: (match[k], -load[k], -k))
            if match[best] >= self.AFFINITY_MIN and (free[best] or not any(free)):
                return best
            pool = [k for k in range(n) if free[k]] or list(range(n))
            return min(pool, key=lambda k: (load[k], -match[k], k))

    def generate(self, prompt: list[int], params: dict, on_start=None):
        k = self.pick(prompt)
        with self.lock:
            self.busy[k] += 1
            self.recent[k].append(list(prompt))
            for j, rec in enumerate(self.recent):   # the conversation now lives on k
                if j != k:
                    for p in list(rec):   # only this conversation's earlier turns (a prompt it extends), not
                        # other conversations sharing a system prompt / tool list with it
                        if self._common(prompt, p) >= max(self.AFFINITY_MIN, len(p) - self.TURN_SLACK):
                            rec.remove(p)

        mine = []   # this request's ids (a retry after an engine restart gets a new one)

        def started(rid):
            with self.lock:
                self.owner[rid] = k
                mine.append(rid)
            if on_start:
                on_start(rid)
        try:
            for msg in self.engines[k].generate(prompt, params, on_start=started):
                if msg.get("_rid"):
                    with self.lock:
                        self.owner[msg["_rid"]] = k
                        mine.append(msg["_rid"])
                yield msg
        finally:
            with self.lock:
                self.busy[k] -= 1
                for rid in mine:
                    self.owner.pop(rid, None)

    def cancel(self, rid: str):
        with self.lock:
            k = self.owner.get(rid)
        if k is None:
            for e in self.engines:
                e.cancel(rid)
        else:
            self.engines[k].cancel(rid)
