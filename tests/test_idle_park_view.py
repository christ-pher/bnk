#!/usr/bin/env python3
"""Where a conversation's state is (the dashboard's badge) once the engine idle-parks it. `Conversations.on_gpu` is
only ever appended to: `end` leaves the id there and the deque drops it only when another turn pushes it out by LRU,
so after an idle park the row kept claiming "GPU" - with one slot and one quiet client, forever. The engine's
cumulative `life.idle_parks` counter now clears the claim (its idle sweep runs only while nothing is in flight, so a
rise means every slot's conversation moved to host RAM). No GGUF, no GPU, no model.
    .venv/bin/python tests/test_idle_park_view.py"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import serve.server as server  # noqa: E402   (imported only: nothing is loaded, no engine process, no GPU)
from serve.conversations import Conversations  # noqa: E402

IM = 1         # <|im_start|>: what marks the start of a turn (begin uses it for the last turn, _label for the label)
PARK_MIN = 8   # park_min: A is over it, B under it
fails = 0
published: list[tuple[str, list[dict]]] = []


class Tok:
    """Conversations only uses the tokenizer to decode a new conversation's first user message for its label."""

    def decode(self, ids):
        return "user\n" + " ".join(f"t{i}" for i in ids)


def line(idle_parks: int) -> dict:
    """An engine telemetry line, as serve.cpp's telemetry_json writes it (only the life counters here)."""
    return {"type": "telemetry", "phase": "idle", "life": {"parks": idle_parks, "idle_parks": idle_parks}}


def where_of(convs: Conversations, cid: int) -> tuple[str, int, int]:
    row = {c["id"]: c for c in convs.snapshot()}[cid]
    return row["where"], row["context"], row["n_turns"]


def check(name: str, want, got, note: str = ""):
    global fails
    ok = want == got
    fails += not ok
    print(f"{name:24s} {'OK' if ok else 'FAIL'}: {got}, wanted {want}"
          + (f" ({note})" if note else ""))


def park_event(convs: Conversations, idle_parks: int):
    """One engine telemetry line through the hook that keeps the rows honest. Without such a hook the rows never
    hear about the park - which is the bug - so report that and carry on to show the stale badges."""
    hook = getattr(convs, "on_engine", None)
    if hook is None:
        check("telemetry hook", "convs.on_engine", "missing")
        return
    hook(line(idle_parks))


convs = Conversations(Tok(), IM, lambda ev, rows: published.append((ev, rows)), park_min=PARK_MIN)
convs.slots = 2   # two conversations share the engine's slots, so both sit in on_gpu at once

# 1. A's first turn ends: the engine's slot still holds it, so "gpu" is the truth (and stays so over a flat counter)
a = convs.begin([IM] + list(range(10, 30)))
convs.status(a, "reading", "r1")
convs.status(a, "generating", "r1")
convs.end(a, list(range(30, 45)), {"id": "r1", "prompt_tokens": 21, "reused": 0, "gen_tokens": 15})
park_event(convs, 0)          # its first line: the baseline, nothing to compare against
park_event(convs, 0)          # flat: the engine parked nothing, so it must change nothing
w, n, t = where_of(convs, a)
check("slot holds it", "gpu", w, f"{n} tokens, {t} turn")
check("idle_parks flat", "gpu", where_of(convs, a)[0])

# 2. the sweep parks a slot: A's VRAM is gone and it reads as parked in host RAM, and the rows go out again
park_event(convs, 1)
w, n, t = where_of(convs, a)
check("idle_parks +1", "ram", w, f"{n} tokens, {t} turns")
check("rows republished", "conversations", published[-1][0])

# 3. its next turn puts it back on the GPU (same conversation: the prompt continues its tokens), and a flat
#    counter leaves it there
a2 = convs.begin([IM] + list(range(10, 30)) + [IM] + list(range(45, 60)))
convs.status(a, "reading", "r2")
convs.end(a, list(range(60, 70)), {"id": "r2", "prompt_tokens": 37, "reused": 21, "gen_tokens": 10})
park_event(convs, 1)
w = where_of(convs, a)[0]
check("same conversation", True, a2 == a, f"turn 2 -> #{a2}")
check("back on the GPU", "gpu", w)

# 4. B is shorter than park_min, so it was never parkable: after a park its row says "none", not "ram"
b = convs.begin([IM, 100, 101, 102])
convs.status(b, "generating", "r3")
convs.end(b, [103], {"id": "r3", "prompt_tokens": 4, "reused": 0, "gen_tokens": 1})
park_event(convs, 2)
wa, na, ta = where_of(convs, a)
wb, nb, tb = where_of(convs, b)
check("idle_parks +1 again", "ram", wa, f"{na} tokens, {ta} turns")
check("under park_min", "none", wb, f"{nb} tokens < {PARK_MIN}, {tb} turn")

# 5. a new engine process starts its counters over: the drop re-baselines (no spurious clear), the next rise parks
convs.status(b, "generating", "r4")   # its next turn: on the GPU by status first...
convs.end(b, [104], {"id": "r4", "prompt_tokens": 6, "reused": 4, "gen_tokens": 1})   # ...then idle: only on_gpu claims it
park_event(convs, 0)
check("engine restarted", "gpu", where_of(convs, b)[0])
park_event(convs, 1)
check("new engine parks", "none", where_of(convs, b)[0], f"{where_of(convs, b)[1]} tokens, still under park_min")

# 6. the server's own wiring: every engine line reaches the stats store and the rows (State.__new__: no model loaded)
seen = []
st = server.State.__new__(server.State)
st.telemetry = SimpleNamespace(on_engine=lambda msg, source=None: seen.append("stats"))
st.convs = SimpleNamespace(on_engine=lambda msg: seen.append("rows"))
server.State._on_engine(st, line(3))
check("server wiring", ["stats", "rows"], seen)

print("FAILURES" if fails else "all passed")
sys.exit(1 if fails else 0)
