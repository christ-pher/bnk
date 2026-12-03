"""EnginePair routing: affinity keeps a conversation on its engine, but never strands a request behind another
while the other GPU is idle (two benchmarks sharing a long system prompt used to queue on GPU 0)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from serve.engine import EnginePair  # noqa: E402


class Fake:
    def __init__(self):
        self.ready = None
        self.info = {"slots": 1}

    def slots(self):
        return 1

    def waiters(self):
        return 0

    def generate(self, prompt, params, on_start=None):
        yield {"done": True}


def test_shared_system_prompt_spreads():
    pair = EnginePair([Fake(), Fake()])
    sysp = list(range(3000))
    a, b = sysp + [10, 11, 12] * 50, sysp + [20, 21, 22] * 50
    ga = pair.generate(a, {}); next(ga)          # A runs (engine 0: both idle)
    assert pair.busy == [1, 0]
    gb = pair.generate(b, {}); next(gb)          # B shares 3,000 tokens with A, but engine 0 is full
    assert pair.busy == [1, 1], pair.busy
    # A's history survives B's arrival on engine 1 (B is not A's later turn)
    assert any(p == a for p in pair.recent[0])
    for g in (ga, gb):
        list(g)
    # follow-ups go home
    assert pair.pick(a + [1] * 100) == 0
    assert pair.pick(b + [1] * 100) == 1


def test_later_turn_moves_history():
    pair = EnginePair([Fake(), Fake()])
    a = list(range(2000))
    list(pair.generate(a, {}))
    assert pair.pick(a + [5] * 10) == 0
    # engine 0 busy with someone else: the turn moves to engine 1, and its old prompt leaves engine 0
    other = list(range(5000, 7000))
    go = pair.generate(other, {}); next(go)
    assert pair.busy == [1, 0]
    t = pair.generate(a + [5] * 10, {}); next(t)
    assert pair.busy == [1, 1]
    assert not any(p == a for p in pair.recent[0])   # the conversation lives on engine 1 now
    list(go); list(t)
    assert pair.pick(a + [5] * 20) == 1


def test_all_full_keeps_affinity():
    pair = EnginePair([Fake(), Fake()])
    a = list(range(2000))
    list(pair.generate(a, {}))
    g1 = pair.generate(list(range(9000, 9100)), {}); next(g1)
    g2 = pair.generate(list(range(8000, 8100)), {}); next(g2)
    assert pair.busy == [1, 1]
    assert pair.pick(a + [1]) == 0              # nowhere free: wait where the context is
    list(g1); list(g2)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
