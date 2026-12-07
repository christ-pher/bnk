"""Per-conversation reqs samples: each generating conversation carries its cumulative token count alongside its
5-sample averaged tok/s, several at once, and finished conversations drop out of the samples (and the state)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import serve.telemetry as telemetry_mod  # noqa: E402
from serve.telemetry import Telemetry  # noqa: E402


def make_telemetry(monkeypatch, clock):
    # _per_request touches only decoding/_conv_prev/_conv_tps and time.time(); skip __init__ (sampler/GPU threads)
    monkeypatch.setattr(telemetry_mod.time, "time", lambda: clock["now"])
    tel = Telemetry.__new__(Telemetry)
    tel.decoding = None
    tel._conv_prev = {}
    tel._conv_tps = {}
    return tel


def test_reqs_carry_tokens_and_averaged_tps(monkeypatch):
    clock = {"now": 1000.0}
    tel = make_telemetry(monkeypatch, clock)
    state = [(1, "alpha", 100), (2, "beta", 50)]
    tel.decoding = lambda: list(state)

    assert tel._per_request() == []  # first sighting only seeds the previous counters

    clock["now"] = 1001.0
    state = [(1, "alpha", 110), (2, "beta", 70)]  # 10 tok and 20 tok in 1 s
    assert tel._per_request() == [
        {"conv": 1, "label": "alpha", "tokens": 110, "tps": 10.0},
        {"conv": 2, "label": "beta", "tokens": 70, "tps": 20.0},
    ]

    clock["now"] = 1002.0
    state = [(1, "alpha", 130), (2, "beta", 80)]  # 20 tok/s and 10 tok/s this second
    assert tel._per_request() == [
        {"conv": 1, "label": "alpha", "tokens": 130, "tps": 15.0},  # (10 + 20) / 2 over the last 5 samples
        {"conv": 2, "label": "beta", "tokens": 80, "tps": 15.0},    # (20 + 10) / 2
    ]


def test_finished_conversation_drops_out(monkeypatch):
    clock = {"now": 2000.0}
    tel = make_telemetry(monkeypatch, clock)
    state = [(1, "alpha", 100), (2, "beta", 50)]
    tel.decoding = lambda: list(state)
    tel._per_request()  # seed

    clock["now"] = 2001.0
    state = [(1, "alpha", 120), (2, "beta", 60)]
    assert [r["conv"] for r in tel._per_request()] == [1, 2]

    clock["now"] = 2002.0
    state = [(1, "alpha", 140)]  # beta finished
    assert tel._per_request() == [{"conv": 1, "label": "alpha", "tokens": 140, "tps": 20.0}]
    assert 2 not in tel._conv_prev and 2 not in tel._conv_tps

    # a conversation that starts again is a first sighting: seeded, not sampled, until the next tick
    clock["now"] = 2003.0
    state = [(1, "alpha", 160), (2, "beta", 5)]
    assert [r["conv"] for r in tel._per_request()] == [1]
