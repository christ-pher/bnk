#!/usr/bin/env python3
"""Tests for Meta Muse-Glimmer-1.5 chat template rendering, ATEM reasoning/commentary/tool-call streaming parser,
effort mapping, thinking-loop wrap-up, and configs/models.py integration.
    .venv/bin/python tests/test_muse_chat.py"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from serve import server  # noqa: E402
from serve.chat import ChatTemplate, MuseGlimmerParser, make_parser  # noqa: E402
from tools import models  # noqa: E402

# Minimal faithful excerpt of meta-models/Muse-Glimmer-1.5-30B chat_template.jinja
MUSE_TEMPLATE = r"""{%- set tools = tools | default(none) -%}
{%- set add_generation_prompt = add_generation_prompt | default(false) -%}
{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}
{%- set current_date = current_date | default(strftime_now('%Y-%m-%d') if strftime_now is defined else none) -%}
{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}
{%- if not (reasoning_effort is string and reasoning_effort in reasoning_effort_map) -%}
{{- raise_exception('Unsupported reasoning_effort: ' ~ reasoning_effort) -}}
{%- endif -%}
{{- bos_token -}}
{{- '<|start|>system<|message|>Reasoning strength: ' ~ reasoning_effort_map[reasoning_effort] ~ '.' -}}
{%- if current_date -%}{{- '\nCurrent date: ' ~ current_date ~ '.' -}}{%- endif -%}
{%- if tools -%}{{- '\n<atem:function_calls>' -}}{%- endif -%}
{{- '<|eot|>' -}}
{%- for m in messages -%}
{%- if m['role'] == 'user' -%}
{{- '<|start|>user<|message|>' ~ m['content'] ~ '<|eot|>' -}}
{%- elif m['role'] == 'assistant' -%}
{%- generation -%}
{%- if m.get('reasoning_content') -%}{{- '<|start|>assistant to=self<|message|>' ~ m['reasoning_content'] ~ '<|eom|>' -}}{%- endif -%}
{%- if m.get('tool_calls') -%}
{%- for tc in m['tool_calls'] -%}
{{- '<|start|>assistant to=' ~ tc.function.name ~ '<|message|><atem:function_calls>\n<atem:invoke name="' ~ tc.function.name ~ '">\n' -}}
{%- for k, v in tc.function.arguments.items() -%}{{- '<atem:parameter name="' ~ k ~ '">' ~ v ~ '</atem:parameter>\n' -}}{%- endfor -%}
{{- '</atem:invoke>\n</atem:function_calls><|eot|>' -}}
{%- endfor -%}
{%- else -%}
{{- '<|start|>assistant to=user<|message|>' ~ (m.get('content') or '') ~ '<|eot|>' -}}
{%- endif -%}
{%- endgeneration -%}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|start|>assistant' -}}{%- endif -%}"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "line": {"type": "integer"},
                    "flags": {"type": "object"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "shell.run",
            "parameters": {
                "type": "object",
                "properties": {"cmd": {"type": "string"}},
            },
        },
    },
]

fails = 0


def check(name: str, cond: bool, detail: str = ""):
    global fails
    if not cond:
        fails += 1
    print(f"  {name:28s} {'OK' if cond else 'FAIL ' + detail}")


# 1. ChatTemplate detection, strftime_now, {% generation %} stripping, bos_token, effort mapping
tpl = ChatTemplate(MUSE_TEMPLATE)
check("template.muse detected", tpl.muse and tpl.system_anywhere)
check("make_parser returns Muse", isinstance(make_parser(tpl, True, TOOLS), MuseGlimmerParser))

S = server.S = SimpleNamespace()
S.template = tpl
S.tok = SimpleNamespace(
    chat_template=MUSE_TEMPLATE,
    ids={"bos_token_id": 0},
    tokens=["<|begin_of_text|>"],
    encode_chat=lambda text: [len(text)],
)
S.images = None
S.config = {"chat_template_kwargs": {"reasoning_effort": "xhigh"}}

for req_eff, want_strength in [
    (None, "Reasoning strength: 512."),
    ("low", "Reasoning strength: 8."),
    ("medium", "Reasoning strength: 32."),
    ("high", "Reasoning strength: 256."),
    ("xhigh", "Reasoning strength: 512."),
    ("max", "Reasoning strength: 512."),
    ("none", "Reasoning strength: 8."),
    (20, "Reasoning strength: 8."),
    (50, "Reasoning strength: 32."),
    (75, "Reasoning strength: 256."),
    (95, "Reasoning strength: 512."),
]:
    rendered = []
    S.tok.encode_chat = lambda text: rendered.append(text) or [1]
    body = {"messages": [{"role": "user", "content": "hi"}]}
    if req_eff is not None:
        body["reasoning_effort"] = req_eff
    _, thinking = server.chat_prompt(body)
    text = rendered[0]
    ok = (
        thinking is True
        and text.startswith("<|begin_of_text|><|start|>system<|message|>")
        and want_strength in text
        and "Current date: 20" in text
        and text.endswith("<|start|>assistant")
    )
    check(f"effort={req_eff!r}", ok, repr(text))

# 2. Streaming reasoning + commentary + parallel ATEM tool calls (byte-by-byte / small-chunk streaming)
STREAM = (
    ' to=self<|message|>Plan step 1.\nPlan step 2.<|eom|>'
    '<|start|>assistant to=commentary<|message|>Writing file and running check.<|eom|>'
    '<|start|>assistant to=write_file<|message|><atem:function_calls>\n'
    '<atem:invoke name="write_file">\n'
    '<atem:parameter name="path">a.json</atem:parameter>\n'
    '<atem:parameter name="content">{"a": 1}\n  keep indent</atem:parameter>\n'
    '<atem:parameter name="line">42</atem:parameter>\n'
    '<atem:parameter name="flags">{"ok": true}</atem:parameter>\n'
    '</atem:invoke>\n</atem:function_calls><|eom|>'
    '<|start|>assistant to=shell.run<|message|><atem:function_calls>\n'
    '<atem:invoke name="shell.run">\n'
    '<atem:parameter name="cmd">pytest -q</atem:parameter>\n'
    '</atem:invoke>\n</atem:function_calls><|eot|>'
)

for step in (1, 3, 17, len(STREAM)):
    p = MuseGlimmerParser(thinking=True, tools=TOOLS)
    pieces = []
    for i in range(0, len(STREAM), step):
        pieces.extend(p.feed(STREAM[i:i + step]))
    rest, content, calls = p.finish()
    pieces.extend(rest)
    r_text = "".join(t for k, t in pieces if k == "reasoning")
    c_text = "".join(t for k, t in pieces if k == "content")
    a0 = json.loads(calls[0]["function"]["arguments"]) if len(calls) >= 1 else None
    a1 = json.loads(calls[1]["function"]["arguments"]) if len(calls) >= 2 else None
    ok = (
        r_text == "Plan step 1.\nPlan step 2."
        and c_text == "Writing file and running check."
        and content == "Writing file and running check."
        and len(calls) == 2
        and calls[0]["function"]["name"] == "write_file"
        and a0 == {"path": "a.json", "content": '{"a": 1}\n  keep indent', "line": 42, "flags": {"ok": True}}
        and calls[1]["function"]["name"] == "shell.run"
        and a1 == {"cmd": "pytest -q"}
        and not p.partial_call
    )
    check(f"stream parallel (step={step})", ok, repr((r_text, c_text, calls)))

# 3. Normal reasoning + user answer + thinking-loop guard wrap-up
p = MuseGlimmerParser(thinking=True, tools=None)
out = p.feed(" to=self<|message|>Thinking in circles...")
check("in reasoning before wrap", p.mode == "reasoning")
out += p.feed(MuseGlimmerParser.WRAP_CLOSE + "Final concise answer.<|eot|>")
rest, content, calls = p.finish()
check("wrap-up closes reasoning", p.mode == "content" and content == "Final concise answer." and not calls)

# 4. Cut-off tool call preserves commentary content and populates partial_call
p = MuseGlimmerParser(thinking=True, tools=TOOLS)
p.feed(' to=commentary<|message|>Starting edit.<|eom|><|start|>assistant to=write_file<|message|><atem:function_calls>\n<atem:invoke name="write_file">\n<atem:parameter name="content">half')
_, content, calls = p.finish()
check("cut-off tool call", not calls and p.clean_content == "Starting edit." and "<atem:function_calls>" in p.partial_call)

# 5. Config discovery & alias resolution (without downloading any files)
for alias, want_name in [
    ("muse", "Muse-Glimmer-1.5-30B-Q8_0"),
    ("glimmer", "Muse-Glimmer-1.5-30B-Q8_0"),
    ("muse-1m", "Muse-Glimmer-1.5-30B-Q8_0-1M"),
    ("muse-512k", "Muse-Glimmer-1.5-30B-Q8_0-512Kx4"),
    ("muse-1m4", "Muse-Glimmer-1.5-30B-Q8_0-KV8-1Mx4"),
]:
    name, cfg = models.find(alias)
    ok = (
        name == want_name
        and cfg["source"]["repo"] == "unsloth/Muse-Glimmer-1.5-30B-GGUF"
        and cfg["source"]["files"] == ["Muse-Glimmer-1.5-30B-Q8_0.gguf", "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"]
        and cfg.get("dflash") == "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
    )
    check(f"config alias '{alias}'", ok, repr(name))

print("\n" + ("ALL MUSE CHAT & CONFIG TESTS PASSED" if not fails else f"{fails} FAILURE(S)"))
sys.exit(1 if fails else 0)
