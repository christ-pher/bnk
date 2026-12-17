"""templates/nemochonk.jinja (through the server's ChatTemplate) against mistral_common's InstructTokenizerV15.

    PYTHONPATH=~/.cache/bnk/mc2 ~/.cache/bnk/convert-venv/bin/python tools/chonk_template_check.py \
        --tekken ~/.cache/bnk/nemochonk/src/tekken.json [--gguf MODEL.gguf]

Renders each case both ways and compares the text (mistral_common's tokens joined as pieces); with --gguf also
the token ids (the server's tokenizer on our text against mistral_common's ids) and a corpus of plain text.
mistral_common 2.0.0rc1 (pip install --target ~/.cache/bnk/mc2 "mistral_common[image]==2.0.0rc1").
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from serve.chat import ChatTemplate  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                          "required": ["city"]}}},
         {"type": "function", "function": {"name": "run", "description": "Run a shell command",
                                           "parameters": {"type": "object", "properties": {"cmd": {"type": "string"},
                                                                                           "timeout": {"type": "integer"}}}}}]
CALL = lambda i, name, args: {"id": f"call{i:05d}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}

CASES = [
    ("one user", {"messages": [{"role": "user", "content": "Hi there"}]}),
    ("system", {"messages": [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "Hi"}]}),
    ("effort low", {"messages": [{"role": "user", "content": "2+2?"}], "reasoning_effort": "low"}),
    ("effort max", {"messages": [{"role": "user", "content": "2+2?"}], "reasoning_effort": "max"}),
    ("multi-turn", {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "a"},
                                 {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]}),
    ("thinking kept", {"messages": [{"role": "user", "content": "a"},
                                    {"role": "assistant", "content": "b", "reasoning_content": "let me think"},
                                    {"role": "user", "content": "c"}]}),
    ("tools", {"messages": [{"role": "system", "content": "You are an agent."}, {"role": "user", "content": "Weather in Paris?"}],
               "tools": TOOLS}),
    ("tool round", {"messages": [{"role": "user", "content": "Weather in Paris and Rome?"},
                                 {"role": "assistant", "content": "Checking.", "reasoning_content": "two calls",
                                  "tool_calls": [CALL(1, "get_weather", {"city": "Paris"}), CALL(2, "get_weather", {"city": "Rome"})]},
                                 {"role": "tool", "tool_call_id": "call00001", "name": "get_weather", "content": "Sunny 22C"},
                                 {"role": "tool", "tool_call_id": "call00002", "name": "get_weather", "content": "Rain 15C"}],
                    "tools": TOOLS}),
    ("call no content", {"messages": [{"role": "user", "content": "ls"},
                                      {"role": "assistant", "content": None, "tool_calls": [CALL(3, "run", {"cmd": "ls -la", "timeout": 5})]},
                                      {"role": "tool", "tool_call_id": "call00003", "name": "run", "content": "a.txt\nb.txt"},
                                      {"role": "assistant", "content": "Two files."}, {"role": "user", "content": "thanks"}],
                         "tools": TOOLS}),
    ("unicode", {"messages": [{"role": "user", "content": "Ünïcödé — 日本語 ✓ {\"json\": [1, 2]}\n\ttabs"}]}),
]

CORPUS = ["Hello, world! 1234567 numbers 12 345 6789012.", "def f(x):\n    return x ** 2  # square\n",
          "Ünïcödé — 日本語のテキスト ✓ emojis 😀👍 and   spaces\n\n\nlines", "[INST] not special when plain [/INST]",
          "<s>tags</s> and [THINK] markers", "URL https://example.com/a?b=c&d=e#f, path /usr/local/bin.",
          "    indented\n\tTabbed\r\nWindows line\r\n", "1,000,000.50 € and 3.14159e-10"]


def to_mc(req: dict) -> dict:
    """The OpenAI-style request in mistral_common's terms: reasoning_content as a thinking chunk."""
    out = dict(req)
    msgs = []
    for m in req["messages"]:
        m = dict(m)
        rc = m.pop("reasoning_content", None)
        if rc:
            parts = [{"type": "thinking", "thinking": rc}]
            if m.get("content"):
                parts.append({"type": "text", "text": m["content"]})
            m["content"] = parts
        msgs.append(m)
    out["messages"] = msgs
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tekken", default=os.path.expanduser("~/.cache/bnk/nemochonk/src/tekken.json"))
    ap.add_argument("--gguf", default="")
    ap.add_argument("--image", action="append", default=[], help="with --gguf: image files for the image layouts (two)")
    ap.add_argument("--template", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "templates", "nemochonk.jinja"))
    a = ap.parse_args()
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    mt = MistralTokenizer.from_file(a.tekken)
    tk = mt.instruct_tokenizer.tokenizer
    tpl = ChatTemplate(open(a.template).read())
    ours_tok = None
    if a.gguf:
        from serve.tokenizer import Tokenizer
        ours_tok = Tokenizer.from_gguf(a.gguf)
    bad = 0
    for name, req in CASES:
        ref = mt.encode_chat_completion(ChatCompletionRequest(**to_mc(req)))
        ref_text = "".join(tk.id_to_piece(i) for i in ref.tokens)
        kw = {"reasoning_effort": req["reasoning_effort"]} if "reasoning_effort" in req else {}
        text = tpl.render(req["messages"], tools=req.get("tools"), add_generation_prompt=True, **kw)
        same = text == ref_text
        msg = "text same" if same else "TEXT DIFFERS"
        if ours_tok is not None:
            ids = ours_tok.encode_chat(text)
            same_ids = ids == list(ref.tokens)
            msg += ", ids same" if same_ids else f", IDS DIFFER ({len(ids)} vs {len(ref.tokens)})"
            same = same and same_ids
        print(f"{name:16s} {msg}")
        if not same:
            bad += 1
            print("  ours:", repr(text))
            print("  ref: ", repr(ref_text))
    if ours_tok is not None:
        for s in CORPUS:
            ref = tk.encode(s, bos=False, eos=False)
            ids = ours_tok.encode(s, parse_special=False)
            ok = ids == ref
            bad += not ok
            print(f"corpus {s[:30]!r:34s} {'ids same' if ok else 'IDS DIFFER'}")
            if not ok:
                print("  ours:", ids)
                print("  ref: ", ref)
    if ours_tok is not None and len(a.image) >= 2:   # images: our [IMG] expanded by the server vs mistral_common's runs
        import base64
        import tempfile
        from serve.vision import Images
        ims = Images(tempfile.mkdtemp(), mistral={"patch": 14, "merge": 2, "max_size": 1540})
        url = lambda p: "data:image/png;base64," + base64.b64encode(open(p, "rb").read()).decode()
        I1, I2 = ({"type": "image_url", "image_url": {"url": url(p)}} for p in a.image[:2])
        T = lambda s: {"type": "text", "text": s}
        for parts in ([T("What is this?"), I1], [T("A"), T("B"), I1], [I1, T("A")], [T("A"), I1, T("B")],
                      [I1, T("and"), I2, T("Compare.")], [T("x"), I1, I2], [I1, I2]):
            msgs = [{"role": "user", "content": parts}, {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": [T("again"), I2]}]
            ref = mt.encode_chat_completion(ChatCompletionRequest(messages=msgs)).tokens
            ids = ours_tok.encode_chat(tpl.render(msgs, add_generation_prompt=True))
            ids, _ = ims.expand(ids, ours_tok.id_of("[IMG]"), msgs)
            ok = ["I" if t in (10, 12, 13) else t for t in ref] == ["I" if t < 0 else t for t in ids]
            bad += not ok
            print(f"images {[p['type'][:5] for p in parts]!s:44s} {'ids same' if ok else 'IDS DIFFER'}")
    print("all same" if not bad else f"{bad} differences")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
