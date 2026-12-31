"""Chat template rendering and streaming output parsing (reasoning / content / tool calls)."""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import uuid

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment


def _text(content) -> str:
    """A message's text: a string, or the text parts of an OpenAI content list."""
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return content or ""


# Inkling 2's template (its <|message_*|> roles): a list of blocks per turn, each closed by <|end_message|>
INKLING_MARK = "<|message_user|>"


def is_inkling(source: str) -> bool:
    return INKLING_MARK in source and "<|content_image|>" in source


class ChatTemplate:
    def __init__(self, source: str):
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=True)

        def raise_exception(msg):
            raise jinja2.exceptions.TemplateError(msg)

        def tojson(v, indent=None, sort_keys=False, separators=None, **_):
            # Inkling's template asks for sorted keys and compact separators (how its tool specs and calls were
            # trained); the others take the defaults
            return json.dumps(v, ensure_ascii=False, indent=indent, sort_keys=sort_keys,
                              separators=tuple(separators) if separators else None)

        env.globals["raise_exception"] = raise_exception
        env.globals["strftime_now"] = lambda fmt: datetime.datetime.now().strftime(fmt)
        env.filters["tojson"] = tojson
        self.inkling = is_inkling(source)
        # Mistral 5 (tekken v15: [INST] turns, [MODEL_SETTINGS] with reasoning_effort low / high / max): the model
        # opens its own [THINK] block; tool calls [TOOL_CALLS]name[ARGS]{json}
        self.mistral = "[MODEL_SETTINGS]" in source and "[INST]" in source
        # Meta Muse-Glimmer (ATEM channels: <|start|>assistant to=self|commentary|user|<tool><|message|>...<|eom|>/<|eot|>)
        self.muse = "<atem:function_calls>" in source and "<|message|>" in source
        # Qwen4's template: reasoning_effort xhigh / high / low / off, nothing else
        self.qwen4 = "Supported efforts are xhigh, high, low and off" in source
        # Hugging Face's {% generation %} marks (assistant-token masks for training: Inkling's, Qwen4's, Muse-Glimmer's)
        # are not jinja2 tags
        source = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", source)
        self.template = env.from_string(source)
        # DeepSeek-V4.1's template renders system messages anywhere in the conversation (<｜System｜>)
        self.native_system = "<｜System｜>" in source
        # templates that render a system message anywhere in the conversation (DeepSeek's, Inkling's, Muse-Glimmer's)
        self.system_anywhere = self.native_system or self.inkling or self.muse

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs) -> str:
        # Qwen templates take one system message, first ("System message must be at the beginning"), and some know
        # no "developer" role; agent harnesses send developer messages, several at the start and more mid-conversation
        # (reminders, steering). Leading ones merge into one system message (trimmed, joined by newlines, as the
        # templates that accept several do), later ones become user turns (system turns where the template has them).
        # A lone leading system message is untouched.
        lead = 0
        while lead < len(messages) and messages[lead].get("role") in ("system", "developer"):
            lead += 1
        msgs = []
        if lead > 1 or (lead == 1 and messages[0].get("role") == "developer"):
            parts = (_text(m.get("content")).strip() for m in messages[:lead])
            msgs.append({"role": "system", "content": "\n".join(p for p in parts if p)})
        else:
            msgs.extend(dict(m) for m in messages[:lead])
        for m in messages[lead:]:
            m = dict(m)
            if m.get("role") in ("system", "developer"):
                m["role"] = "system" if self.system_anywhere else "user"
            # OpenAI tool calls carry JSON-string arguments; the template wants a mapping
            if m.get("tool_calls"):
                calls = []
                for tc in m["tool_calls"]:
                    tc = json.loads(json.dumps(tc))
                    fn = tc.get("function", tc)
                    if isinstance(fn.get("arguments"), str):
                        try:
                            fn["arguments"] = json.loads(fn["arguments"]) if fn["arguments"].strip() else {}
                        except json.JSONDecodeError:
                            fn["arguments"] = {"input": fn["arguments"]}
                    calls.append(tc)
                m["tool_calls"] = calls
            msgs.append(m)
        kw = {k: v for k, v in kwargs.items() if v is not None}
        return self.template.render(messages=msgs, tools=tools or None, add_generation_prompt=add_generation_prompt,
                                    **kw)


# DeepSeek-V4.1 writes its tool-call tags with a space after the one-token marker: "<｜DSML｜ calls>", "<｜DSML｜ invoke",
# "<｜DSML｜ parameter" (encoding/encoding.py in the model repository; its README: "the V4 format used
# <｜DSML｜tool_calls> without a space"). The chat template embedded in the GSQ-RCO GGUFs is V4's, so unpatched every
# prompt teaches the model the other spelling and re-renders its own earlier calls in it.
_DSML_V4 = (("dsml_token + 'tool_calls", "dsml_token + ' calls"), ("dsml_token + 'invoke", "dsml_token + ' invoke"),
            ("dsml_token + 'parameter", "dsml_token + ' parameter"))


def dsml_v41_template(source: str, model_name: str) -> str:
    """A V4.1 model's template with V4.1's tool-call spelling; any other template comes back unchanged."""
    if "V4.1" not in model_name or _DSML_V4[0][0] not in source:
        return source
    for old, new in _DSML_V4:
        source = source.replace(old, new)
    return source


_TOOL_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.S)
_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)
# DeepSeek-V4.1's DSML calls, as its encoder writes them: "<｜DSML｜ calls>", "<｜DSML｜ invoke name=..>",
# "<｜DSML｜ parameter name=.. string=..>" (｜DSML｜ is one token, id 128825, followed by a space-prefixed word). The
# GGUF's template spelled them V4's way (dsml_v41_template above fixes that at load); "tool_calls" / "function_calls"
# stay accepted for a history rendered before the fix. string="true" keeps the value as text, "false" parses it as JSON.
DSML = "｜DSML｜"
_DSML_BLOCK_RE = re.compile(r"<｜DSML｜\s*(?:tool_|function_)?calls\s*>(.*?)</｜DSML｜\s*(?:tool_|function_)?calls\s*>", re.S)
_DSML_INVOKE_RE = re.compile(r"<｜DSML｜\s*invoke\s+name\s*=\s*\"([^\"\n]*)\"\s*>(.*?)</｜DSML｜\s*invoke\s*>", re.S)
_DSML_PARAM_RE = re.compile(r"<｜DSML｜\s*parameter\s+name\s*=\s*\"([^\"\n]*)\"(?:\s+string\s*=\s*\"(true|false)\")?\s*>(.*?)</｜DSML｜\s*parameter\s*>", re.S)
# what opens a tool call in the stream (held back from the content until the end): Qwen's tag, or any DSML tag
TOOL_STARTS = ("<tool_call>", "<" + DSML)


def _param_types(tools) -> dict:
    """{function name: {parameter: JSON-schema type}} from a request's tools (OpenAI `function.parameters` or
    Anthropic `input_schema`)."""
    out = {}
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        schema = fn.get("parameters") or fn.get("input_schema") or {}
        props = schema.get("properties") if isinstance(schema, dict) else None
        if fn.get("name") and isinstance(props, dict):
            out[fn["name"]] = {k: (v.get("type") if isinstance(v, dict) else None) for k, v in props.items()}
    return out


def parse_tool_calls(text: str, tools=None):
    """-> (content without the calls, [OpenAI tool_call dicts]). The model writes each argument as plain text
    between <parameter> tags; the request's tool schema says which are strings (kept as text, even when the text
    happens to be JSON, e.g. a file's content) and which are structured (parsed from JSON). Without a schema for
    a parameter, JSON is tried first, text is the fallback."""
    calls = []
    types = _param_types(tools)
    for blk in _DSML_BLOCK_RE.finditer(text):
        for m in _DSML_INVOKE_RE.finditer(blk.group(1)):
            args = {}
            name = m.group(1).strip()
            for p in _DSML_PARAM_RE.finditer(m.group(2)):
                pname, is_str, raw = p.group(1).strip(), p.group(2), p.group(3)
                as_text = is_str == "true" if is_str else types.get(name, {}).get(pname) == "string"
                if as_text:
                    args[pname] = raw
                    continue
                try:
                    args[pname] = json.loads(raw)
                except (json.JSONDecodeError, ValueError):
                    args[pname] = raw
            calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                          "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
    if calls:
        return _DSML_BLOCK_RE.sub("", text).strip(), calls
    for m in _TOOL_RE.finditer(text):
        args = {}
        name = m.group(1).strip()
        for p in _PARAM_RE.finditer(m.group(2)):
            raw = p.group(2)
            pname = p.group(1).strip()
            if types.get(name, {}).get(pname) == "string":
                args[pname] = raw
                continue
            try:
                args[pname] = json.loads(raw)
            except (json.JSONDecodeError, ValueError):
                args[pname] = raw
        calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                      "function": {"name": m.group(1).strip(), "arguments": json.dumps(args, ensure_ascii=False)}})
    content = _TOOL_RE.sub("", text).strip() if calls else text
    return content, calls


def shield_special_tokens(messages, special_re) -> tuple[list, dict[str, str]]:
    """Replaces any literal tokenizer special tokens appearing inside message payloads (user/tool/assistant text
    and tool-call arguments) with deterministic content-addressed sentinels so chat-template rendering keeps
    scaffolding special tokens intact while Tokenizer.encode_chat encodes untrusted payloads with parse_special=False.
    Zero-copy fast path when no special token appears in any message."""
    if special_re is None or os.environ.get("BNK_SAFE_SPECIAL_TOKENS", "1") == "0":
        return messages, {}
    literal_map: dict[str, str] = {}

    def _sub_str(s: str) -> str:
        if not isinstance(s, str) or not s or not special_re.search(s):
            return s

        def _repl(m):
            tok = m.group(0)
            key = "\ue000BNK_LIT_" + hashlib.sha1(tok.encode("utf-8")).hexdigest()[:12] + "\ue001"
            literal_map[key] = tok
            return key

        return special_re.sub(_repl, s)

    def _sub_val(v):
        if isinstance(v, str):
            return _sub_str(v)
        if isinstance(v, list):
            changed = False
            out = []
            for item in v:
                nv = _sub_val(item)
                if nv is not item:
                    changed = True
                out.append(nv)
            return out if changed else v
        if isinstance(v, dict):
            changed = False
            out = {}
            for k, val in v.items():
                nv = _sub_val(val) if k in ("text", "content", "reasoning_content", "arguments") else val
                if nv is not val:
                    changed = True
                out[k] = nv
            return out if changed else v
        return v

    changed_any = False
    out_msgs = []
    for m in messages:
        if not isinstance(m, dict):
            out_msgs.append(m)
            continue
        nm = None
        for field in ("content", "reasoning_content", "tool_calls"):
            val = m.get(field)
            if val is None:
                continue
            nval = _sub_val(val)
            if nval is not val:
                if nm is None:
                    nm = dict(m)
                nm[field] = nval
        if nm is not None:
            changed_any = True
            out_msgs.append(nm)
        else:
            out_msgs.append(m)
    return (out_msgs if changed_any else messages), literal_map


class OutputParser:
    """Streams model text into (kind, text) pieces: kind is 'reasoning' or 'content'. Tool-call markup is held
    back from the content stream and parsed at the end. When token IDs for </think> / ｜DSML｜ are provided and
    feed_tokens() is used, transitions are matched by token ID rather than raw text so literal mentions inside
    reasoning or content cannot prematurely close thinking or hijack tool-call parsing."""

    def __init__(self, thinking: bool, tools=None, think_end_id: int | None = None,
                 think_start_id: int | None = None, dsml_id: int | None = None):
        self.tools = tools   # the request's tool schemas: they type the parsed arguments
        self.mode = "reasoning" if thinking else "content"
        self.think_end_id = think_end_id
        self.think_start_id = think_start_id
        self.dsml_id = dsml_id
        self._lstrip_after_think = False
        self.buf = ""
        self.content_all = ""
        self.reasoning_all = ""
        self.in_tool = False
        self._tool_start_pos: int | None = None
        self.partial_call = ""     # after finish(): tool-call markup that never closed (the generation was cut off)
        self.clean_content = ""    # after finish(): the content before that markup

    def feed_tokens(self, ids: list[int], dec):
        """Token-ID-aware streaming feed (deepseek-recipe pattern): matches </think> and ｜DSML｜ by token ID
        when those IDs are configured, falling back to text matching otherwise."""
        if self.think_end_id is None and self.dsml_id is None:
            return self.feed(dec.feed(ids))
        out = []
        for tid in ids:
            txt = dec.feed([tid])
            if self.mode == "reasoning":
                if self.think_end_id is not None:
                    if tid == self.think_end_id:
                        if self.buf:
                            out.append(("reasoning", self.buf))
                            self.reasoning_all += self.buf
                            self.buf = ""
                        self.mode = "content"
                        self._lstrip_after_think = True
                        continue
                    if txt:
                        out.append(("reasoning", txt))
                        self.reasoning_all += txt
                    continue
                if txt:
                    out.extend(self.feed(txt))
                continue
            # content mode
            if self.in_tool:
                if txt:
                    self.content_all += txt
                continue
            if self._lstrip_after_think and txt:
                txt = txt.lstrip("\n")
                if txt:
                    self._lstrip_after_think = False
            if self.dsml_id is not None and tid == self.dsml_id:
                if self.buf.endswith("<"):
                    emit = self.buf[:-1]
                    if emit:
                        out.append(("content", emit))
                        self.content_all += emit
                    self._tool_start_pos = len(self.content_all)
                    self.content_all += "<" + txt
                else:
                    if self.buf:
                        out.append(("content", self.buf))
                        self.content_all += self.buf
                    self._tool_start_pos = len(self.content_all)
                    self.content_all += txt
                self.buf = ""
                self.in_tool = True
                continue
            if (self.think_start_id is not None and tid == self.think_start_id
                    and not self.content_all.strip() and not self.buf.strip()):
                self.buf = ""
                self.mode = "reasoning"
                continue
            if not txt:
                continue
            if self.dsml_id is not None:
                # Hold back only a trailing '<' (so a following dsml_id token forms '<｜DSML｜') or a '<tool_call>' prefix.
                self.buf += txt
                if not self.content_all.strip() and not self.buf.strip():
                    continue
                if not self.content_all.strip():
                    self.buf = self.buf.lstrip()
                tc_i = self.buf.find("<tool_call>")
                if tc_i >= 0:
                    if tc_i:
                        out.append(("content", self.buf[:tc_i]))
                        self.content_all += self.buf[:tc_i]
                    self._tool_start_pos = len(self.content_all)
                    self.content_all += self.buf[tc_i:]
                    self.buf = ""
                    self.in_tool = True
                    continue
                keep = max(_partial_suffix(self.buf, "<tool_call>"), 1 if self.buf.endswith("<") else 0)
                emit, self.buf = self.buf[:len(self.buf) - keep], self.buf[len(self.buf) - keep:]
                if emit:
                    out.append(("content", emit))
                    self.content_all += emit
            else:
                out.extend(self.feed(txt))
        return out

    def feed(self, text: str):
        self.buf += text
        out = []
        while self.buf:
            if self.mode == "reasoning":
                i = self.buf.find("</think>")
                if i < 0:
                    keep = _partial_suffix(self.buf, "</think>")
                    emit, self.buf = self.buf[:len(self.buf) - keep], self.buf[len(self.buf) - keep:]
                    if emit:
                        out.append(("reasoning", emit))
                        self.reasoning_all += emit
                    break
                if i:
                    out.append(("reasoning", self.buf[:i]))
                    self.reasoning_all += self.buf[:i]
                self.buf = self.buf[i + len("</think>"):].lstrip("\n")
                self.mode = "content"
                continue
            # content: hold back anything that may start a tool call or a stray think tag
            if self.in_tool:
                self.content_all += self.buf
                self.buf = ""
                break
            i = min((j for j in (self.buf.find(t) for t in TOOL_STARTS) if j >= 0), default=-1)
            if i >= 0:
                if i:
                    out.append(("content", self.buf[:i]))
                    self.content_all += self.buf[:i]
                self.content_all += self.buf[i:]
                self.buf = ""
                self.in_tool = True
                break
            if not self.content_all.strip() and not self.buf.strip():
                break   # only whitespace so far: hold it (leading blank lines are dropped below)
            if not self.content_all.strip():
                self.buf = self.buf.lstrip()
            if self.buf.startswith("<think>") and not self.content_all.strip():
                self.buf = self.buf.lstrip()[len("<think>"):]
                self.mode = "reasoning"
                continue
            keep = max(_partial_suffix(self.buf, "<think>"), *(_partial_suffix(self.buf, t) for t in TOOL_STARTS))
            emit, self.buf = self.buf[:len(self.buf) - keep], self.buf[len(self.buf) - keep:]
            if emit:
                out.append(("content", emit))
                self.content_all += emit
            break
        return out

    def finish(self):
        out = []
        if self.buf:
            kind = self.mode
            out.append((kind, self.buf))
            if kind == "reasoning":
                self.reasoning_all += self.buf
            else:
                self.content_all += self.buf
            self.buf = ""
        if self._tool_start_pos is not None:
            prefix = self.content_all[:self._tool_start_pos]
            tool_part = self.content_all[self._tool_start_pos:]
            tail_content, calls = parse_tool_calls(tool_part, self.tools)
            if self.in_tool:
                i = min((j for j in (tail_content.find(t) for t in TOOL_STARTS) if j >= 0), default=-1)
                if i >= 0:
                    self.partial_call = tail_content[i:]
                    self.clean_content = prefix + tail_content[:i]
                    tail_content = tail_content[:i]
            content = (prefix + tail_content).strip() if calls else self.content_all
            return out, content, calls
        content, calls = parse_tool_calls(self.content_all, self.tools)
        if self.in_tool:
            # markup left after the complete calls are taken out is a call that never closed (the generation was
            # cut off inside it, or it was malformed): kept apart for the server to report
            i = min((j for j in (content.find(t) for t in TOOL_STARTS) if j >= 0), default=-1)
            if i >= 0:
                self.partial_call, self.clean_content = content[i:], content[:i]
                if calls:
                    content = self.clean_content.strip()
        return out, content.strip() if calls else self.content_all, calls


class InklingParser:
    """OutputParser for Inkling 2: the answer is a list of blocks, each <|message_model|> then
    <|content_thinking|> (reasoning) or <|content_text|> (content) or NAME<|content_invoke_tool_json|>{"name": ..,
    "args": {..}} (a tool call), closed by <|end_message|>; the turn ends with <|content_model_end_sampling|>
    (llama.cpp's common/parsers/inkling.cpp). Text outside any block counts as content."""
    HEADER, THINK, TEXT, TOOL, END = ("<|message_model|>", "<|content_thinking|>", "<|content_text|>",
                                      "<|content_invoke_tool_json|>", "<|end_message|>")
    EOS = "<|content_model_end_sampling|>"
    MARKS = (HEADER, THINK, TEXT, TOOL, END, EOS)
    # the thinking-loop guard's wrap-up closes the thinking block and opens the answer's
    WRAP_CLOSE = END + HEADER + TEXT

    def __init__(self, thinking: bool, tools=None):
        self.tools = tools
        self.state = "between"   # between blocks | head (after a header) | reasoning | content | tool
        self.mode = "reasoning" if thinking else "content"
        self.buf = ""
        self.head = ""
        self.tool_json = ""
        self.content_all = ""
        self.reasoning_all = ""
        self.calls = []
        self.in_tool = False
        self.partial_call = ""
        self.clean_content = ""

    def _emit(self, out, kind, text):
        if not text:
            return
        if kind == "reasoning":
            self.reasoning_all += text
        else:
            if not self.content_all.strip():
                text = text.lstrip()
                if not text:
                    return
            self.content_all += text
        out.append((kind, text))

    def _call(self, name, raw):
        try:
            obj = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            return False
        if not isinstance(obj, dict):
            return False
        args = obj.get("args", obj.get("arguments", {}))
        self.calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                           "function": {"name": (obj.get("name") or name).strip(),
                                        "arguments": json.dumps(args if args is not None else {}, ensure_ascii=False)}})
        return True

    def feed(self, text: str):
        self.buf += text
        out = []
        while self.buf:
            i = min((j for j in (self.buf.find(m) for m in self.MARKS) if j >= 0), default=-1)
            if i < 0:
                keep = max(_partial_suffix(self.buf, m) for m in self.MARKS)
                chunk, self.buf = self.buf[:len(self.buf) - keep], self.buf[len(self.buf) - keep:]
                self._text(out, chunk)
                break
            self._text(out, self.buf[:i])
            mark = next(m for m in self.MARKS if self.buf.startswith(m, i))
            self.buf = self.buf[i + len(mark):]
            self._mark(mark)
        return out

    def _text(self, out, chunk):
        if not chunk:
            return
        if self.state == "reasoning":
            self._emit(out, "reasoning", chunk)
        elif self.state == "content" or self.state == "between":
            self._emit(out, "content", chunk)
        elif self.state == "head":
            self.head += chunk   # a tool's name, before <|content_invoke_tool_json|>
        elif self.state == "tool":
            self.tool_json += chunk

    def _mark(self, mark):
        if mark == self.HEADER:
            self.state, self.head = "head", ""
        elif mark == self.THINK and self.state == "head":
            self.state, self.mode = "reasoning", "reasoning"
        elif mark == self.TEXT and self.state in ("head", "between"):
            self.state, self.mode = "content", "content"
        elif mark == self.TOOL and self.state == "head":
            self.state, self.mode, self.tool_json, self.in_tool = "tool", "content", "", True
        elif mark == self.END:
            if self.state == "tool":
                if self._call(self.head, self.tool_json):
                    self.in_tool = False
                    self.tool_json = ""
                else:
                    self.partial_call = self.head + self.TOOL + self.tool_json
            elif self.state == "reasoning":
                self.mode = "content"
            self.state = "between"
        elif mark == self.EOS:
            self.state = "between"

    def finish(self):
        out = []
        if self.buf:
            self._text(out, self.buf)
            self.buf = ""
        if self.state == "tool" and self.tool_json:
            # cut off inside a call (or it never closed): kept apart for the server to report
            if not self._call(self.head, self.tool_json):
                self.partial_call = self.head + self.TOOL + self.tool_json
        self.clean_content = self.content_all
        content = self.content_all.strip() if self.calls else self.content_all
        return out, content, self.calls


class MistralParser:
    """OutputParser for Mistral 5 (tekken v15): [THINK]reasoning[/THINK], then the answer, then any tool calls,
    each [TOOL_CALLS]NAME[ARGS]{json arguments}; the turn ends with </s> (the engine's end of sequence). The model
    opens its own thinking block, so the parser starts in content and switches on a leading [THINK]."""
    THINK, END_THINK, CALL, ARGS = "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"
    WRAP_CLOSE = "[/THINK]"   # the thinking-loop guard's wrap-up closes the reasoning so

    def __init__(self, thinking: bool, tools=None):
        self.tools = tools
        self.mode = "content"
        self.buf = ""
        self.content_all = ""
        self.reasoning_all = ""
        self.calls_raw = ""
        self.in_tool = False
        self.partial_call = ""
        self.clean_content = ""

    def _emit(self, out, kind, text):
        if not text:
            return
        if kind == "reasoning":
            self.reasoning_all += text
        else:
            self.content_all += text
        out.append((kind, text))

    def feed(self, text: str):
        self.buf += text
        out = []
        while self.buf:
            if self.mode == "reasoning":
                i = self.buf.find(self.END_THINK)
                if i < 0:
                    keep = _partial_suffix(self.buf, self.END_THINK)
                    self._emit(out, "reasoning", self.buf[:len(self.buf) - keep])
                    self.buf = self.buf[len(self.buf) - keep:]
                    break
                self._emit(out, "reasoning", self.buf[:i])
                self.buf = self.buf[i + len(self.END_THINK):].lstrip("\n")
                self.mode = "content"
                continue
            if self.in_tool:
                self.calls_raw += self.buf
                self.buf = ""
                break
            if not self.content_all.strip() and self.buf.lstrip().startswith(self.THINK):
                self.buf = self.buf.lstrip()[len(self.THINK):]
                self.mode = "reasoning"
                continue
            i = self.buf.find(self.CALL)
            if i >= 0:
                if self.content_all.strip() or self.buf[:i].strip():
                    self._emit(out, "content", self.buf[:i] if self.content_all.strip() else self.buf[:i].lstrip())
                self.calls_raw = self.buf[i:]
                self.buf = ""
                self.in_tool = True
                break
            if not self.content_all.strip() and not self.buf.strip():
                break   # only whitespace so far: hold it
            if not self.content_all.strip():
                self.buf = self.buf.lstrip()
            keep = max(_partial_suffix(self.buf, self.THINK), _partial_suffix(self.buf, self.CALL))
            self._emit(out, "content", self.buf[:len(self.buf) - keep])
            self.buf = self.buf[len(self.buf) - keep:]
            break
        return out

    def _parse_calls(self):
        calls, bad = [], ""
        dec = json.JSONDecoder()
        for part in self.calls_raw.split(self.CALL)[1:]:
            name, sep, rest = part.partition(self.ARGS)
            try:
                if not sep:
                    raise ValueError("no [ARGS]")
                args, end = dec.raw_decode(rest.strip())
                if not isinstance(args, dict) or rest.strip()[end:].strip():
                    raise ValueError("not one JSON object")
            except ValueError:
                bad += self.CALL + part
                continue
            calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                          "function": {"name": name.strip(), "arguments": json.dumps(args, ensure_ascii=False)}})
        return calls, bad

    def finish(self):
        out = []
        if self.buf:
            if self.mode == "reasoning":
                self._emit(out, "reasoning", self.buf)
            elif self.in_tool:
                self.calls_raw += self.buf
            else:
                self._emit(out, "content", self.buf)
            self.buf = ""
        calls = []
        if self.in_tool:
            calls, bad = self._parse_calls()
            if bad:   # a call cut off (or malformed): kept apart for the server to report
                self.partial_call = bad
        self.clean_content = self.content_all
        return out, self.content_all.strip() if calls else self.content_all, calls


_ATEM_BLOCK_RE = re.compile(r"<atem:function_calls>\s*(.*?)\s*</atem:function_calls>", re.S)
_ATEM_INVOKE_RE = re.compile(r'<atem:invoke\s+name\s*=\s*"([^"\n]*)"\s*>(.*?)</atem:invoke>', re.S)
_ATEM_PARAM_RE = re.compile(r'<atem:parameter\s+name\s*=\s*"([^"\n]*)"\s*>(.*?)</atem:parameter>', re.S)


class MuseGlimmerParser:
    """OutputParser for Meta Muse-Glimmer (1.0 & 1.5 ATEM protocol):
    The generation prompt ends with '<|start|>assistant'. The model emits one or more recipient-scoped messages:
      - ' to=self<|message|>...<|eom|>'            -> reasoning ('reasoning_content')
      - ' to=commentary<|message|>...<|eom|>'      -> user-visible intermediate content
      - ' to=user<|message|>...<|eot|>'            -> final user-visible content (recipient may also be omitted)
      - ' to=<tool><|message|><atem:function_calls>...</atem:function_calls><|eom|>/<|eot|>' -> tool call(s)
    Subsequent messages within the same turn begin with '<|start|>assistant to=...<|message|>'."""

    START, MSG, EOM, EOT, EOS = "<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>"
    MARKS = (START, MSG, EOM, EOT, EOS)
    WRAP_CLOSE = EOM + START + "assistant to=user" + MSG

    def __init__(self, thinking: bool, tools=None):
        self.tools = tools
        self.types = _param_types(tools)
        # Prompt ends with '<|start|>assistant', so the very first text generated is the header (' to=self' etc.)
        self.state = "header"   # header | reasoning | content | tool | between
        self.mode = "reasoning" if thinking else "content"
        self.buf = ""
        self.header = ""
        self.tool_recipient = ""
        self.tool_raw = ""
        self.content_all = ""
        self.reasoning_all = ""
        self.calls = []
        self.in_tool = False
        self.partial_call = ""
        self.clean_content = ""

    def _emit(self, out, kind, text):
        if not text:
            return
        if kind == "reasoning":
            self.reasoning_all += text
        else:
            self.content_all += text
        out.append((kind, text))

    def _parse_atem(self, raw: str, fallback_name: str) -> bool:
        found = False
        for blk in _ATEM_BLOCK_RE.finditer(raw):
            for inv in _ATEM_INVOKE_RE.finditer(blk.group(1)):
                name = inv.group(1).strip() or fallback_name
                args = {}
                for p in _ATEM_PARAM_RE.finditer(inv.group(2)):
                    pname, val = p.group(1).strip(), p.group(2)
                    if self.types.get(name, {}).get(pname) == "string":
                        args[pname] = val
                        continue
                    try:
                        args[pname] = json.loads(val)
                    except (json.JSONDecodeError, ValueError):
                        args[pname] = val
                self.calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                                   "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
                found = True
        return found

    def _recipient_from_header(self, h: str) -> str:
        s = h.strip()
        if s.startswith("assistant"):
            s = s[len("assistant"):].strip()
        if s.startswith("to="):
            return s[3:].strip()
        return s or "user"

    def _text(self, out, chunk):
        if not chunk:
            return
        if self.state == "header":
            self.header += chunk
        elif self.state == "reasoning":
            self._emit(out, "reasoning", chunk)
        elif self.state == "content":
            self._emit(out, "content", chunk)
        elif self.state == "tool":
            self.tool_raw += chunk
        elif self.state == "between":
            # Fallback if the model emits plain text without a header
            if chunk.strip() or self.content_all:
                self._emit(out, "content", chunk)

    def _close_tool(self):
        if self.tool_raw:
            if self._parse_atem(self.tool_raw, self.tool_recipient):
                self.in_tool = False
                self.tool_raw = ""
            else:
                self.partial_call = self.tool_raw
        else:
            self.in_tool = False

    def _mark(self, mark):
        if mark == self.START:
            if self.state == "tool":
                self._close_tool()
            self.state, self.header = "header", ""
        elif mark == self.MSG:
            rec = self._recipient_from_header(self.header)
            self.header = ""
            if rec == "self":
                self.state, self.mode = "reasoning", "reasoning"
            elif rec in ("user", "commentary", ""):
                self.state, self.mode = "content", "content"
            else:
                self.state, self.mode = "tool", "content"
                self.tool_recipient, self.tool_raw, self.in_tool = rec, "", True
        elif mark in (self.EOM, self.EOT, self.EOS):
            if self.state == "tool":
                self._close_tool()
            elif self.state == "reasoning":
                self.mode = "content"
            self.state = "between"

    def feed(self, text: str):
        self.buf += text
        out = []
        while self.buf:
            i = min((j for j in (self.buf.find(m) for m in self.MARKS) if j >= 0), default=-1)
            if i < 0:
                keep = max(_partial_suffix(self.buf, m) for m in self.MARKS)
                chunk, self.buf = self.buf[:len(self.buf) - keep], self.buf[len(self.buf) - keep:]
                self._text(out, chunk)
                break
            self._text(out, self.buf[:i])
            mark = next(m for m in self.MARKS if self.buf.startswith(m, i))
            self.buf = self.buf[i + len(mark):]
            self._mark(mark)
        return out

    def finish(self):
        out = []
        if self.buf:
            self._text(out, self.buf)
            self.buf = ""
        if self.state == "tool" and self.tool_raw:
            self._close_tool()
        self.clean_content = self.content_all
        content = self.content_all.strip() if self.calls else self.content_all
        return out, content, self.calls


def make_parser(template: "ChatTemplate", thinking: bool, tools=None, tok=None):
    if getattr(template, "inkling", False):
        return InklingParser(thinking, tools)
    if getattr(template, "mistral", False):
        return MistralParser(thinking, tools)
    if getattr(template, "muse", False):
        return MuseGlimmerParser(thinking, tools)
    think_end_id = tok.special.get("</think>") if tok is not None and hasattr(tok, "special") else None
    think_start_id = tok.special.get("<think>") if tok is not None and hasattr(tok, "special") else None
    dsml_id = tok.special.get(DSML) if tok is not None and hasattr(tok, "special") else None
    return OutputParser(thinking, tools, think_end_id=think_end_id, think_start_id=think_start_id, dsml_id=dsml_id)


def _partial_suffix(s: str, tag: str) -> int:
    """Length of the longest suffix of s that is a proper prefix of tag."""
    for n in range(min(len(tag) - 1, len(s)), 0, -1):
        if s.endswith(tag[:n]):
            return n
    return 0
