"""OpenAI Responses API (POST /v1/responses) on top of the chat path.

A request is translated into a chat-completions body (messages, tools, reasoning effort) that the server's own
chat_prompt() and run() take; their result (content, reasoning, tool calls) comes back as Responses output items,
whole or as the API's typed stream events. Nothing here touches the engine.

Mapping:
  instructions                          -> a leading system message (not carried over by previous_response_id)
  message items (user/system/developer)  -> chat messages; input_text and input_image parts
  assistant message / reasoning /
  function_call items in a row          -> one assistant message (content, reasoning_content, tool_calls)
  function_call_output                  -> a tool message (text, or parts with images)
  tools: function                       -> chat function tools
         namespace (Codex's groups)     -> each inner function as "<namespace>.<name>"; the call goes back with
                                           its own name and a `namespace` field
         custom (freeform text input)   -> a function taking {"input": string}; the call goes back as a
                                           custom_tool_call
         local_shell                    -> a function taking {"command": [...]}; back as a local_shell_call
         hosted tools (web_search, ...) -> left out: this server has none of them
  reasoning.effort                      -> reasoning_effort ("none" turns thinking off)
  max_output_tokens                     -> max_tokens

previous_response_id needs the earlier response kept: ResponseStore holds the translated conversation of each
stored response (store defaults to true), bounded by count and size. Clients that send the whole conversation
each turn (Codex sends store: false) never need it.

Reasoning goes out as reasoning items with the raw text in `content` (reasoning_text parts) and an empty
`summary`: it is the model's own thinking, not a summary. When the request includes "reasoning.encrypted_content",
the same text also goes in `encrypted_content` (prefixed, base64; not encrypted), so clients that send back only
that field still give the model its reasoning on the next turn.
"""
from __future__ import annotations

import base64
import collections
import json
import threading
import time
import uuid

ENC_PREFIX = "bnk1:"
HOSTED = {"web_search", "web_search_preview", "file_search", "code_interpreter", "computer_use_preview",
          "computer_use", "image_generation", "mcp", "tool_search"}


class RequestError(ValueError):
    def __init__(self, msg: str, param: str | None = None, code: int = 400):
        super().__init__(msg)
        self.msg, self.param, self.code = msg, param, code

    def payload(self) -> dict:
        return {"error": {"message": self.msg, "type": "invalid_request_error", "param": self.param, "code": None}}


def _hex() -> str:
    return uuid.uuid4().hex[:24]


def _enc(text: str) -> str:
    return ENC_PREFIX + base64.b64encode(text.encode()).decode()


def _dec(s) -> str:
    if isinstance(s, str) and s.startswith(ENC_PREFIX):
        try:
            return base64.b64decode(s[len(ENC_PREFIX):]).decode()
        except (ValueError, UnicodeDecodeError):
            return ""
    return ""   # another server's encrypted reasoning: nothing this model can read


# ------------------------------------------------------------------------------------------- tools
class Tools:
    """The request's tools as chat function tools, and how each call goes back."""

    def __init__(self, tools, tool_choice):
        self.chat: list[dict] = []
        self.kind: dict[str, tuple] = {}   # flat name -> ("function", name, namespace) | ("custom", name) | ("local_shell",)
        if tool_choice == "none":
            tools = []
        for i, t in enumerate(tools or []):
            if not isinstance(t, dict):
                raise RequestError("each tool must be an object", f"tools[{i}]")
            ty = t.get("type")
            if ty == "function":
                self._function(t, None, i)
            elif ty == "namespace":
                for j, f in enumerate(t.get("tools") or []):
                    if isinstance(f, dict) and f.get("type", "function") == "function":
                        self._function(f, t.get("name"), f"{i}].tools[{j}")
            elif ty == "custom":
                name = t.get("name")
                if not name:
                    raise RequestError("a custom tool needs a name", f"tools[{i}].name")
                desc = t.get("description") or ""
                fmt = t.get("format") or {}
                if fmt.get("type") == "grammar" and fmt.get("definition"):
                    desc += (f"\n\nThe input is free text (not JSON) following this {fmt.get('syntax', '')} grammar:\n"
                             f"{fmt['definition']}")
                self.chat.append({"type": "function", "function": {
                    "name": name, "description": desc.strip(),
                    "parameters": {"type": "object", "properties": {"input": {
                        "type": "string", "description": "the tool's whole input, as raw text"}}, "required": ["input"]}}})
                self.kind[name] = ("custom", name)
            elif ty == "local_shell":
                self.chat.append({"type": "function", "function": {
                    "name": "local_shell", "description": "Runs a command on the user's machine and returns its output.",
                    "parameters": {"type": "object", "properties": {
                        "command": {"type": "array", "items": {"type": "string"}, "description": "argv, e.g. [\"bash\", \"-lc\", \"ls\"]"},
                        "workdir": {"type": "string"}, "timeout_ms": {"type": "integer"}}, "required": ["command"]}}})
                self.kind["local_shell"] = ("local_shell",)
            elif ty in HOSTED:
                continue   # a hosted tool this server does not have: the model never sees it
            else:
                raise RequestError(f"unsupported tool type {ty!r}", f"tools[{i}].type")

    def _function(self, t, ns, where):
        name = t.get("name")
        if not name:
            raise RequestError("a function tool needs a name", f"tools[{where}].name")
        flat = f"{ns}.{name}" if ns else name
        fn = {"name": flat, "parameters": t.get("parameters") or {"type": "object", "properties": {}}}
        if t.get("description"):
            fn["description"] = t["description"]
        self.chat.append({"type": "function", "function": fn})
        self.kind[flat] = ("function", name, ns)

    def output_item(self, call: dict) -> dict:
        """A parsed chat tool call as its Responses output item."""
        flat = call["function"]["name"]
        args = call["function"]["arguments"]
        kind = self.kind.get(flat, ("function", flat, None))
        if kind[0] == "custom":
            try:
                a = json.loads(args)
            except (json.JSONDecodeError, TypeError):
                a = args
            if isinstance(a, dict):
                inp = a["input"] if isinstance(a.get("input"), str) else (
                    next(iter(a.values())) if len(a) == 1 and isinstance(next(iter(a.values())), str) else json.dumps(a))
            else:
                inp = a if isinstance(a, str) else json.dumps(a)
            return {"type": "custom_tool_call", "id": "ctc_" + _hex(), "call_id": call["id"], "name": kind[1],
                    "input": inp, "status": "completed"}
        if kind[0] == "local_shell":
            try:
                a = json.loads(args)
            except (json.JSONDecodeError, TypeError):
                a = {}
            cmd = a.get("command") if isinstance(a, dict) else None
            if isinstance(cmd, str):
                cmd = ["bash", "-lc", cmd]
            action = {"type": "exec", "command": cmd or [], "env": {}}
            if isinstance(a, dict) and a.get("workdir"):
                action["working_directory"] = a["workdir"]
            if isinstance(a, dict) and isinstance(a.get("timeout_ms"), int):
                action["timeout_ms"] = a["timeout_ms"]
            return {"type": "local_shell_call", "id": "lsh_" + _hex(), "call_id": call["id"], "status": "completed",
                    "action": action}
        item = {"type": "function_call", "id": "fc_" + _hex(), "call_id": call["id"], "name": kind[1],
                "arguments": args, "status": "completed"}
        if kind[2]:
            item["namespace"] = kind[2]
        return item


# ------------------------------------------------------------------------------------------- input
def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    out = []
    for p in content or []:
        if isinstance(p, dict) and p.get("type") in ("input_text", "output_text", "text", "refusal", "summary_text",
                                                      "reasoning_text"):
            out.append(p.get("text") or p.get("refusal") or "")
    return "".join(out) if all(isinstance(p, dict) and p.get("type") in ("output_text", "reasoning_text", "summary_text")
                               for p in content or []) else "\n".join(out)


def _parts(content, where: str):
    """Message content as chat content: a string, or text and image_url parts when there are images."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise RequestError("content must be a string or a list of parts", where)
    parts = []
    for k, p in enumerate(content):
        if not isinstance(p, dict):
            raise RequestError("each content part must be an object", f"{where}[{k}]")
        ty = p.get("type")
        if ty in ("input_text", "output_text", "text"):
            parts.append({"type": "text", "text": p.get("text") or ""})
        elif ty == "refusal":
            parts.append({"type": "text", "text": p.get("refusal") or ""})
        elif ty == "input_image":
            url = p.get("image_url")
            if isinstance(url, dict):
                url = url.get("url")
            if not url:
                raise RequestError("input_image needs an image_url (file_id is not supported)", f"{where}[{k}]")
            parts.append({"type": "image_url", "image_url": {"url": url}})
        elif ty == "input_file":
            raise RequestError("input_file is not supported: send the file's text as input_text", f"{where}[{k}]")
        else:
            raise RequestError(f"unsupported content part {ty!r}", f"{where}[{k}].type")
    if any(p["type"] != "text" for p in parts):
        return parts
    return "\n".join(p["text"] for p in parts)


def _output(o, where: str):
    """A tool call's output: a string, or parts (images from a screenshot tool) kept as a list."""
    if o is None:
        return ""
    if isinstance(o, str):
        return o
    if isinstance(o, list):
        return _parts(o, where)
    return json.dumps(o, ensure_ascii=False)


def to_messages(items, flat_name) -> list[dict]:
    """Responses input items as chat messages. `flat_name(name, namespace)` names a past call as the tools do."""
    msgs: list[dict] = []
    cur = None   # the assistant message being assembled from consecutive assistant-side items

    def assistant():
        nonlocal cur
        if cur is None:
            cur = {"role": "assistant", "content": ""}
            msgs.append(cur)
        return cur

    def add_call(call_id, name, arguments):
        a = assistant()
        a.setdefault("tool_calls", []).append({"id": call_id or "call_" + _hex(), "type": "function",
                                               "function": {"name": name, "arguments": arguments}})

    for i, it in enumerate(items):
        where = f"input[{i}]"
        if not isinstance(it, dict):
            raise RequestError("each input item must be an object", where)
        ty = it.get("type") or ("message" if "role" in it else None)
        if ty == "message":
            role = it.get("role")
            if role == "assistant":
                a = assistant()
                if a.get("tool_calls"):   # text after the calls: a new assistant turn
                    cur = None
                    a = assistant()
                a["content"] += _text_of(it.get("content"))
                continue
            if role not in ("user", "system", "developer"):
                raise RequestError(f"unsupported role {role!r}", f"{where}.role")
            cur = None
            msgs.append({"role": role, "content": _parts(it.get("content"), f"{where}.content")})
        elif ty == "reasoning":
            text = _text_of(it.get("content")) if it.get("content") else ""
            if not text:
                text = _dec(it.get("encrypted_content"))
            if not text and it.get("summary"):
                text = "\n\n".join(s.get("text", "") for s in it["summary"] if isinstance(s, dict))
            a = assistant()
            if a.get("tool_calls") or a["content"]:   # reasoning after an answer starts the next assistant turn
                cur = None
                a = assistant()
            if text:
                a["reasoning_content"] = (a.get("reasoning_content", "") + "\n\n" + text).strip()
        elif ty == "function_call":
            add_call(it.get("call_id"), flat_name(it.get("name"), it.get("namespace")), it.get("arguments") or "{}")
        elif ty == "custom_tool_call":
            add_call(it.get("call_id"), it.get("name"), json.dumps({"input": it.get("input") or ""}, ensure_ascii=False))
        elif ty == "local_shell_call":
            act = it.get("action") or {}
            args = {"command": act.get("command") or []}
            if act.get("working_directory"):
                args["workdir"] = act["working_directory"]
            if act.get("timeout_ms"):
                args["timeout_ms"] = act["timeout_ms"]
            add_call(it.get("call_id"), "local_shell", json.dumps(args, ensure_ascii=False))
        elif ty in ("function_call_output", "custom_tool_call_output", "local_shell_call_output"):
            cur = None
            msgs.append({"role": "tool", "tool_call_id": it.get("call_id"),
                         "content": _output(it.get("output"), f"{where}.output")})
        elif ty == "item_reference":
            raise RequestError("item_reference is not supported: send the item itself", where)
        elif ty in ("web_search_call", "file_search_call", "image_generation_call", "code_interpreter_call",
                    "compaction", "compaction_summary", "mcp_list_tools"):
            continue   # hosted-tool records and server-side compaction markers: nothing for this model
        else:
            raise RequestError(f"unsupported input item type {ty!r}", f"{where}.type")
    for m in msgs:   # an assistant message that is only calls has no text
        if m["role"] == "assistant" and not m["content"] and m.get("tool_calls"):
            m["content"] = None
    return msgs


class Translated:
    def __init__(self, chat: dict, history: list[dict], tools: Tools, max_tokens: int | None):
        self.chat, self.history, self.tools, self.max_tokens = chat, history, tools, max_tokens


def translate(body: dict, previous: list[dict] | None = None) -> Translated:
    """A Responses request as a chat-completions body. `previous`: the stored conversation of
    previous_response_id (chat messages, without the earlier instructions)."""
    for k in ("background",):
        if body.get(k):
            raise RequestError(f"{k} is not supported", k)
    if body.get("conversation"):
        raise RequestError("conversation is not supported: use previous_response_id or send the whole input",
                           "conversation")
    tools = Tools(body.get("tools"), body.get("tool_choice"))

    def flat_name(name, ns):
        return f"{ns}.{name}" if ns else name

    inp = body.get("input")
    if inp is None:
        inp = []
    if isinstance(inp, str):
        items = [{"type": "message", "role": "user", "content": inp}]
    elif isinstance(inp, list):
        items = inp
    else:
        raise RequestError("input must be a string or a list of items", "input")
    new = to_messages(items, flat_name)
    history = list(previous or []) + new
    if not history:
        raise RequestError("input is empty", "input")
    msgs = list(history)
    ins = body.get("instructions")
    if isinstance(ins, list):   # instructions as message items (an echo of a response's own field)
        ins = "\n".join(_text_of(m.get("content")) for m in ins if isinstance(m, dict))
    if ins:
        msgs.insert(0, {"role": "system", "content": ins})
    chat = {"messages": msgs, "tools": tools.chat or None}
    eff = (body.get("reasoning") or {}).get("effort")
    if eff:
        chat["reasoning_effort"] = eff
    for k in ("chat_template_kwargs", "enable_thinking"):   # bnk's own knobs, as on the chat endpoint
        if k in body:
            chat[k] = body[k]
    mt = body.get("max_output_tokens")
    if mt is not None and (not isinstance(mt, int) or isinstance(mt, bool) or mt < 1):
        raise RequestError("max_output_tokens must be a positive integer", "max_output_tokens")
    return Translated(chat, history, tools, mt)


# ------------------------------------------------------------------------------------------- output
class Builder:
    """Builds one response: whole (finish() only) or streamed (start(), piece() per decoded piece, finish()).
    `send(event_dict)` writes one stream event; the sequence numbers are added here."""

    def __init__(self, body: dict, model: str, tools: Tools, send=None):
        self.body, self.model, self.tools, self.send = body, model, tools, send
        self.id = "resp_" + uuid.uuid4().hex
        self.created = int(time.time())
        self.seq = 0
        self.items: list[dict] = []
        self.open = None   # (kind, item) being streamed
        self.enc = "reasoning.encrypted_content" in (body.get("include") or [])

    def _ev(self, ty: str, **kw):
        if self.send:
            self.send({"type": ty, "sequence_number": self.seq, **kw})
            self.seq += 1

    def response(self, status: str, usage=None, incomplete=None) -> dict:
        b = self.body
        r = {"id": self.id, "object": "response", "created_at": self.created, "status": status,
             "background": False, "error": None,
             "incomplete_details": {"reason": incomplete} if incomplete else None,
             "instructions": b.get("instructions"), "max_output_tokens": b.get("max_output_tokens"),
             "model": self.model, "output": self.items, "parallel_tool_calls": b.get("parallel_tool_calls", True),
             "previous_response_id": b.get("previous_response_id"),
             "reasoning": {"effort": (b.get("reasoning") or {}).get("effort"),
                           "summary": (b.get("reasoning") or {}).get("summary")},
             "store": b.get("store", True), "temperature": b.get("temperature"),
             "text": b.get("text") or {"format": {"type": "text"}}, "tool_choice": b.get("tool_choice", "auto"),
             "tools": b.get("tools") or [], "top_p": b.get("top_p"), "truncation": b.get("truncation", "disabled"),
             "usage": usage, "user": b.get("user"), "metadata": b.get("metadata") or {}}
        return r

    def start(self):
        self._ev("response.created", response=self.response("in_progress"))
        self._ev("response.in_progress", response=self.response("in_progress"))

    # -- streamed items
    def _open(self, kind: str):
        idx = len(self.items)
        if kind == "reasoning":
            item = {"type": "reasoning", "id": "rs_" + _hex(), "summary": [], "content": []}
            part = {"type": "reasoning_text", "text": ""}
        else:
            item = {"type": "message", "id": "msg_" + _hex(), "status": "in_progress", "role": "assistant",
                    "content": []}
            part = {"type": "output_text", "text": "", "annotations": [], "logprobs": []}
        self.items.append(item)
        self._ev("response.output_item.added", output_index=idx, item=json.loads(json.dumps(item)))
        self._ev("response.content_part.added", item_id=item["id"], output_index=idx, content_index=0, part=part)
        item["content"].append(part)
        self.open = (kind, item, idx)

    def _close(self, final: str | None = None):
        if not self.open:
            return
        kind, item, idx = self.open
        part = item["content"][0]
        if final is not None:
            part["text"] = final
        if kind == "reasoning":
            self._ev("response.reasoning_text.done", item_id=item["id"], output_index=idx, content_index=0,
                     text=part["text"])
            if self.enc:
                item["encrypted_content"] = _enc(part["text"])
        else:
            self._ev("response.output_text.done", item_id=item["id"], output_index=idx, content_index=0,
                     text=part["text"], logprobs=[])
            item["status"] = "completed"
        self._ev("response.content_part.done", item_id=item["id"], output_index=idx, content_index=0, part=part)
        self._ev("response.output_item.done", output_index=idx, item=item)
        self.open = None

    def piece(self, kind: str, txt: str):
        if not txt:
            return
        kind = "reasoning" if kind == "reasoning" else "content"
        if not self.open or self.open[0] != kind:
            self._close()
            self._open(kind)
        _, item, idx = self.open
        item["content"][0]["text"] += txt
        ty = "response.reasoning_text.delta" if kind == "reasoning" else "response.output_text.delta"
        extra = {} if kind == "reasoning" else {"logprobs": []}
        self._ev(ty, item_id=item["id"], output_index=idx, content_index=0, delta=txt, **extra)

    def finish(self, content: str, reasoning: str, calls: list, finish: str, usage: dict, cached: int | None,
               reasoning_tokens: int) -> dict:
        """The final response (and, streaming, the closing events). The texts run() returns win over what was
        streamed (a tool call's markup dropped from the content, a loop guard's cut)."""
        if self.send:
            n_reasoning = sum(it["type"] == "reasoning" for it in self.items)
            n_message = sum(it["type"] == "message" for it in self.items)
            if self.open:   # one item of its kind: run()'s final text replaces the streamed one
                kind = self.open[0]
                self._close(content if kind == "content" and n_message == 1 else
                            reasoning if kind == "reasoning" and n_reasoning == 1 else None)
            # something run() returned that never streamed: its item now
            if reasoning and not n_reasoning:
                self.piece("reasoning", reasoning)
                self._close()
            if content and not n_message:
                self.piece("content", content)
                self._close()
        else:
            if reasoning:
                it = {"type": "reasoning", "id": "rs_" + _hex(), "summary": [],
                      "content": [{"type": "reasoning_text", "text": reasoning}]}
                if self.enc:
                    it["encrypted_content"] = _enc(reasoning)
                self.items.append(it)
            if content or not calls:
                self.items.append({"type": "message", "id": "msg_" + _hex(), "status": "completed",
                                   "role": "assistant", "content": [{"type": "output_text", "text": content or "",
                                                                     "annotations": [], "logprobs": []}]})
        for c in calls:
            item = self.tools.output_item(c)
            idx = len(self.items)
            self.items.append(item)
            if self.send:
                pending = {**item, "status": "in_progress"}
                if item["type"] == "function_call":
                    pending["arguments"] = ""
                self._ev("response.output_item.added", output_index=idx, item=pending)
                if item["type"] == "function_call":
                    self._ev("response.function_call_arguments.delta", item_id=item["id"], output_index=idx,
                             delta=item["arguments"])
                    self._ev("response.function_call_arguments.done", item_id=item["id"], output_index=idx,
                             name=item["name"], arguments=item["arguments"])
                elif item["type"] == "custom_tool_call":
                    self._ev("response.custom_tool_call_input.delta", item_id=item["id"], output_index=idx,
                             delta=item["input"])
                    self._ev("response.custom_tool_call_input.done", item_id=item["id"], output_index=idx,
                             input=item["input"])
                self._ev("response.output_item.done", output_index=idx, item=item)
        u = {"input_tokens": usage["prompt_tokens"], "input_tokens_details": {"cached_tokens": int(cached or 0)},
             "output_tokens": usage["completion_tokens"],
             "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
             "total_tokens": usage["total_tokens"]}
        incomplete = "max_output_tokens" if finish == "length" else None
        resp = self.response("incomplete" if incomplete else "completed", u, incomplete)
        self._ev("response.incomplete" if incomplete else "response.completed", response=resp)
        return resp

    def failed(self, msg: str):
        r = self.response("failed")
        r["error"] = {"code": "server_error", "message": msg}
        self._ev("error", code="server_error", message=msg, param=None)
        self._ev("response.failed", response=r)


def assistant_message(content: str, reasoning: str, calls: list) -> dict:
    """The response's output as the chat message a later previous_response_id request continues from."""
    m = {"role": "assistant", "content": content if (content or not calls) else None}
    if reasoning:
        m["reasoning_content"] = reasoning
    if calls:
        m["tool_calls"] = calls
    return m


# ------------------------------------------------------------------------------------------- store
class ResponseStore:
    """Stored responses (for previous_response_id and GET/DELETE /v1/responses/{id}), least recently used
    dropped first past `max_items` or `max_bytes` (a conversation's size, counted once per response that holds
    it: a long chain stores its history in every link)."""

    def __init__(self, max_items: int = 512, max_bytes: int = 256 << 20):
        self.max_items, self.max_bytes = max_items, max_bytes
        self._d: collections.OrderedDict[str, tuple[dict, list, int]] = collections.OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def put(self, resp: dict, history: list[dict]):
        n = len(json.dumps(history, ensure_ascii=False)) + len(json.dumps(resp, ensure_ascii=False))
        with self._lock:
            if resp["id"] in self._d:
                self._bytes -= self._d.pop(resp["id"])[2]
            self._d[resp["id"]] = (resp, history, n)
            self._bytes += n
            while self._d and (len(self._d) > self.max_items or self._bytes > self.max_bytes):
                self._bytes -= self._d.popitem(last=False)[1][2]

    def get(self, rid: str):
        with self._lock:
            v = self._d.get(rid)
            if v:
                self._d.move_to_end(rid)
            return v

    def delete(self, rid: str) -> bool:
        with self._lock:
            v = self._d.pop(rid, None)
            if v:
                self._bytes -= v[2]
            return v is not None
