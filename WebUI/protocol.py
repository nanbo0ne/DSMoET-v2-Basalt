"""Local-only OpenAI chat/text adapter for the *original* V4 Flash Preview."""

import copy, hashlib, json, math, re, sys, uuid
from pathlib import Path
import encoding_dsv4 as enc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROFILE = ROOT / "Fidelity"
MODEL = "deepseek-v4-flash-preview"
ALIASES = {MODEL: "none", **{MODEL + "-" + q: q for q in ("none", "high", "max")}}
VERSION = "2.0.0"
MAX_CONTEXT = 204800
VOCAB = 129280
BOS, EOS = 0, 1
TEMPLATE_SHA = "bdbd57c132a1b3725042323d02b98b9d1df28e5f388f134399555d041f5055e0"
TOKENIZER_SHA = "8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf"
TC = "\n\n<｜DSML｜tool_calls>"
END_THINK = enc.thinking_end_token


class Invalid(ValueError):
    def __init__(self, msg, status=400, code="invalid_request"):
        super().__init__(msg)
        self.status = status
        self.code = code


def validate_context(ctx):
    if type(ctx) is not int or not 2048 <= ctx <= MAX_CONTEXT or ctx % 128:
        raise Invalid("上下文须为 2,048 至 204,800 之间的 128 倍数。")
    return ctx


def tokenizer():
    if hashlib.sha256((HERE / "encoding_dsv4.py").read_bytes()).hexdigest() != TEMPLATE_SHA:
        raise RuntimeError("首发对话模板的指纹与安装版本不一致。")
    from tokenizers import Tokenizer

    sys.path.insert(0, str(ROOT / "engine" / "tools"))
    sys.path.insert(0, str(PROFILE))
    from format_v2 import inspect_pack, model_path

    f = inspect_pack(model_path())
    data = f.read("preview/tokenizer.json")
    if hashlib.sha256(data).hexdigest() != TOKENIZER_SHA:
        raise RuntimeError("分词器校验失败。")
    tok = Tokenizer.from_str(data.decode())
    if tok.encode(enc.bos_token + enc.eos_token).ids != [0, 1]:
        raise RuntimeError("首发分词器标记不匹配。")
    return tok


def number(obj, k, default, lo, hi, integer=False):
    v = obj.get(k)
    if v is None:
        return default
    if (
        type(v) not in (int, float)
        or (integer and type(v) != int)
        or not lo <= v <= hi
        or not math.isfinite(v)
    ):
        raise Invalid(f"{k} 必须是 {lo} 至 {hi} 范围的" + ("整数。" if integer else "数值。"))
    return v


def boolean(obj, k, default=False):
    v = obj.get(k, default)
    if type(v) != bool:
        raise Invalid(k + " 须为布尔值。")
    return v


def content(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(
        isinstance(x, dict)
        and x.get("type") in ("text", "input_text", "output_text")
        and isinstance(x.get("text"), str)
        for x in value
    ):
        return "\n".join(x["text"] for x in value)
    raise Invalid("首发 Preview 仅接收文本。请使用字符串或 text 内容块，暂不支持图片和音频。")


def tool_name(value):
    return isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_.:-]{1,128}", value)


def chat_text(body, effort):
    raw = body.get("messages")
    if not isinstance(raw, list) or not raw or len(raw) > 4096:
        raise Invalid("messages 需要 1 至 4096 条消息。")
    msgs = []
    for m in raw:
        if not isinstance(m, dict) or m.get("role") not in (
            "system",
            "developer",
            "user",
            "assistant",
            "tool",
        ):
            raise Invalid("不支持的消息角色。")
        role = m["role"]
        msg = dict(role=role, content=content(m.get("content") if m.get("content") is not None else ""))
        if role == "assistant":
            if m.get("reasoning_content") is not None:
                msg["reasoning_content"] = content(m["reasoning_content"])
            if m.get("tool_calls"):
                calls = m["tool_calls"]
                if not isinstance(calls, list):
                    raise Invalid("tool_calls 格式无效。")
                msg["tool_calls"] = []
                for tc in calls:
                    fn = tc.get("function") if isinstance(tc, dict) else None
                    if not isinstance(fn, dict) or not tool_name(fn.get("name")):
                        raise Invalid("工具调用缺少 function.name。")
                    args = fn.get("arguments", "{}")
                    try:
                        parsed = json.loads(args) if isinstance(args, str) else args
                    except (ValueError, TypeError):
                        raise Invalid("工具调用 arguments 需要合法 JSON。")
                    if not isinstance(parsed, dict):
                        raise Invalid("工具参数需要 JSON 对象。")
                    msg["tool_calls"].append(
                        dict(
                            type="function",
                            id=str(tc.get("id", "")),
                            function=dict(
                                name=fn["name"], arguments=json.dumps(parsed, ensure_ascii=False)
                            ),
                        )
                    )
        if role == "tool":
            msg["tool_call_id"] = str(m.get("tool_call_id", ""))
        msgs.append(msg)
    if msgs[-1]["role"] not in ("user", "developer", "tool"):
        raise Invalid("最后一条消息需要是 user、developer 或 tool。")
    tools = body.get("tools") or []
    choice = body.get("tool_choice")
    if choice not in (None, "auto", "none"):
        raise Invalid("工具选择支持 auto 和 none，不能强制调用。")
    if choice == "none":
        tools = []
    if not isinstance(tools, list) or len(tools) > 256:
        raise Invalid("tools 需要函数工具列表。")
    names = []
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) and t.get("type") == "function" else None
        if (
            not isinstance(fn, dict)
            or not tool_name(fn.get("name"))
            or not isinstance(fn.get("parameters", {}), dict)
        ):
            raise Invalid("仅支持带有合法名称和参数对象的 function 工具。")
        names.append(fn["name"])
    if tools:
        if msgs[0]["role"] != "system":
            msgs.insert(0, dict(role="system", content=""))
        msgs[0]["tools"] = copy.deepcopy(tools)
    try:
        prompt = enc.encode_messages(
            msgs,
            thinking_mode="chat" if effort == "none" else "thinking",
            reasoning_effort=None if effort == "none" else effort,
        )
    except (
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        AssertionError,
        NotImplementedError,
        AttributeError,
    ):
        raise Invalid("无法用首发模板组合这组消息。请检查工具、参数与对话顺序。")
    return prompt, names


def prepare(body, tok, ctx, chat=True, estimate=False):
    if not isinstance(body, dict):
        raise Invalid("请求体需要 JSON 对象。")
    model = body.get("model") or MODEL
    if not isinstance(model, str) or model not in ALIASES:
        raise Invalid("找不到该模型。请使用 " + MODEL + "。", 404, "model_not_found")
    if body.get("n", 1) != 1 or body.get("best_of", 1) != 1:
        raise Invalid("一次只生成一条回答，n 需为 1。")
    if body.get("logprobs") or body.get("logit_bias") or body.get("echo") or body.get("suffix"):
        raise Invalid("当前不支持 logprobs、logit_bias、echo 或 suffix。")
    fmt = body.get("response_format") or {}
    if not isinstance(fmt, dict) or fmt.get("type", "text") != "text" or body.get("grammar"):
        raise Invalid("当前引擎只提供文本生成，暂不支持强制 JSON、语法或结构化输出。")
    stream = boolean(body, "stream")
    opts = body.get("stream_options") or {}
    if not isinstance(opts, dict):
        raise Invalid("stream_options 需要 JSON 对象。")
    incl = boolean(opts, "include_usage")
    stops = body.get("stop") or []
    if isinstance(stops, str):
        stops = [stops]
    if (
        not isinstance(stops, list)
        or len(stops) > 16
        or any(not isinstance(s, str) or not 0 < len(s) <= 512 for s in stops)
    ):
        raise Invalid("stop 须为非空文本或不超过 16 项的文本列表，每项最多 512 字符。")
    # A suffix is an explicit per-model setting, even when the client injects defaults.
    effort = ALIASES[model]
    if model == MODEL:
        effort = body.get("reasoning_effort") or effort
        thinking = body.get("thinking")
        if thinking is not None:
            if not isinstance(thinking, dict) or thinking.get("type") not in ("enabled", "disabled"):
                raise Invalid("thinking.type 应为 enabled 或 disabled。")
            effort = "none" if thinking["type"] == "disabled" else ("high" if effort == "none" else effort)
        if effort not in ("none", "high", "max"):
            raise Invalid("首发 Preview 模板支持 none、high 和 max。")
    names = []
    if chat:
        text, names = chat_text(body, effort)
        ids = tok.encode(text).ids
    else:
        if effort != "none" or body.get("tools"):
            raise Invalid("纯文本补全没有思考档或工具，请使用 chat/completions。")
        raw = body.get("prompt")
        if isinstance(raw, str):
            ids = tok.encode(raw).ids
            if not ids or ids[0] != BOS:
                ids.insert(0, BOS)
        elif isinstance(raw, list) and raw and all(type(x) == int and 0 <= x < VOCAB for x in raw):
            ids = raw
        else:
            raise Invalid("prompt 需要文本或一组有效 token ID。")
    if not ids or min(ids) < 0 or max(ids) >= VOCAB:
        raise Invalid("分词结果无效。")
    if not estimate and len(ids) >= ctx:
        raise Invalid(
            f"输入含模板共 {len(ids):,} token，当前上下文 {ctx:,}。请缩短输入或新建对话。",
            400,
            "context_length_exceeded",
        )
    cap = number(body, "max_completion_tokens", None, 1, 2**31 - 1, True)
    classic = number(body, "max_tokens", None, 1, 2**31 - 1, True)
    if cap and classic and cap != classic:
        raise Invalid("请只设置一种输出长度。")
    return dict(
        ids=ids,
        model=model,
        chat=chat,
        effort=effort,
        tools=names,
        stream=stream,
        include_usage=incl,
        stop=stops,
        limit=min(cap or classic or ctx, ctx - len(ids)),
        cache=boolean(body, "cache_prompt", True),
        temperature=number(body, "temperature", 1, 0, 2),
        top_p=number(body, "top_p", 1, 0, 1),
        top_k=number(body, "top_k", 0, 0, VOCAB, True),
        min_p=number(body, "min_p", 0, 0, 1),
        repeat_penalty=number(body, "repeat_penalty", 1, 0.1, 3),
        frequency_penalty=number(body, "frequency_penalty", 0, -2, 2),
        presence_penalty=number(body, "presence_penalty", 0, -2, 2),
        seed=number(body, "seed", None, -(2**63), 2**64 - 1, True),
    )


class Output:
    """Hold the shortest necessary suffix across tokens, UTF-8 pieces and stop boundaries."""

    def __init__(self, cfg):
        self.thinking = cfg["chat"] and cfg["effort"] != "none"
        self.names = cfg["tools"]
        self.stops = cfg["stop"]
        self.pending = ""
        self.tools = ""
        self.stopped = False

    def feed(self, part, final=False):
        if self.stopped:
            return []
        if self.tools:
            self.tools += part
            return []
        self.pending += part
        out = []
        while self.pending:
            keys = self.stops + ([END_THINK] if self.thinking else ([TC] if self.names else []))
            kind = "reasoning_content" if self.thinking else "content"
            hits = [(self.pending.find(s), i, s) for i, s in enumerate(keys) if s in self.pending]
            if hits:
                idx, order, key = min(hits)
                if idx:
                    out.append((kind, self.pending[:idx]))
                self.pending = self.pending[idx + len(key) :]
                if order < len(self.stops):
                    self.stopped = True
                    self.pending = ""
                elif key == END_THINK:
                    self.thinking = False
                else:
                    self.tools = key + self.pending
                    self.pending = ""
                continue
            keep = 0
            if not final:
                for s in keys:
                    for n in range(min(len(s) - 1, len(self.pending)), keep, -1):
                        if self.pending.endswith(s[:n]):
                            keep = n
                            break
            if len(self.pending) > keep:
                out.append((kind, self.pending[: len(self.pending) - keep]))
                self.pending = self.pending[len(self.pending) - keep :]
            break
        return out

    def finish(self, reason):
        out = self.feed("", True)
        if self.tools:
            try:
                if reason != "stop":
                    raise ValueError()
                calls = enc.parse_message_from_completion_text(self.tools + enc.eos_token, "chat")[
                    "tool_calls"
                ]
                if not calls or any(x["function"]["name"] not in self.names for x in calls):
                    raise ValueError()
                for c in calls:
                    c["id"] = "call_" + uuid.uuid4().hex[:24]
                out.append(("tool_calls", calls))
                reason = "tool_calls"
            except (ValueError, TypeError, AssertionError, IndexError, KeyError, AttributeError):
                out.append(("content", self.tools))
        return out, reason
