"""HTTP 请求中的工具、结构化输出与表单字段校验；不访问引擎或服务端状态。

这些函数只读请求 JSON/表单，不访问引擎、调度器或 HTTP Handler 状态；服务入口
只负责把启动参数和解析结果传入。
"""

from email import policy as _email_policy
from email.parser import BytesParser
import select
import socket


def parse_tool_choice(body, tools):
    """解析 ``tool_choice``；返回 ``(mode, choice_name)``。"""
    raw = body.get("tool_choice")
    names = {((tool or {}).get("function") or {}).get("name")
             for tool in (tools or []) if isinstance(tool, dict)}
    if raw is None:
        return ("auto" if tools else "none"), None
    if isinstance(raw, str):
        value = raw.strip().lower()
        if value == "none":
            return "none", None
        if value == "auto":
            return "auto", None
        if value == "required":
            if not tools:
                raise ValueError("tool_choice=\"required\" 需要同时提供非空 tools")
            return "required", None
        raise ValueError(f"不支持的 tool_choice：{raw!r}（可选 auto/none/required，"
                         f"或 {{\"type\":\"function\",\"function\":{{\"name\":...}}}}）")
    if isinstance(raw, dict):
        if raw.get("type") != "function":
            raise ValueError(f"不支持的 tool_choice.type：{raw.get('type')!r}"
                             f"（只支持 function）")
        function = raw.get("function")
        if not isinstance(function, dict):
            raise ValueError("tool_choice.function 必须是对象")
        name = function.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("tool_choice.function.name 必须是非空字符串")
        if not tools:
            raise ValueError(f"tool_choice 指定了函数 {name!r}，但请求没有 tools")
        if name not in names:
            raise ValueError(f"tool_choice 指定的函数 {name!r} 不在 tools 里"
                             f"（现有：{sorted(n for n in names if n)}）")
        return "required", name
    raise ValueError("'tool_choice' 必须是字符串或 {type:function,...} 对象")


def parse_parallel_tool_calls(body):
    """校验 ``parallel_tool_calls``；它只是客户端意图，不改变约束语法。"""
    raw = body.get("parallel_tool_calls")
    if raw is None:
        return True
    if not isinstance(raw, bool):
        raise ValueError("'parallel_tool_calls' 必须是布尔值")
    return raw


def parse_response_format(body):
    """解析 ``response_format``；返回 ``{"name","schema"}`` 或 None。"""
    raw = body.get("response_format")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("'response_format' 必须是对象")
    kind = raw.get("type")
    if kind == "text":
        return None
    if kind == "json_object":
        raise ValueError(
            "暂不支持 response_format=json_object：请改用 "
            "{\"type\":\"json_schema\",\"json_schema\":{\"name\":...,\"schema\":{...}}}")
    if kind != "json_schema":
        raise ValueError(f"不支持的 response_format.type：{kind!r}"
                         f"（可选 text/json_schema）")
    definition = raw.get("json_schema")
    if not isinstance(definition, dict):
        raise ValueError("response_format.json_schema 必须是对象")
    schema = definition.get("schema")
    if not isinstance(schema, dict):
        raise ValueError("response_format.json_schema.schema 必须是 JSON 对象")
    name = definition.get("name") or "response"
    if not isinstance(name, str) or not name:
        raise ValueError("response_format.json_schema.name 必须是非空字符串")
    return {"name": name, "schema": schema}


def reject_tool_fields(body, mode):
    """工具字段只属于 chat/completions；completions 端点明确 400 而不是静默忽略。"""
    if mode == "chat":
        return
    for field in ("tools", "tool_choice", "parallel_tool_calls"):
        if body.get(field) is not None:
            raise ValueError(f"'{field}' 只支持 /v1/chat/completions")


def chat_template_kwargs(body):
    """``chat_template_kwargs`` 必须原样透传给模板；这里只做类型校验。"""
    kwargs = body.get("chat_template_kwargs")
    if kwargs is None:
        return {}
    if not isinstance(kwargs, dict):
        raise ValueError("'chat_template_kwargs' 必须是对象")
    return dict(kwargs)


def constraint_kind(tools, tool_mode, response_format, *, enabled):
    """判定要挂哪种结构化约束：``"tool"`` / ``"json"`` / None。"""
    if not enabled:
        return None
    if response_format is not None:
        if tools and tool_mode == "required":
            raise ValueError("response_format=json_schema 与 tool_choice=required "
                             "不能同时使用（两者的约束语法互斥）")
        return "json"
    if tools and tool_mode == "required":
        return "tool"
    return None


def resolve_enable_thinking(body, template_kwargs, constrained, *, default_thinking):
    """决定 ``enable_thinking``；受约束的请求必须关闭思考。"""
    explicit = None
    if "enable_thinking" in template_kwargs:
        explicit = template_kwargs["enable_thinking"]
        if not isinstance(explicit, bool):
            raise ValueError("chat_template_kwargs.enable_thinking 必须是布尔值")
    elif body.get("enable_thinking") is not None:
        value = body["enable_thinking"]
        if not isinstance(value, bool):
            raise ValueError("'enable_thinking' 必须是布尔值")
        explicit = value
    if constrained:
        if explicit is True:
            raise ValueError(
                "受约束请求（tool_choice=required / response_format=json_schema）必须关闭"
                "思考：chat_template_kwargs.enable_thinking=true 与约束解码冲突")
        return False
    return default_thinking if explicit is None else explicit


def preview(body, mode, limit=40):
    if mode == "chat":
        content = next((m.get("content") for m in reversed(body.get("messages") or [])
                        if m.get("role") == "user"), "")
    else:
        content = body.get("prompt") or ""
    if isinstance(content, list):
        content = "".join(i.get("text", "") for i in content if isinstance(i, dict))
    if not isinstance(content, str):
        return ""
    flat = " ".join(content.split())
    return flat[:limit] + ("…" if len(flat) > limit else "")


def parse_multipart_form(content_type, raw):
    """解析 multipart/form-data（只依赖标准库 email）。

    返回 ``(fields: dict[str, str], files: dict[str, bytes])``；格式错误抛 ValueError。
    """
    if not content_type:
        raise ValueError("缺少 Content-Type（需要 multipart/form-data）")
    if not content_type.lower().startswith("multipart/form-data"):
        raise ValueError("Content-Type 必须是 multipart/form-data")
    if "boundary=" not in content_type:
        raise ValueError("multipart/form-data 缺少 boundary")
    preamble = (f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n").encode("utf-8")
    message = BytesParser(policy=_email_policy.default).parsebytes(preamble + raw)
    if not message.is_multipart():
        raise ValueError("multipart body 解析失败：不是多段内容")
    fields, files = {}, {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        payload = part.get_payload(decode=True) or b""
        filename = part.get_filename()
        if name == "file" or filename is not None:
            files[name] = payload
        else:
            charset = part.get_content_charset() or "utf-8"
            try:
                fields[name] = payload.decode(charset, "replace").strip()
            except LookupError:
                fields[name] = payload.decode("utf-8", "replace").strip()
    return fields, files


def has_repetition_loop(tokens):
    values = list(tokens)
    if len(values) < 32:
        return False
    max_period = min(64, len(values) // 4)
    for period in range(1, max_period + 1):
        tail = values[-period * 4:]
        if (tail[:period] == tail[period:2 * period]
                == tail[2 * period:3 * period]
                == tail[3 * period:]):
            return True
    return False


def apply_stop(text, stop):
    if not stop:
        return text, False
    p = -1
    for s in stop:
        q = text.find(s)
        if q != -1 and (p == -1 or q < p):
            p = q
    return (text[:p], True) if p != -1 else (text, False)


def client_closed(connection):
    readable, _, _ = select.select([connection], [], [], 0)
    return bool(readable and connection.recv(1, socket.MSG_PEEK) == b"")
