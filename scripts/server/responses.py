"""OpenAI JSON/SSE 响应体构造：纯数据变换，不持有服务端全局状态。"""

import time


def openai_body(req_id, model, mode, content, finish_reason, usage, message=None):
    """非流式响应体；chat 的 message 由调用方按解析结果组装（含 tool_calls）。"""
    if mode == "chat":
        return {
            "id": req_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{
                "index": 0,
                "message": message or {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }],
            "usage": usage,
        }
    return {
        "id": req_id,
        "object": "text_completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "text": content,
            "finish_reason": finish_reason,
        }],
        "usage": usage,
    }


def chunk(req_id, model, mode, delta_text="", finish_reason=None, role=False,
          delta=None, tool_calls=None):
    """SSE 数据块；chat 用 delta（角色/正文/工具调用），completion 用 text。"""
    choice = {"index": 0, "finish_reason": finish_reason}
    if mode == "completion":
        choice["text"] = delta_text
    elif delta is not None:
        choice["delta"] = delta
    elif role:
        choice["delta"] = {"role": "assistant"}
    elif tool_calls is not None:
        choice["delta"] = {"tool_calls": tool_calls}
    elif delta_text:
        choice["delta"] = {"content": delta_text}
    else:
        choice["delta"] = {}
    return {
        "id": req_id,
        "object": "chat.completion.chunk" if mode == "chat" else "text_completion",
        "created": int(time.time()),
        "model": model,
        "choices": [choice],
    }


def assistant_message(content, parsed):
    """组装 OpenAI assistant message；值为 None 的字段按惯例省略。"""
    if parsed is None:
        return {"role": "assistant", "content": content}
    message = {"role": "assistant", "content": parsed.content}
    if parsed.reasoning_content:
        message["reasoning_content"] = parsed.reasoning_content
    if parsed.tool_calls:
        message["tool_calls"] = parsed.tool_calls
    return message


def needs_buffered_stream(tools, response_format):
    """有 tools / response_format 的请求需要整段协议解析后再发送。"""
    return bool(tools) or response_format is not None


def tool_call_deltas(tool_calls):
    """每个 tool_call 两条 delta：id/type/name，再给完整 arguments。"""
    deltas = []
    for index, call in enumerate(tool_calls):
        function = call.get("function") or {}
        deltas.append({"tool_calls": [{
            "index": index,
            "id": call.get("id"),
            "type": call.get("type") or "function",
            "function": {"name": function.get("name") or "", "arguments": ""},
        }]})
        deltas.append({"tool_calls": [{
            "index": index,
            "function": {"arguments": function.get("arguments") or "{}"},
        }]})
    return deltas


def split_stream_content(text, min_piece=8):
    """把缓冲好的正文按句切成若干 delta；片段太碎就并回上一段。"""
    if not text:
        return []
    pieces = []
    start = 0
    for index, char in enumerate(text):
        if char in "。！？!?\n" and index + 1 - start >= min_piece:
            pieces.append(text[start:index + 1])
            start = index + 1
    if start < len(text):
        rest = text[start:]
        if pieces and len(rest) < min_piece:
            pieces[-1] += rest
        else:
            pieces.append(rest)
    return pieces or [text]


def buffered_stream_chunks(req_id, model, mode, parsed, finish_reason):
    """缓冲后的流式序列：角色首块 → 思考段 → 正文或 tool_calls → finish 块。"""
    chunks = []
    content = parsed.content if parsed is not None else None
    if mode == "chat":
        chunks.append(chunk(req_id, model, mode, role=True))
        if parsed is not None and parsed.reasoning_content:
            chunks.append(chunk(req_id, model, mode,
                                delta={"reasoning_content": parsed.reasoning_content}))
        if parsed is not None and parsed.tool_calls:
            for delta in tool_call_deltas(parsed.tool_calls):
                chunks.append(chunk(req_id, model, mode, delta=delta))
        elif content:
            for piece in split_stream_content(content):
                chunks.append(chunk(req_id, model, mode, delta={"content": piece}))
    elif content:
        for piece in split_stream_content(content):
            chunks.append(chunk(req_id, model, mode, delta_text=piece))
    chunks.append(chunk(req_id, model, mode, finish_reason=finish_reason))
    return chunks
