"""服务端纯协议解析和响应构造回归（不启动引擎或 HTTP 服务器）。"""
import unittest

from flashengine.protocol import ParsedOutput
from scripts.server.metrics import request_metrics
from scripts.server.protocol import (
    constraint_kind,
    parse_multipart_form,
    parse_response_format,
    parse_tool_choice,
    reject_tool_fields,
    resolve_enable_thinking,
)
from scripts.server.responses import (
    assistant_message,
    buffered_stream_chunks,
    needs_buffered_stream,
    openai_body,
)


class ServerProtocolTest(unittest.TestCase):
    def test_tool_choice_and_response_format_validation(self):
        tools = [{"type": "function", "function": {"name": "radar"}}]
        self.assertEqual(parse_tool_choice({}, tools), ("auto", None))
        self.assertEqual(parse_tool_choice({"tool_choice": "required"}, tools),
                         ("required", None))
        self.assertEqual(parse_tool_choice(
            {"tool_choice": {"type": "function", "function": {"name": "radar"}}}, tools),
            ("required", "radar"))
        with self.assertRaises(ValueError):
            parse_tool_choice({"tool_choice": "required"}, None)
        with self.assertRaises(ValueError):
            parse_tool_choice(
                {"tool_choice": {"type": "function", "function": {"name": "missing"}}},
                tools)
        parsed = parse_response_format({"response_format": {
            "type": "json_schema",
            "json_schema": {"name": "result", "schema": {"type": "object"}},
        }})
        self.assertEqual(parsed["name"], "result")
        with self.assertRaises(ValueError):
            parse_response_format({"response_format": {"type": "json_object"}})

    def test_constraint_and_thinking_rules(self):
        response = {"name": "result", "schema": {}}
        self.assertEqual(constraint_kind([{"type": "function"}], "required",
                                         None, enabled=True), "tool")
        self.assertEqual(constraint_kind(None, "none", response, enabled=True), "json")
        self.assertIsNone(constraint_kind(None, "none", response, enabled=False))
        self.assertFalse(resolve_enable_thinking(
            {}, {"enable_thinking": False}, True, default_thinking=None))
        with self.assertRaises(ValueError):
            resolve_enable_thinking(
                {}, {"enable_thinking": True}, True, default_thinking=None)
        self.assertIsNone(resolve_enable_thinking(
            {}, {}, False, default_thinking=None))
        with self.assertRaises(ValueError):
            reject_tool_fields({"tools": []}, "completion")

    def test_response_and_stream_payload_shapes(self):
        body = openai_body("id", "model", "chat", "ok", "stop", {"total_tokens": 1})
        self.assertEqual(body["choices"][0]["message"]["content"], "ok")
        self.assertTrue(needs_buffered_stream([{}], None))
        parsed = ParsedOutput(content="hello", tool_calls=[
            {"id": "c1", "type": "function", "function": {"name": "radar", "arguments": "{}"}}
        ])
        chunks = buffered_stream_chunks("id", "model", "chat", parsed, "tool_calls")
        self.assertEqual(chunks[0]["choices"][0]["delta"], {"role": "assistant"})
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "tool_calls")
        message = assistant_message("hello", parsed)
        self.assertEqual(message["tool_calls"][0]["id"], "c1")

    def test_request_metrics_use_one_consistent_clock(self):
        from types import SimpleNamespace
        st = SimpleNamespace(
            t_started=1.0, t_add=0.5, t_http=0.2, t_first=1.2, t_done=None,
            spec_rounds=3, spec_committed=9,
        )
        metrics = request_metrics(st, 5, now=2.0)
        self.assertAlmostEqual(metrics["prefill_ms"], 200.0)
        self.assertAlmostEqual(metrics["queue_ms"], 500.0)
        self.assertAlmostEqual(metrics["tpot_ms"], 200.0)
        self.assertAlmostEqual(metrics["tps"], 5.0)
        self.assertAlmostEqual(metrics["e2e_ms"], 1800.0)
        self.assertAlmostEqual(metrics["e"], 3.0)

    def test_multipart_preserves_binary_file(self):
        boundary = "test-boundary"
        raw = (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n"
            "asr\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
            "filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
        ).encode() + b"\x00\xff\r\n" + f"--{boundary}--\r\n".encode()
        fields, files = parse_multipart_form(
            f"multipart/form-data; boundary={boundary}", raw)
        self.assertEqual(fields["model"], "asr")
        self.assertEqual(files["file"], b"\x00\xff")


if __name__ == "__main__":
    unittest.main()
