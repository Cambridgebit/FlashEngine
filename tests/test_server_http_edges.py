import io
import json
import unittest

from scripts import openai_server as srv


class _Writer:
    def __init__(self):
        self.data = b""

    def write(self, data):
        self.data += data
        return len(data)

    def flush(self):
        pass


class ServerHttpEdgesTest(unittest.TestCase):
    def test_response_format_bypasses_tool_parser(self):
        raw = '{"text <function=x>"}'
        parsed = srv._parse_result(raw, None, {"name": "r", "schema": {}})
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.content, raw)
        self.assertFalse(parsed.tool_calls)
        self.assertIsNone(srv._parse_result("hi", None, None))

    def test_reply_error_after_sse_does_not_resend_http_status(self):
        h = object.__new__(srv.Handler)
        h._sse_started = True
        h._headers_sent = True
        h.wfile = _Writer()
        events = []
        h._write_sse = events.append
        h._error = lambda *a: self.fail("_error must not run after SSE started")
        h._reply_error("boom", 500)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["error"]["type"], "server_error")
        self.assertIn(b"data: [DONE]\n\n", h.wfile.data)
        self.assertNotIn(b"500", h.wfile.data)

    def test_reply_error_after_json_headers_is_noop(self):
        h = object.__new__(srv.Handler)
        h._sse_started = False
        h._headers_sent = True
        h._error = lambda *a: self.fail("_error must not run after response headers")
        h._reply_error("late", 500)

    def test_auth_compare(self):
        old = srv._api_key
        srv._api_key = "secret"
        try:
            h = object.__new__(srv.Handler)
            h.headers = {"Authorization": "Bearer secret"}
            self.assertTrue(h._check_auth())
            h.headers = {"Authorization": "Bearer wrong"}
            self.assertFalse(h._check_auth())
            h.headers = {"Authorization": "Bearer 密钥"}
            self.assertFalse(h._check_auth())
        finally:
            srv._api_key = old

    def test_read_body_limits_and_validation(self):
        def handler(content_length, body=b""):
            h = object.__new__(srv.Handler)
            h.headers = {} if content_length is None else {"Content-Length": content_length}
            h.rfile = io.BytesIO(body)
            return h

        with self.assertRaises(ValueError):
            srv.Handler._read_body(handler(None))
        with self.assertRaises(ValueError):
            srv.Handler._read_body(handler("-1"))
        with self.assertRaises(OverflowError):
            srv.Handler._read_body(handler(str(srv._max_body_bytes + 1)))
        with self.assertRaises(ValueError):
            srv.Handler._read_body(handler("3", b"{x"))
        raw = b'{"ok": 1}'
        h = handler(str(len(raw)), raw)
        self.assertEqual(srv.Handler._read_body(h), {"ok": 1})

    def test_chat_fit_keeps_newest_message_when_it_is_large(self):
        old_ids, old_tok = srv._template_ids, srv._tokenizer

        def fake_ids(messages, **kwargs):
            text = "|".join(f"{m['role']}:{m['content']}" for m in messages)
            return [ord(c) for c in text]

        class Tok:
            @staticmethod
            def encode(text):
                return [ord(c) for c in text]

            @staticmethod
            def decode(ids, **kwargs):
                return "".join(chr(c) for c in ids)

        srv._template_ids, srv._tokenizer = fake_ids, Tok
        try:
            msgs = [
                {"role": "system", "content": "S" * 20},
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "START " + "x" * 200 + " LATEST_END"},
            ]
            full = fake_ids(msgs)
            cap = len(fake_ids(msgs[:2])) + 30
            self.assertGreater(len(full), cap)
            ids, dropped = srv._chat_prompt_ids_fit(msgs, False, cap, full_ids=full)
            self.assertLessEqual(len(ids), cap)
            self.assertGreater(dropped, 0)
            text = Tok.decode(ids)
            self.assertIn("LATEST_END", text)
        finally:
            srv._template_ids, srv._tokenizer = old_ids, old_tok


if __name__ == "__main__":
    unittest.main()
