"""CPU regression: stop/client-disconnect cancel must not block on engine_lock (310P board).

复现业务日志问题：HTTP 线程命中 stop 字符串时，驱动线程正持 engine_lock 在
engine.step() 里执行整轮 NPU 前向。旧 _cancel_http() 直接抢 engine_lock，等待者
被饿到序列自然跑完 EOS，stop 之后的续写全部白算（实测占总 decode 33.6%）。
"""

import importlib
import threading
import time
import unittest
from types import SimpleNamespace

srv = importlib.import_module("scripts.openai_server")


class _FakeEngine:
    def __init__(self):
        self.cancelled = []

    def cancel_request(self, seq):
        self.cancelled.append(seq)
        return True


class _LockHolder(threading.Thread):
    """模拟 engine.step() 长时间持有 engine_lock。"""

    def __init__(self, hold):
        super().__init__(daemon=True)
        self.hold = hold
        self.entered = threading.Event()
        self.release = threading.Event()

    def run(self):
        with srv.engine_lock:
            self.entered.set()
            self.release.wait(self.hold)


class _FakeIncrementalText:
    _TABLE = {1: "Action: foo", 2: "\n\nObservation:", 3: " trailing"}

    def __init__(self, tokenizer, *, strip=(), skip_special=True):
        self._tok = tokenizer

    def feed(self, ids):
        return "".join(_FakeIncrementalText._TABLE[int(i)] for i in ids)


class _FakeStopStream:
    def __init__(self, stops=()):
        self.stops = tuple(s for s in (stops or ()) if s)

    def feed(self, text, final=False):
        hits = [i for s in self.stops if (i := text.find(s)) >= 0]
        if hits:
            return text[:min(hits)], True
        return text, False


class ServerCancelAsyncTest(unittest.TestCase):
    def setUp(self):
        self._old_engine = srv.engine
        self._old_tokenizer = srv._tokenizer
        self._old_active = srv._active
        self._old_wakeup = srv._wakeup
        self._old_strip = srv._strip_special_texts

    def tearDown(self):
        srv.engine = self._old_engine
        srv._tokenizer = self._old_tokenizer
        srv._active = self._old_active
        srv._wakeup = self._old_wakeup
        srv._strip_special_texts = self._old_strip

    def test_cancel_http_does_not_wait_for_engine_lock(self):
        holder = _LockHolder(0.6)
        holder.start()
        self.assertTrue(holder.entered.wait(1.0))
        try:
            st = srv._Request(SimpleNamespace(num_prompt_tokens=1), 16, "t1")
            done = threading.Event()
            threading.Thread(
                target=lambda: (srv._cancel_http(st), done.set()), daemon=True
            ).start()
            self.assertTrue(done.wait(0.2), "_cancel_http must not block on engine_lock")
            self.assertTrue(st.cancel_requested)
            self.assertTrue(st.finished)
            self.assertTrue(st.event.is_set())
        finally:
            holder.release.set()
            holder.join(2.0)

    def test_reap_cancelled_locked_cancels_seq_and_drops_active(self):
        seq1, seq2 = SimpleNamespace(num_prompt_tokens=1), SimpleNamespace(num_prompt_tokens=1)
        st1 = srv._Request(seq1, 16, "t1")
        st2 = srv._Request(seq2, 16, "t2")
        st1.cancel_requested = True
        srv._active = {1: st1, 2: st2}
        fake = _FakeEngine()
        srv.engine = fake
        with srv.engine_lock:
            srv._reap_cancelled_locked()
        self.assertEqual(fake.cancelled, [seq1])
        self.assertNotIn(1, srv._active)
        self.assertIs(srv._active.get(2), st2)
        self.assertIsNotNone(st1.t_done)
        self.assertTrue(st1.event.is_set())
        self.assertFalse(st2.event.is_set())

    def test_run_llm_stop_hit_returns_while_engine_lock_held(self):
        import flashengine.streaming as streaming
        old_inc, old_stop = streaming.IncrementalText, streaming.StopStream
        streaming.IncrementalText, streaming.StopStream = _FakeIncrementalText, _FakeStopStream
        try:
            srv.engine = SimpleNamespace(config=SimpleNamespace(enable_constraints=False))
            srv._tokenizer = object()
            srv._strip_special_texts = ()
            srv._active = {}
            srv._wakeup = threading.Event()
            st = srv._Request(SimpleNamespace(num_prompt_tokens=1), 16, "t3")
            st.tokens.extend([1, 2])
            st.event.set()

            holder = _LockHolder(0.8)
            holder.start()
            self.assertTrue(holder.entered.wait(1.0))
            out, result = [], {}

            def run():
                result["value"] = srv._run_llm(st, ["Observation"], out.append)

            worker = threading.Thread(target=run, daemon=True)
            t0 = time.perf_counter()
            worker.start()
            worker.join(0.25)
            elapsed = time.perf_counter() - t0
            try:
                self.assertFalse(worker.is_alive(),
                                 f"_run_llm blocked on engine_lock >0.25s (elapsed {elapsed:.3f}s)")
                text, reason, ct = result["value"]
                self.assertEqual(text, "Action: foo\n\n")
                self.assertEqual(reason, "stop")
                self.assertEqual(ct, 2)
                self.assertEqual("".join(out), "Action: foo\n\n")
                self.assertTrue(st.cancel_requested)
                self.assertTrue(st.finished)
            finally:
                holder.release.set()
                holder.join(2.0)
        finally:
            streaming.IncrementalText, streaming.StopStream = old_inc, old_stop


if __name__ == "__main__":
    unittest.main()
