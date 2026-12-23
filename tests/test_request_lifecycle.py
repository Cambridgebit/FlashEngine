"""请求取消统一由 Scheduler 释放队列与 KV，EngineRequests 不再穿透内部列表。"""
from collections import deque
import unittest

from flashengine.engine.requests import EngineRequests
from flashengine.engine.scheduler import Scheduler
from flashengine.engine.sequence import Sequence, SequenceStatus


class _BlockManager:
    def __init__(self):
        self.deallocated = []

    def deallocate(self, seq):
        self.deallocated.append(seq)


def _scheduler():
    scheduler = object.__new__(Scheduler)
    scheduler.waiting = deque()
    scheduler.running = deque()
    scheduler.block_manager = _BlockManager()
    scheduler.called = []
    scheduler.on_preempt = scheduler.called.append
    return scheduler


def _sequence(seq_id):
    seq = object.__new__(Sequence)
    seq.seq_id = seq_id
    seq.status = SequenceStatus.RUNNING
    seq.block_table = [1]
    seq.num_cached_tokens = 8
    return seq


class RequestCancelTest(unittest.TestCase):
    def test_cancel_releases_state_and_removes_from_queue(self):
        scheduler = _scheduler()
        first, second = _sequence(1), _sequence(2)
        scheduler.waiting.append(first)
        scheduler.running.append(second)
        engine = object.__new__(EngineRequests)
        engine.scheduler = scheduler
        self.assertTrue(engine.cancel_request(first))
        self.assertEqual(scheduler.called, [first])
        self.assertEqual(scheduler.block_manager.deallocated, [first])
        self.assertFalse(scheduler.waiting)
        self.assertEqual(list(scheduler.running), [second])
        self.assertEqual(first.status, SequenceStatus.FINISHED)
        self.assertEqual(first.finish_reason, "cancelled")
        self.assertFalse(engine.cancel_request(99))
        self.assertEqual(scheduler.block_manager.deallocated, [first])


if __name__ == "__main__":
    unittest.main()
