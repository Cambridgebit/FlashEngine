import unittest
from types import SimpleNamespace

from flashengine.config_schema import ENGINE_DEFAULTS, EngineConfigFields
from flashengine.engine.requests import EngineRequests
from flashengine.runtime import RuntimeSettings


class _Scheduler:
    def __init__(self):
        self.added = []

    def add(self, seq):
        self.added.append(seq)


class ConfigAndLifecycleTest(unittest.TestCase):
    def test_runtime_engine_defaults_match_schema(self):
        from dataclasses import fields
        settings = RuntimeSettings()
        engine_fields = {f.name for f in fields(EngineConfigFields)}
        for name, value in ENGINE_DEFAULTS.items():
            if name in type(settings).__dataclass_fields__ and name in engine_fields:
                self.assertEqual(getattr(settings, name), value, name)
        kwargs = settings.engine_kwargs()
        for name in ("max_num_seqs", "spec_num_tokens", "enable_path_constraints",
                     "enable_lora", "max_loras", "lora_modules", "device_ids"):
            self.assertIn(name, kwargs)
        self.assertEqual(kwargs["max_num_seqs"], 8)
        self.assertEqual(kwargs["spec_num_tokens"], 3)
        self.assertIs(kwargs["enable_path_constraints"], False)
        self.assertNotIn("precision", kwargs)
        self.assertNotIn("tool_protocol", kwargs)

    def test_runtime_lora_modules_mapping(self):
        settings = RuntimeSettings.from_mapping(
            {"lora_modules": [["adapter", "/tmp/adapter"]]})
        self.assertEqual(settings.lora_modules, (("adapter", "/tmp/adapter"),))
        self.assertEqual(settings.engine_kwargs()["lora_modules"],
                         (("adapter", "/tmp/adapter"),))
        with self.assertRaises(ValueError):
            RuntimeSettings.from_mapping({"lora_modules": [["only-name"]]})

    def test_roll_context_creates_tail_window_via_scheduler(self):
        engine = object.__new__(EngineRequests)
        engine.config = SimpleNamespace(max_model_len=10)
        engine.scheduler = _Scheduler()
        request = SimpleNamespace(
            token_ids=list(range(12)), temperature=0.0, top_p=1.0, top_k=0,
            ignore_eos=False, lora_id=2, prefix_cache_hit_blocks=3,
            prefill_query_tokens=7, prefill_splitfuse_used=True,
            prefill_prefix_recomputed=False, constraint_state=5,
        )
        new_seq = engine.roll_context(request, reserve=3)
        self.assertIsNotNone(new_seq)
        self.assertEqual(engine.scheduler.added, [new_seq])
        self.assertEqual(new_seq.token_ids, list(range(5, 12)))
        self.assertEqual(new_seq.max_tokens, 3)
        self.assertEqual(new_seq.lora_id, 2)
        self.assertEqual(new_seq.prefix_cache_hit_blocks, 3)
        self.assertEqual(new_seq.constraint_base_state, 5)
        self.assertEqual(new_seq.constraint_state, 5)
        self.assertEqual(new_seq.constraint_committed, 0)


if __name__ == "__main__":
    unittest.main()
