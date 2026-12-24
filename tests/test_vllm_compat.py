"""Contract tests for the vLLM-compatible facade backed by FlashEngine."""

import asyncio
import json
import os
import tempfile
import time
import unittest
from typing import Optional
from unittest import mock

from vllm.config import VllmConfig
from vllm.engine.arg_utils import AsyncEngineArgs, build_flash_engine_options
from vllm.entrypoints.openai.api_server import build_async_engine_client_from_engine_args
from vllm.outputs import RequestOutput
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.usage.usage_lib import UsageContext
from vllm.v1.engine import async_llm as async_llm_module
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.metrics.loggers import StatLoggerBase, build_1_2_5_buckets
from vllm.v1.metrics.stats import IterationStats, SchedulerStats


class _FakeTokenizer:
    def decode(self, token_ids):
        return "".join(chr(ord("a") + int(token) - 1) for token in token_ids)


class _FakeSequence:
    def __init__(self, seq_id, prompt_tokens, max_tokens):
        self.seq_id = seq_id
        self.prompt_tokens = prompt_tokens
        self.max_tokens = max_tokens
        self.completion_token_ids = []
        self.is_finished = False
        self.finish_reason = ""
        self.cancelled = False
        self.last_token = None

    @property
    def num_prompt_tokens(self):
        return self.prompt_tokens

    @property
    def num_completion_tokens(self):
        return len(self.completion_token_ids)


class _FakeEngine:
    def __init__(self, tokens=(1, 2, 3), step_delay=0.0):
        self.tokenizer = _FakeTokenizer()
        self.tokens = tuple(tokens)
        self.step_delay = step_delay
        self.prompts = []
        self.samplings = []
        self.requests = {}
        self.cancelled = []
        self.closed = False
        self._next_id = 1

    def add_request(self, prompt, sampling):
        self.prompts.append(prompt)
        self.samplings.append(sampling)
        if isinstance(prompt, list):
            prompt_tokens = len(prompt)
        else:
            prompt_tokens = max(1, len(str(prompt).split()))
        seq = _FakeSequence(self._next_id, prompt_tokens, int(sampling.max_tokens))
        self._next_id += 1
        self.requests[seq.seq_id] = seq
        return seq

    def step(self):
        if self.step_delay:
            time.sleep(self.step_delay)
        for seq in list(self.requests.values()):
            if seq.is_finished or seq.cancelled:
                continue
            if len(seq.completion_token_ids) < len(self.tokens):
                token = self.tokens[len(seq.completion_token_ids)]
                seq.completion_token_ids.append(token)
                seq.last_token = token
            if len(seq.completion_token_ids) >= seq.max_tokens:
                seq.is_finished = True
                seq.finish_reason = "length"
            elif len(seq.completion_token_ids) >= len(self.tokens):
                seq.is_finished = True
                seq.finish_reason = "stop"

    def request_snapshot(self, seq, offset=0):
        return {
            "request_id": seq.seq_id,
            "token_ids": seq.completion_token_ids[offset:],
            "prompt_tokens": seq.num_prompt_tokens,
            "completion_tokens": seq.num_completion_tokens,
            "finished": seq.is_finished,
            "finish_reason": seq.finish_reason,
        }

    def cancel_request(self, seq_or_id):
        seq_id = seq_or_id.seq_id if hasattr(seq_or_id, "seq_id") else seq_or_id
        seq = self.requests.get(seq_id)
        if seq is None or seq.is_finished:
            return False
        seq.cancelled = True
        seq.is_finished = True
        seq.finish_reason = "cancelled"
        self.cancelled.append(seq_id)
        return True

    def close(self):
        self.closed = True


def _model_json(**overrides):
    config = {
        "model": "/weight/qwen3-4b",
        "disable_log_stats": False,
        "dtype": "float16",
        "max_model_len": 4096,
        "max_num_seqs": 1,
        "gpu_memory_utilization": 0.35,
        "enforce_eager": False,
        "trust_remote_code": True,
        "max_num_batched_tokens": 2048,
        "compilation_config": {
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2, 4, 8, 16],
        },
        "additional_config": {
            "ascend_compilation_config": {"fuse_norm_quant": False}
        },
    }
    config.update(overrides)
    return config


class SamplingParamsCompatTest(unittest.TestCase):
    def test_triton_backend_from_dict_protocol(self):
        class TritonSamplingParams(SamplingParams):
            lora_name: Optional[str] = None

        raw = {
            "temperature": "0.0",
            "max_tokens": "128",
            "top_p": "0.9",
            "top_k": "20",
            "ignore_eos": False,
            "seed": "-1",
            "structured_outputs": json.dumps({"json": {"type": "object"}}),
            "lora_name": "adapter-a",
        }
        annotations = SamplingParams.__annotations__
        type_mapping = {
            int: int,
            float: float,
            bool: bool,
            str: str,
            Optional[int]: int,
        }
        for key, value in raw.items():
            if key == "structured_outputs":
                raw[key] = StructuredOutputsParams(**json.loads(value))
            elif key in annotations and annotations[key] in type_mapping:
                raw[key] = type_mapping[annotations[key]](value)
        params = TritonSamplingParams(**raw)
        self.assertEqual(params.temperature, 0.0)
        self.assertEqual(params.max_tokens, 128)
        self.assertEqual(params.top_p, 0.9)
        self.assertEqual(params.top_k, 20)
        self.assertEqual(params.seed, -1)
        self.assertIsInstance(params.structured_outputs, StructuredOutputsParams)
        self.assertEqual(params.lora_name, "adapter-a")

    def test_build_1_2_5_buckets(self):
        self.assertEqual(build_1_2_5_buckets(10), [1, 2, 5, 10])
        self.assertEqual(
            build_1_2_5_buckets(300), [1, 2, 5, 10, 20, 50, 100, 200, 300]
        )
        with self.assertRaises(ValueError):
            build_1_2_5_buckets(0)


class EngineArgsCompatTest(unittest.TestCase):
    def test_remote_model_json_translation(self):
        args = AsyncEngineArgs(**_model_json())
        config = args.create_engine_config(usage_context=UsageContext.OPENAI_API_SERVER)
        self.assertIsInstance(config, VllmConfig)
        self.assertEqual(config.model_config.max_model_len, 4096)
        self.assertEqual(config.model_config.dtype, "float16")
        self.assertFalse(args.disable_log_stats)
        self.assertFalse(args.enable_log_requests)
        self.assertFalse(args.aggregate_engine_logging)

        model, options, service = build_flash_engine_options(config)
        self.assertEqual(model, "/weight/qwen3-4b")
        self.assertEqual(options["max_model_len"], 4096)
        self.assertEqual(options["max_num_seqs"], 1)
        self.assertEqual(options["gpu_memory_utilization"], 0.35)
        self.assertEqual(options["enforce_eager"], False)
        self.assertEqual(options["max_num_batched_tokens"], 2048)
        self.assertEqual(options["dtype"], "float16")
        for vllm_only in (
            "trust_remote_code",
            "compilation_config",
            "additional_config",
            "disable_log_stats",
            "enable_log_requests",
            "aggregate_engine_logging",
        ):
            self.assertNotIn(vllm_only, options)
        self.assertEqual(service["max_pending"], 1024)
        self.assertEqual(service["startup_timeout"], 1800.0)

    def test_max_model_len_from_model_config_json(self):
        with tempfile.TemporaryDirectory() as model_dir:
            with open(os.path.join(model_dir, "config.json"), "w", encoding="utf-8") as handle:
                json.dump({"max_position_embeddings": 2048}, handle)
            args = AsyncEngineArgs(model=model_dir, dtype="half")
            config = args.create_engine_config()
            self.assertEqual(config.model_config.max_model_len, 2048)
            _, options, _ = build_flash_engine_options(config)
            self.assertEqual(options["max_model_len"], 2048)
            self.assertEqual(options["dtype"], "float16")

    def test_flash_native_options_passthrough(self):
        args = AsyncEngineArgs(
            **_model_json(
                backend="ascend310p",
                device_ids=[0],
                enable_prefix_caching=False,
                enable_lora=True,
                lora_modules=[["a", "/lora/a"]],
                request_timeout=12,
                startup_timeout=34,
                shutdown_timeout=5,
            )
        )
        config = args.create_engine_config()
        _, options, service = build_flash_engine_options(config)
        self.assertEqual(options["backend"], "ascend310p")
        self.assertEqual(options["device_ids"], (0,))
        self.assertFalse(options["enable_prefix_cache"])
        self.assertTrue(options["enable_lora"])
        self.assertEqual(options["lora_modules"], (("a", "/lora/a"),))
        self.assertEqual(service["request_timeout"], 12.0)
        self.assertEqual(service["startup_timeout"], 34.0)
        self.assertEqual(service["shutdown_timeout"], 5.0)


class _RecordingFactory:
    def __init__(self):
        self.loggers = []

    def __call__(self, vllm_config, engine_index):
        from tests.test_vllm_compat import _RecordingLogger

        logger = _RecordingLogger()
        self.loggers.append((vllm_config, engine_index, logger))
        return logger


class _RecordingLogger(StatLoggerBase):
    def __init__(self):
        super().__init__()
        self.records = []
        self.initialized = False

    def log_engine_initialized(self):
        self.initialized = True

    def record(self, scheduler_stats=None, iteration_stats=None, mm_cache_stats=None, engine_idx=0):
        self.records.append(
            (scheduler_stats, iteration_stats, mm_cache_stats, engine_idx)
        )


class AsyncLLMCompatTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.engine = _FakeEngine()
        self.patcher = mock.patch.object(
            async_llm_module,
            "_create_flash_engine",
            side_effect=lambda model, options: self.engine,
        )
        self.patcher.start()

    async def asyncTearDown(self):
        self.patcher.stop()

    def _make_llm(self, **overrides):
        args = AsyncEngineArgs(**_model_json(**overrides))
        config = args.create_engine_config()
        return AsyncLLM.from_vllm_config(vllm_config=config)

    async def test_generate_streaming_and_sampling_translation(self):
        llm = self._make_llm()
        self.assertEqual(await llm.get_supported_tasks(), ("generate",))
        await llm.reset_mm_cache()
        await llm.check_health()

        params = SamplingParams(
            temperature=0.0, max_tokens=3, top_p=0.8, top_k=-1, ignore_eos=True, seed=7
        )
        outputs = []
        async for output in llm.generate("hello world", params, "req-1"):
            self.assertIsInstance(output, RequestOutput)
            outputs.append(output)

        self.assertEqual([o.outputs[0].text for o in outputs], ["a", "ab", "abc"])
        self.assertEqual([o.outputs[0].token_ids for o in outputs], [[1], [1, 2], [1, 2, 3]])
        self.assertFalse(outputs[0].finished)
        self.assertIsNone(outputs[0].outputs[0].finish_reason)
        self.assertTrue(outputs[-1].finished)
        self.assertEqual(outputs[-1].outputs[0].finish_reason, "length")
        self.assertEqual(outputs[-1].request_id, "req-1")
        self.assertEqual(outputs[-1].prompt, "hello world")
        self.assertEqual(len(outputs[-1].prompt_token_ids), 2)
        self.assertEqual(outputs[-1].outputs[0].cumulative_logprob, None)

        sampling = self.engine.samplings[-1]
        self.assertEqual(sampling.temperature, 0.0)
        self.assertEqual(sampling.top_p, 0.8)
        self.assertEqual(sampling.top_k, 0)
        self.assertEqual(sampling.max_tokens, 3)
        self.assertTrue(sampling.ignore_eos)
        self.assertEqual(self.engine.prompts[-1], "hello world")

        llm.shutdown()
        self.assertTrue(self.engine.closed)
        with self.assertRaises(RuntimeError):
            [o async for o in llm.generate("x", SamplingParams(max_tokens=1), "req-closed")]

    async def test_token_prompt_and_finish_reason_stop(self):
        llm = self._make_llm()
        outputs = []
        async for output in llm.generate([11, 12], SamplingParams(max_tokens=16), "req-tokens"):
            outputs.append(output)
        self.assertEqual(outputs[-1].outputs[0].finish_reason, "stop")
        self.assertEqual(outputs[-1].prompt, None)
        self.assertEqual(len(outputs[-1].prompt_token_ids), 2)
        self.assertEqual(self.engine.prompts[-1], [11, 12])
        self.assertEqual(outputs[-1].outputs[0].text, "abc")
        llm.shutdown()

    async def test_metrics_record(self):
        factory = _RecordingFactory()
        args = AsyncEngineArgs(**_model_json())
        config = args.create_engine_config()
        llm = AsyncLLM.from_vllm_config(vllm_config=config, stat_loggers=[factory])
        self.assertEqual(len(factory.loggers), 1)
        self.assertEqual(factory.loggers[0][0], config)
        logger = factory.loggers[0][2]
        self.assertTrue(logger.initialized)

        async for _ in llm.generate("hello", SamplingParams(temperature=0, max_tokens=3), "req-m"):
            pass
        await asyncio.sleep(0)  # let driver thread finish cleanup
        records = [record for record in logger.records if record[1] is not None]
        self.assertEqual(len(records), 1)
        scheduler_stats, iteration_stats, mm, _ = records[0]
        self.assertIsInstance(scheduler_stats, SchedulerStats)
        self.assertIsInstance(iteration_stats, IterationStats)
        self.assertIsNone(mm)
        finished = iteration_stats.finished_requests[0]
        self.assertEqual(finished.num_prompt_tokens, 1)
        self.assertEqual(finished.num_generation_tokens, 3)
        self.assertGreaterEqual(finished.e2e_latency, 0.0)
        self.assertEqual(len(iteration_stats.time_to_first_tokens_iter), 1)
        self.assertEqual(len(iteration_stats.inter_token_latencies_iter), 2)
        self.assertEqual(iteration_stats.n_params_iter, [1])
        llm.shutdown()

    async def test_abort_cancels_engine_request(self):
        self.engine = _FakeEngine(tokens=tuple(range(1, 27)), step_delay=0.02)
        llm = self._make_llm()
        gen = llm.generate(
            "hello", SamplingParams(temperature=0, max_tokens=20), "req-abort"
        )
        first = await asyncio.wait_for(gen.__anext__(), timeout=2.0)
        self.assertEqual(first.outputs[0].text, "a")
        await llm.abort("req-abort")
        with self.assertRaises(StopAsyncIteration):
            await asyncio.wait_for(gen.__anext__(), timeout=2.0)
        self.assertTrue(self.engine.cancelled)

        # Engine remains usable for a fresh request.
        outputs = []
        async for output in llm.generate(
            "again", SamplingParams(temperature=0, max_tokens=2), "req-after-abort"
        ):
            outputs.append(output)
        self.assertEqual(outputs[-1].outputs[0].text, "ab")
        self.assertTrue(outputs[-1].finished)
        llm.shutdown()

    async def test_api_server_helper(self):
        args = AsyncEngineArgs(**_model_json())
        async with build_async_engine_client_from_engine_args(
            args, usage_context=UsageContext.OPENAI_API_SERVER
        ) as llm:
            self.assertIsInstance(llm, AsyncLLM)
            outputs = [
                output
                async for output in llm.generate(
                    "hello", SamplingParams(max_tokens=2), "req-helper"
                )
            ]
            self.assertEqual(outputs[-1].outputs[0].text, "ab")
        self.assertTrue(self.engine.closed)


if __name__ == "__main__":
    unittest.main()
