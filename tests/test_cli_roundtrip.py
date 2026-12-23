"""配置 → 统一 argv → 服务端/基准 parser 的往返契约（不加载设备运行时）。"""
from argparse import Namespace
from pathlib import Path
import unittest

from flashengine.runtime import RuntimeSettings
from scripts.benchmark import _build_parser as benchmark_parser
from scripts.cli import engine_kwargs, parse_args
from scripts.framework import benchmark_arguments, server_arguments
from scripts.openai_server import _build_parser as server_parser


class CliRoundtripTest(unittest.TestCase):
    def test_server_settings_survive_argument_roundtrip(self):
        settings = RuntimeSettings(
            model="model", backend="ascend310p", precision="float16",
            tensor_parallel_size=2, device_ids=(1, 3), fp16_only=True,
            kvcache_block_size=16, num_kvcache_blocks=23,
            enable_prefix_cache=False, enable_path_constraints=True,
            enable_thinking=False, web_ui=False,
        )
        args = parse_args(server_parser(), server_arguments(settings))
        self.assertEqual(args.model, "model")
        self.assertEqual(args.backend, "ascend310p")
        self.assertEqual(args.dtype, "float16")
        self.assertEqual(args.tensor_parallel_size, 2)
        self.assertEqual(args.device_ids, (1, 3))
        self.assertTrue(args.fp16_only)
        self.assertEqual(args.block_size, 16)
        self.assertEqual(args.num_kvcache_blocks, 23)
        self.assertTrue(args.no_prefix_cache)
        self.assertTrue(args.enable_path_constraints)
        self.assertTrue(args.no_ui)

    def test_benchmark_settings_survive_argument_roundtrip(self):
        settings = RuntimeSettings(
            model="model", precision="float16", tensor_parallel_size=1,
            device_ids=(1,), fp16_only=True, num_kvcache_blocks=23,
            enable_constraints=True, banned_words=("航空", "秘密"),
            constraint_ignore_spaces=True, enable_path_constraints=True,
            lora_modules=(("adapter", "/tmp/adapter"),),
        )
        extra = Namespace(questions="q.jsonl", category=None, num_prompts=1,
                          num_repeats=2, seed=-1, warmup=0)
        args = parse_args(benchmark_parser(), benchmark_arguments(settings, extra))
        self.assertEqual(args.tensor_parallel_size, 1)
        self.assertEqual(args.device_ids, (1,))
        self.assertTrue(args.fp16_only)
        self.assertEqual(args.num_kvcache_blocks, 23)
        self.assertEqual(args.banned_words, ("航空", "秘密"))
        self.assertTrue(args.enable_constraints)
        self.assertTrue(args.constraint_ignore_spaces)
        self.assertTrue(args.enable_path_constraints)
        self.assertEqual(args.num_prompts, 1)
        kwargs, modules = engine_kwargs(args)
        self.assertTrue(kwargs["enable_lora"])
        self.assertEqual(modules, [("adapter", "/tmp/adapter")])
        tp2 = RuntimeSettings(model="model", tensor_parallel_size=2,
                              device_ids=(1, 3))
        args = parse_args(benchmark_parser(),
                          benchmark_arguments(tp2, Namespace(questions=None, category=None,
                                                             num_prompts=None, num_repeats=None,
                                                             seed=None, warmup=None)))
        self.assertEqual(args.tensor_parallel_size, 2)
        self.assertEqual(args.device_ids, (1, 3))

    def test_shipped_configs_roundtrip_identically(self):
        for path in sorted(Path("configs").glob("*.json")):
            with self.subTest(path=str(path)):
                settings = RuntimeSettings.load(path)
                extra = Namespace(questions="q.jsonl", category=None, num_prompts=1,
                                  num_repeats=1, seed=0, warmup=0)
                server = parse_args(server_parser(), server_arguments(settings))
                benchmark = parse_args(benchmark_parser(),
                                       benchmark_arguments(settings, extra))
                server_kwargs, _ = engine_kwargs(server)
                benchmark_kwargs, _ = engine_kwargs(benchmark)
                self.assertEqual(server_kwargs, benchmark_kwargs)

    def test_legacy_without_path_constraints_flag_is_accepted(self):
        parser = server_parser()
        args = parse_args(parser, ["model", "--no-path-constraints"])
        self.assertFalse(args.enable_path_constraints)
        args = parse_args(parser, ["model", "--enable-path-constraints"])
        self.assertTrue(args.enable_path_constraints)


if __name__ == "__main__":
    unittest.main()
