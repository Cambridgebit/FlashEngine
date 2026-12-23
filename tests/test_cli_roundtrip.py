"""RuntimeSettings 直连服务/基准的参数契约（不加载设备运行时）。"""
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch
import unittest

from flashengine.runtime import RuntimeSettings
from scripts.benchmark import _benchmark_args_from_settings, _build_parser as benchmark_parser
from scripts.cli import parse_args, settings_from_cli_args
from scripts.framework import main as framework_main
from scripts.openai_server import (
    _build_parser as server_parser,
    _server_args_from_settings,
)


class CliRoundtripTest(unittest.TestCase):
    def test_server_cli_builds_runtime_settings(self):
        args = parse_args(server_parser(), [
            "model", "--backend", "ascend310p", "--dtype", "float16",
            "--tp", "2", "--device-ids", "1,3", "--fp16-only",
            "--block-size", "16", "--kv-blocks", "23",
            "--no-prefix-cache", "--enable-path-constraints", "--no-ui",
        ])
        settings = settings_from_cli_args(args)
        self.assertEqual(settings.model, "model")
        self.assertEqual(settings.backend, "ascend310p")
        self.assertEqual(settings.precision, "float16")
        self.assertEqual(settings.tensor_parallel_size, 2)
        self.assertEqual(settings.device_ids, (1, 3))
        self.assertTrue(settings.fp16_only)
        self.assertEqual(settings.kvcache_block_size, 16)
        self.assertEqual(settings.num_kvcache_blocks, 23)
        self.assertFalse(settings.enable_prefix_cache)
        self.assertTrue(settings.enable_path_constraints)
        self.assertFalse(settings.web_ui)

    def test_server_consumes_settings_without_engine_argv(self):
        settings = RuntimeSettings(
            model="model", backend="ascend310p", precision="float16",
            tensor_parallel_size=2, device_ids=(1, 3), fp16_only=True,
            kvcache_block_size=16, num_kvcache_blocks=23,
            enable_prefix_cache=False, enable_path_constraints=True,
            enable_thinking=False, web_ui=False,
        )
        args = _server_args_from_settings(
            server_parser(), settings, Namespace(raw_log="raw.jsonl"))
        self.assertEqual(args.model, "model")
        self.assertEqual(args.host, settings.host)
        self.assertEqual(args.port, settings.port)
        self.assertTrue(args.no_ui)
        self.assertTrue(args.enable_path_constraints)
        self.assertEqual(args.raw_log, "raw.jsonl")

    def test_benchmark_cli_and_direct_settings(self):
        settings = RuntimeSettings(
            model="model", precision="float16", tensor_parallel_size=1,
            device_ids=(1,), fp16_only=True, num_kvcache_blocks=23,
            enable_constraints=True, banned_words=("航空", "秘密"),
            constraint_ignore_spaces=True, enable_path_constraints=True,
            lora_modules=(("adapter", "/tmp/adapter"),),
            max_tokens=16,
        )
        options = Namespace(
            questions="q.jsonl", category=None, num_prompts=1,
            num_repeats=2, seed=-1, warmup=0,
        )
        args = _benchmark_args_from_settings(benchmark_parser(), settings, options)
        self.assertEqual(args.model, "model")
        self.assertEqual(args.num_prompts, 1)
        self.assertEqual(args.num_repeats, 2)
        self.assertEqual(args.seed, -1)
        self.assertEqual(args.max_tokens, 16)
        actual = settings_from_cli_args(
            parse_args(benchmark_parser(), [
                "model", "--dtype", "float16", "--fp16-only",
                "--kv-blocks", "23", "--enable-constraints",
                "--banned-words", '["航空", "秘密"]',
                "--constraint-ignore-spaces", "--enable-path-constraints",
                "--lora-module", "adapter=/tmp/adapter", "--max-tokens", "16",
            ]))
        lora_settings = settings_from_cli_args(parse_args(benchmark_parser(), [
            "model", "--dtype", "float16", "--fp16-only", "--kv-blocks", "23",
            "--lora-module", "adapter=/tmp/adapter",
        ]))
        self.assertTrue(lora_settings.enable_lora)
        self.assertEqual(lora_settings.lora_modules, (("adapter", "/tmp/adapter"),))
        self.assertEqual(actual.engine_kwargs()["max_num_seqs"], 8)

    def test_shipped_configs_parse_to_same_engine_kwargs(self):
        for path in sorted(Path("configs").glob("*.json")):
            with self.subTest(path=str(path)):
                server = settings_from_cli_args(parse_args(
                    server_parser(), ["model", "--config", str(path)]))
                benchmark = settings_from_cli_args(parse_args(
                    benchmark_parser(), ["model", "--config", str(path)]))
                self.assertEqual(server.engine_kwargs(), benchmark.engine_kwargs())

    def test_framework_passes_runtime_settings_directly(self):
        seen = {}

        def fake_serve(*, settings, server_options):
            seen["serve"] = (settings, server_options)
            return 0

        def fake_benchmark(*, settings, options):
            seen["benchmark"] = (settings, options)
            return 0

        with patch("scripts.openai_server.main", fake_serve):
            self.assertEqual(framework_main([
                "serve", "--config", "configs/default.json", "--model", "model",
            ]), 0)
        with patch("scripts.benchmark.main", fake_benchmark):
            self.assertEqual(framework_main([
                "benchmark", "--config", "configs/default.json", "--model", "model",
            ]), 0)
        for name in ("serve", "benchmark"):
            settings, options = seen[name]
            self.assertEqual(settings.model, "model")
            self.assertIsInstance(settings, RuntimeSettings)
            self.assertEqual(options.model, "model")

    def test_legacy_without_path_constraints_flag_is_accepted(self):
        parser = server_parser()
        args = parse_args(parser, ["model", "--no-path-constraints"])
        self.assertFalse(args.enable_path_constraints)
        args = parse_args(parser, ["model", "--enable-path-constraints"])
        self.assertTrue(args.enable_path_constraints)


if __name__ == "__main__":
    unittest.main()
