"""结构约束：入口/服务层不得重新穿透引擎内部调度与 KV 容器。"""
import ast
from pathlib import Path
import unittest


FORBIDDEN = {
    "scripts/openai_server.py": (
        "engine.scheduler", "engine.model_runner", "Sequence.block_size",
    ),
    "scripts/benchmark.py": ("llm.scheduler",),
    "scripts/asr_benchmark.py": ("engine.scheduler",),
    "scripts/framework.py": ("engine.model_runner",),
}


def _forbidden_accesses(path, prefixes):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        dotted = ast.unparse(node)
        for prefix in prefixes:
            if dotted == prefix or dotted.startswith(prefix + "."):
                found.append((node.lineno, dotted))
    return found


class EntryLayerBoundaryTest(unittest.TestCase):
    def test_entry_scripts_use_public_engine_interfaces(self):
        for path, prefixes in FORBIDDEN.items():
            with self.subTest(path=path):
                self.assertEqual(_forbidden_accesses(path, prefixes), [])

    def test_core_does_not_branch_on_backend_name(self):
        imports = {"self.backend", "backend_impl", "self.backend_impl"}
        offenders = []
        for path in (
            "flashengine/engine/model_runner.py",
            "flashengine/engine/llm_engine.py",
            "flashengine/config.py",
        ):
            tree = ast.parse(Path(path).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Compare):
                    continue
                for operand in (node.left, *node.comparators):
                    if isinstance(operand, ast.Attribute) and operand.attr == "name":
                        owner = ast.unparse(operand.value)
                        if owner in imports:
                            offenders.append((path, node.lineno, ast.unparse(node)))
        self.assertEqual(offenders, [])

    def test_framework_has_no_full_engine_argv_bridge(self):
        tree = ast.parse(Path("scripts/framework.py").read_text(encoding="utf-8"))
        names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        self.assertFalse(
            names & {"_common_engine_arguments", "server_arguments", "benchmark_arguments"})


if __name__ == "__main__":
    unittest.main()
