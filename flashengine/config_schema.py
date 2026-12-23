"""Engine configuration fields/defaults (pure stdlib, importable without torch).

``Config`` inherits these fields; ``RuntimeSettings`` and the CLI derive their
engine defaults from :data:`ENGINE_DEFAULTS` so defaults cannot drift.
"""

from dataclasses import MISSING, dataclass, fields
from typing import Any

from flashengine.constraints import DEFAULT_BANNED_WORDS

BACKENDS = ("auto", "cuda", "corex", "ascend310p")
DTYPES = ("float16", "bfloat16")
LINEAR_BACKENDS = ("functional", "selective")
GREEDY_BACKENDS = ("npu", "cpu")


@dataclass(slots=True)
class EngineConfigFields:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 8
    max_model_len: int = 4096
    enable_chunked_prefill: bool = True
    max_num_partial_prefills: int = 1
    gpu_memory_utilization: float = 0.9
    memory_budget_bytes: int = 0
    device_memory_reserve_bytes: int = 0
    memory_workspace_bytes: int = 0
    graph_memory_reserve_bytes: int = 256 * 1024 * 1024
    device_ids: tuple[int, ...] = ()
    max_pending_requests: int = 1024
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    backend: str = "auto"
    dtype: str | None = None
    # ---- 统一 FP16 发布入口（默认关闭，保持主项目既有行为）----
    fp16_only: bool = False
    # 310P 单行 decode 的线性算子：functional（默认）/ selective（QKV/O/Down 走 npu_linear）。
    decode_linear_backend: str = "functional"
    # 图外 greedy 归约位置：npu（设备 argmax，默认）/ cpu（FP16 logits 读回）。
    greedy_backend: str = "npu"
    hccl_port: int = 0
    shm_name: str = ""
    hf_config: Any = None
    eos: int = -1
    # 检查点声明的全部结束符（Qwen3-ASR 为 {151643, 151645}）：命中任一即结束。
    eos_ids: tuple[int, ...] = ()
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    enable_prefix_cache: bool = True
    recurrent_prefix_cache_bytes: int = 256 * 1024 * 1024
    # GDN 前缀快照的块步长：每 stride 个 KV 块存一份状态快照。1 = 每个块边界。
    recurrent_snapshot_stride: int = 1
    # ---- 多 LoRA（1 个基座 + N 个适配器同时在线，按请求路由）----
    enable_lora: bool = False
    max_loras: int = 8
    max_lora_rank: int = 16
    # ((name, adapter_path), ...)：启动即注册，slot 按顺序分配 1..max_loras。
    lora_modules: tuple[tuple[str, str], ...] = ()
    # 禁词约束：编译成词表掩码，在采样之前生效，因此与随机采样、投机解码并存。
    enable_constraints: bool = False
    banned_words: tuple[str, ...] = DEFAULT_BANNED_WORDS
    # 忽略空白匹配可堵住"航 空"式绕过，但会把模型逼到劣质 token（实测乱码），默认关闭。
    constraint_ignore_spaces: bool = False
    # 结构化约束（JSON Schema / 工具调用语法）：采样前按语法状态给 logits 落掩码。
    enable_path_constraints: bool = False
    spec_model: str = ""
    spec_num_tokens: int = 3
    dflash_max_spec_context: int = 0
    draft_window_size: int = 0
    spec_aux_layers: tuple[int, ...] = ()
    spec_method: str = ""
    draft_config: Any = None


def _default_of(field):
    if field.default is not MISSING:
        return field.default
    if field.default_factory is not MISSING:
        return field.default_factory()
    raise ValueError(f"字段 {field.name} 没有默认值")


# 不含必填的 model；各入口自行决定 model 默认（服务端为空串时启动报错）。
ENGINE_DEFAULTS = {
    f.name: _default_of(f) for f in fields(EngineConfigFields) if f.name != "model"
}
