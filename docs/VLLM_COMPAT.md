> **状态**（2026-12-23）：vLLM 兼容层已加入代码与本地契约单测；已在 310p-soc-2 实机通过新的镜像/容器完成 Triton `vllm_backend` 端到端联调（`qwen3-4b + DFlash`、`qwen3-0.6b`），未改动远程原服务代码/配置/旧容器。

# vLLM 兼容层（不改 Triton `vllm_backend` 代码）

本仓库根目录新增了 `vllm/` 包，提供 Triton `vllm_backend` 所依赖的 vLLM Python API 子集，底层由 FlashEngine 的
`LLMEngine` / `EngineService` 驱动。远程 Triton 服务（`/opt/tritonserver/backends/vllm/model.py` 及 `utils/*`）保持原样，
只要在 Python 导入路径上让本仓库的 `vllm/` 先于真实 vLLM 被找到即可。`pyproject.toml` 已把 `vllm*` 纳入打包范围。

## 已实现的接口

| vLLM 路径 | 说明 |
|---|---|
| `vllm.engine.arg_utils.AsyncEngineArgs` | 接收 vLLM `model.json` 字段（未知/vLLM 专属字段忽略），`create_engine_config()` 返回 `VllmConfig` |
| `vllm.v1.engine.async_llm.AsyncLLM` | `from_vllm_config()`、`generate()`（异步生成器）、`abort()`、`get_supported_tasks()`、`check_health()`、`reset_mm_cache()`、`encode()`（不支持，明确报错）、`shutdown()` |
| `vllm.sampling_params` | `SamplingParams`（含 `__annotations__`，供 `TritonSamplingParams.from_dict` 转换）、`StructuredOutputsParams`、`GuidedDecodingParams` |
| `vllm.outputs` / `vllm.pooling_params` | `RequestOutput`、`CompletionOutput`、`EmbeddingOutput`、`EmbeddingRequestOutput`、`PoolingRequestOutput`(支持泛型下标)、`PoolingParams` |
| `vllm.inputs` / `vllm.inputs.data` | `TokensPrompt` |
| `vllm.lora.request` | `LoRARequest` |
| `vllm.usage.usage_lib` | `UsageContext` |
| `vllm.v1.metrics.stats` / `loggers` | `IterationStats`、`SchedulerStats`、`MultiModalCacheStats`、`FinishedRequestStats`、`StatLoggerBase`、`StatLoggerFactory`、`build_1_2_5_buckets` |
| `vllm.entrypoints.openai.api_server` | `build_async_engine_client_from_engine_args`（兼容较旧 Triton backend 的导入路径） |

`AsyncLLM.generate` 返回的每个 `RequestOutput` 中，`outputs[0].text` / `token_ids` 为**累计值**，由 Triton `utils/request.py`
自行切片成增量 `text_output`；`finished=True`、`finish_reason`、`prompt_token_ids` 长度等语义与 vLLM 一致。
`stat_loggers` 会收到 `SchedulerStats` / `IterationStats`，远程自定义 `utils/metrics.py` 可继续向 Triton `/metrics` 输出
`vllm:*` 指标（TTFT、E2E、ITL、prompt/generation tokens、running/waiting gauge）。

## 配置映射（`model.json` 不改）

- 直接沿用：`model`、`dtype`（`float16/half`、`bfloat16/bf16`、`auto`）、`max_model_len`、`max_num_seqs`、
  `max_num_batched_tokens`、`gpu_memory_utilization`、`enforce_eager`、`tensor_parallel_size`、`enable_chunked_prefill` 等。
- vLLM 专属字段（`trust_remote_code`、`compilation_config`、`additional_config`、`disable_log_stats`、`enable_log_requests`、
  `aggregate_engine_logging` 等）自动忽略，不需要改远程模型仓库里的 `model.json`。
- 额外支持 FlashEngine 原生字段（可选写在 `model.json` 或新模型配置里）：`backend`（如 `ascend310p`）、`device_ids`、
  `enable_prefix_caching` -> `enable_prefix_cache`、`memory_budget_bytes`、`device_memory_reserve_bytes`、
  `kvcache_block_size`、`lora_modules`、`request_timeout`、`startup_timeout`（默认 1800 秒）、`shutdown_timeout`。
- 不指定 `backend` 时由 FlashEngine `auto` 探测（310P 上为 `ascend310p`），`device_ids` 默认 `(0,)`。

## 不修改远程服务代码的挂载方式

把本仓库放到远程（例如 `/opt/FlashEngine`），然后在容器中让 Python 在真实 vLLM 的 editable finder 之前找到本包。
`site-packages` 里的真实 vLLM 是通过 `sys.meta_path.append(_EditableFinder)` 挂载的，因此只要把 `/opt/FlashEngine`
放到 `sys.path` 前面即可，无需改 `/opt/tritonserver/backends/vllm/`、`launch.py` 或模型仓库里的 `model.py` / BLS 脚本：

```bash
# 方式一：容器环境变量
-e PYTHONPATH=/opt/FlashEngine:/opt/FlashEngine/<原PYTHONPATH>

# 方式二：只读挂载一个 .pth 到 Python 3.12 的 site-packages（不用重建镜像、不改服务代码）
# 文件内容：import sys; sys.path.insert(0, "/opt/FlashEngine")
-v /data/310p/flashengine/zz_flashengine_vllm_compat.pth:/usr/local/python3.12.13/lib/python3.12/site-packages/zz_flashengine_vllm_compat.pth:ro
```

验证导入指向：

```bash
python3 - <<'PY'
import vllm
print(vllm.__file__)   # 必须是 /opt/FlashEngine/vllm/__init__.py
PY
```

FlashEngine 运行依赖除目标镜像已带的 `torch 2.10.0+cpu` / `torch_npu 2.10.0.post4` / `transformers 5.14.1` /
`safetensors 0.8.0` / `numpy 1.26.4` / `tqdm 4.70.1` 外，还需要 `xxhash`（本仓库 `wheels/` 有 cp312 aarch64 wheel）。
不要把 `vllm/` 覆盖进 `/vllm-workspace/vllm` 或删除真实 vLLM 目录，保留回退能力。

## 当前边界（未实现/未验收）

- 不支持：embedding（`get_supported_tasks` 只返回 `generate`）、多模态图片/音频 prompt、单请求 `n>1`/`best_of>1`（明确拒绝）、
  每请求 LoRA（`lora_request` 会明确报错）、stop 字符串/stop_token_ids、logprobs/cumulative_logprob/结构化输出约束；
  这些未实现的采样字段会被忽略（不会报错，但语义不等价；当前远程调用方未使用；`n`/`best_of` 明确拒绝）。
- FlashEngine 要求 `prompt tokens + max_tokens <= max_model_len`，超限请求由 FlashEngine 报错，不会自动截断。
- 流式/非流式均通过 `EngineService` 驱动；TTFT/E2E/ITL 指标为兼容层按回调时间戳估算，与 vLLM 原生统计口径接近但不保证逐位一致。
- 已实机验证：310P 上 `qwen3-4b` + DFlash（k=15）与 `qwen3-0.6b`（非投机）加载、BLS 路由与 Triton 流式推理正常；
  详细数据见下方“310P 实机联调结果”。

## 验证

```bash
python -m unittest tests.test_vllm_compat -v
```

测试覆盖：`SamplingParams.__annotations__` 与 `TritonSamplingParams.from_dict` 协议、`AsyncEngineArgs` -> FlashEngine
选项翻译、`AsyncLLM.generate` 流式累计输出/结束原因、`abort` 取消、指标 `stat_loggers` 回调、
`build_async_engine_client_from_engine_args` 生命周期。
