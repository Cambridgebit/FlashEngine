"""benchmark 与 HTTP 服务共用的命令行配置解析。

其余模块继续从 :mod:`scripts` 导入这些辅助函数以保持兼容。
"""
import argparse
import json

from flashengine.config_schema import BACKENDS, DTYPES, ENGINE_DEFAULTS as _D


def parse_banned_words(value):
    from flashengine.constraints import normalize_banned_words
    try:
        return normalize_banned_words(json.loads(value))
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def add_engine_arguments(parser, *, server=False):
    parser.add_argument("--config", help="RuntimeSettings JSON file")
    parser.add_argument("--model", dest="model_override", help="Model directory (alternative to positional model)")
    parser.add_argument("--backend", default=_D["backend"], choices=BACKENDS)
    parser.add_argument("--eager", action="store_true", default=_D["enforce_eager"])
    parser.add_argument("--dtype", "--precision", choices=DTYPES)
    parser.add_argument("--max-model-len", type=int, default=_D["max_model_len"])
    parser.add_argument("--max-num-seqs", type=int, default=_D["max_num_seqs"])
    parser.add_argument("--max-num-batched-tokens", type=int, default=_D["max_num_batched_tokens"])
    parser.add_argument("--disable-chunked-prefill", action="store_true",
                        default=not _D["enable_chunked_prefill"])
    parser.add_argument("--max-num-partial-prefills", type=int,
                        default=_D["max_num_partial_prefills"])
    parser.add_argument("--block-size", type=int,
                        default=None if server else _D["kvcache_block_size"])
    parser.add_argument("--kv-blocks", type=int, default=None, dest="num_kvcache_blocks",
                        help="固定 KV 页数；缺省按显存预算自动计算")
    parser.add_argument("--gpu-mem-util", type=float, default=_D["gpu_memory_utilization"])
    prefix = parser.add_mutually_exclusive_group()
    prefix.add_argument("--no-prefix-cache", action="store_true", dest="no_prefix_cache")
    prefix.add_argument("--prefix-cache", action="store_false", dest="no_prefix_cache")
    parser.set_defaults(no_prefix_cache=not _D["enable_prefix_cache"])
    path_constraints = parser.add_mutually_exclusive_group()
    path_constraints.add_argument(
        "--enable-path-constraints", "--path-constraints",
        action="store_true", dest="enable_path_constraints",
        default=_D["enable_path_constraints"],
        help="开启结构化约束解码（工具/JSON Schema）")
    path_constraints.add_argument(
        "--no-enable-path-constraints", "--no-path-constraints",
        action="store_false", dest="enable_path_constraints",
        help="关闭结构化约束解码（工具/JSON 请求退化为不约束、只解析）")
    parser.add_argument("--recurrent-prefix-cache-mb", type=int,
                        default=_D["recurrent_prefix_cache_bytes"] // 2**20)
    parser.add_argument("--spec-model", default=_D["spec_model"])
    parser.add_argument("--spec-num-tokens", type=int, default=_D["spec_num_tokens"])
    parser.add_argument("--draft-window-size", type=int, default=_D["draft_window_size"])
    parser.add_argument("--lora-module", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--max-loras", type=int, default=_D["max_loras"])
    parser.add_argument("--max-lora-rank", type=int, default=_D["max_lora_rank"])
    parser.add_argument("--no-think", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--enable-constraints", action=argparse.BooleanOptionalAction,
                        default=_D["enable_constraints"])
    parser.add_argument("--banned-words", type=parse_banned_words, metavar="JSON")
    parser.add_argument("--constraint-ignore-spaces", action=argparse.BooleanOptionalAction,
                        default=_D["constraint_ignore_spaces"])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--tensor-parallel-size", "--tp", type=int,
                        default=_D["tensor_parallel_size"])
    parser.add_argument("--device-ids", type=lambda s: tuple(int(x) for x in s.split(",")), default=())
    parser.add_argument("--fp16-only", action="store_true", default=_D["fp16_only"],
                        help="FP16 专用守卫：拒绝量化检查点并把计算参数固定为 FP16")
    parser.add_argument("--recurrent-snapshot-stride", type=int,
                        default=_D["recurrent_snapshot_stride"],
                        help="每 stride 个 KV 块存一份 GDN 状态快照")
    parser.add_argument("--dflash-max-spec-context", type=int,
                        default=_D["dflash_max_spec_context"],
                        help="块草稿启用上限（0=不启用；达到后只跑主模型单 token 解码）")
    for flag, default in (
        ("memory-budget-mib", _D["memory_budget_bytes"] // 2**20),
        ("device-reserve-mib", _D["device_memory_reserve_bytes"] // 2**20),
        ("memory-workspace-mib", _D["memory_workspace_bytes"] // 2**20),
        ("graph-reserve-mib", _D["graph_memory_reserve_bytes"] // 2**20),
    ):
        parser.add_argument("--" + flag, type=int, default=default)


def _pick(args, name, fallback):
    value = getattr(args, name, None)
    return fallback if value is None else value


def _mib(args, name, fallback_bytes):
    return int(_pick(args, name, fallback_bytes // 2**20)) * 2**20


def settings_from_cli_args(args, base=None):
    """? argparse ????? RuntimeSettings??????? settings.engine_kwargs ???"""
    from dataclasses import replace
    from flashengine.runtime import RuntimeSettings

    base = base or getattr(args, "_runtime_config", None) or RuntimeSettings()
    modules = []
    for item in getattr(args, "lora_module", ()) or ():
        name, sep, path = item.partition("=")
        if not sep or not name or not path:
            raise SystemExit(f"--lora-module requires NAME=PATH, got {item!r}")
        modules.append((name, path))
    modules = tuple(modules)
    tp = int(_pick(args, "tensor_parallel_size", base.tensor_parallel_size))
    device_ids = getattr(args, "device_ids", ())
    device_ids = (tuple(device_ids) if device_ids else
                  tuple(range(int(_pick(args, "device", 0)),
                              int(_pick(args, "device", 0)) + tp)))
    values = dict(
        model=args.model,
        backend=_pick(args, "backend", base.backend),
        precision=_pick(args, "dtype", base.precision),
        quantization=base.quantization,
        fp16_only=bool(_pick(args, "fp16_only", base.fp16_only)),
        max_model_len=int(_pick(args, "max_model_len", base.max_model_len)),
        max_num_seqs=int(_pick(args, "max_num_seqs", base.max_num_seqs)),
        max_num_batched_tokens=int(_pick(args, "max_num_batched_tokens",
                                         base.max_num_batched_tokens)),
        max_num_partial_prefills=int(_pick(args, "max_num_partial_prefills",
                                           base.max_num_partial_prefills)),
        enable_chunked_prefill=not bool(_pick(args, "disable_chunked_prefill",
                                               not base.enable_chunked_prefill)),
        enable_prefix_cache=not bool(_pick(args, "no_prefix_cache",
                                           not base.enable_prefix_cache)),
        enable_constraints=bool(_pick(args, "enable_constraints", base.enable_constraints)),
        banned_words=_pick(args, "banned_words", base.banned_words),
        constraint_ignore_spaces=bool(_pick(args, "constraint_ignore_spaces",
                                            base.constraint_ignore_spaces)),
        enable_path_constraints=bool(_pick(args, "enable_path_constraints",
                                           base.enable_path_constraints)),
        tool_protocol=_pick(args, "tool_protocol", base.tool_protocol),
        max_tools=int(_pick(args, "max_tools", base.max_tools)),
        gpu_memory_utilization=float(_pick(args, "gpu_mem_util",
                                           base.gpu_memory_utilization)),
        kvcache_block_size=int(_pick(args, "block_size", base.kvcache_block_size)),
        num_kvcache_blocks=int(_pick(args, "num_kvcache_blocks", base.num_kvcache_blocks)),
        enforce_eager=bool(_pick(args, "eager", base.enforce_eager)),
        spec_model=_pick(args, "spec_model", base.spec_model),
        spec_num_tokens=int(_pick(args, "spec_num_tokens", base.spec_num_tokens)),
        dflash_max_spec_context=int(_pick(args, "dflash_max_spec_context",
                                          base.dflash_max_spec_context)),
        draft_window_size=int(_pick(args, "draft_window_size", base.draft_window_size)),
        tensor_parallel_size=tp, device_ids=device_ids,
        max_pending_requests=base.max_pending_requests,
        recurrent_prefix_cache_bytes=_mib(args, "recurrent_prefix_cache_mb",
                                          base.recurrent_prefix_cache_bytes),
        recurrent_snapshot_stride=int(_pick(args, "recurrent_snapshot_stride",
                                            base.recurrent_snapshot_stride)),
        hccl_port=base.hccl_port, shm_name=base.shm_name,
        memory_budget_bytes=_mib(args, "memory_budget_mib", base.memory_budget_bytes),
        device_memory_reserve_bytes=_mib(args, "device_reserve_mib",
                                         base.device_memory_reserve_bytes),
        memory_workspace_bytes=_mib(args, "memory_workspace_mib",
                                    base.memory_workspace_bytes),
        graph_memory_reserve_bytes=_mib(args, "graph_reserve_mib",
                                        base.graph_memory_reserve_bytes),
        enable_lora=bool(modules),
        max_loras=int(_pick(args, "max_loras", base.max_loras)),
        max_lora_rank=int(_pick(args, "max_lora_rank", base.max_lora_rank)),
        lora_modules=modules,
        decode_linear_backend=_pick(args, "decode_linear_backend",
                                    base.decode_linear_backend),
        greedy_backend=_pick(args, "greedy_backend", base.greedy_backend),
        cpu_threads=int(_pick(args, "cpu_threads", base.cpu_threads)),
        pa_graph_update=_pick(args, "pa_graph_update", base.pa_graph_update),
        host=_pick(args, "host", base.host),
        port=int(_pick(args, "port", base.port)),
        temperature=float(_pick(args, "temperature", base.temperature)),
        top_p=float(_pick(args, "top_p", base.top_p)),
        top_k=int(_pick(args, "top_k", base.top_k)),
        max_tokens=int(_pick(args, "max_tokens", base.max_tokens)),
        enable_thinking=(not bool(args.no_think) if hasattr(args, "no_think")
                         else base.enable_thinking),
        reserve_output=int(_pick(args, "reserve_output", base.reserve_output)),
        stats_interval=float(_pick(args, "stats_interval", base.stats_interval)),
        web_ui=(not bool(args.no_ui) if hasattr(args, "no_ui") else base.web_ui),
        api_key_env=_pick(args, "api_key_env", base.api_key_env),
    )
    return replace(base, **values)

def parse_args(parser, argv=None):
    """Apply JSON defaults once; explicit command-line options win."""
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config")
    prelim, _ = pre.parse_known_args(argv)
    if prelim.config:
        from flashengine.runtime import RuntimeSettings
        cfg = RuntimeSettings.load(prelim.config)
        args_base = cfg
        if cfg.precision not in ("auto", "float16", "bfloat16"):
            parser.error("CLI precision must be auto, float16 or bfloat16")
        data = cfg.as_dict()
        aliases = {
            "precision": "dtype", "gpu_memory_utilization": "gpu_mem_util",
            "kvcache_block_size": "block_size",
            "enforce_eager": "eager",
        }
        inverted = {
            "enable_chunked_prefill": "disable_chunked_prefill",
            "enable_prefix_cache": "no_prefix_cache",
            "enable_thinking": "no_think", "web_ui": "no_ui",
        }
        defaults = {aliases.get(k, k): v for k, v in data.items()
                    if k not in inverted and k not in ("model", "device_ids",
                                                       "lora_modules")}
        defaults.update({dest: not data[key] for key, dest in inverted.items()})
        defaults["model"] = cfg.model
        if cfg.lora_modules:
            defaults["lora_module"] = [
                f"{name}={path}" for name, path in cfg.lora_modules]
        defaults["device"] = cfg.device_ids[0] if cfg.device_ids else 0
        defaults["device_ids"] = tuple(cfg.device_ids)
        defaults["dtype"] = None if cfg.precision == "auto" else cfg.precision
        defaults["num_kvcache_blocks"] = (
            None if cfg.num_kvcache_blocks < 0 else cfg.num_kvcache_blocks)
        for key, dest in (
            ("recurrent_prefix_cache_bytes", "recurrent_prefix_cache_mb"),
            ("memory_budget_bytes", "memory_budget_mib"),
            ("device_memory_reserve_bytes", "device_reserve_mib"),
            ("memory_workspace_bytes", "memory_workspace_mib"),
            ("graph_memory_reserve_bytes", "graph_reserve_mib"),
        ):
            defaults[dest] = data[key] // 2**20
        parser.set_defaults(**{k: v for k, v in defaults.items()
                               if any(a.dest == k for a in parser._actions)})
    else:
        args_base = None
    args = parser.parse_args(argv)
    if args_base is not None:
        args._runtime_config = args_base
    args.model = args.model_override or args.model
    if not args.model:
        parser.error("model directory is required (positional, --model or --config)")
    return args
