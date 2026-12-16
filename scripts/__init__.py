"""Shared CLI settings for the benchmark and HTTP server."""
import argparse
import json


def parse_banned_words(value):
    from flashengine.constraints import normalize_banned_words
    try:
        return normalize_banned_words(json.loads(value))
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def add_engine_arguments(parser, *, server=False):
    parser.add_argument("--config", help="RuntimeSettings JSON file")
    parser.add_argument("--model", dest="model_override", help="Model directory (alternative to positional model)")
    parser.add_argument("--backend", default="auto", choices=("auto", "cuda", "corex", "ascend310p"))
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--dtype", "--precision", choices=("float16", "bfloat16"))
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--max-num-batched-tokens", type=int, default=16384)
    parser.add_argument("--disable-chunked-prefill", action="store_true")
    parser.add_argument("--max-num-partial-prefills", type=int, default=1)
    parser.add_argument("--block-size", type=int, default=None if server else 256)
    parser.add_argument("--gpu-mem-util", type=float, default=0.9)
    prefix = parser.add_mutually_exclusive_group()
    prefix.add_argument("--no-prefix-cache", action="store_true", dest="no_prefix_cache")
    prefix.add_argument("--prefix-cache", action="store_false", dest="no_prefix_cache")
    parser.set_defaults(no_prefix_cache=False)
    parser.add_argument("--recurrent-prefix-cache-mb", type=int, default=256)
    parser.add_argument("--spec-model", default="")
    parser.add_argument("--spec-num-tokens", type=int, default=3)
    parser.add_argument("--draft-window-size", type=int, default=0)
    parser.add_argument("--lora-module", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--max-loras", type=int, default=8)
    parser.add_argument("--max-lora-rank", type=int, default=16)
    parser.add_argument("--no-think", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--enable-constraints", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--banned-words", type=parse_banned_words, metavar="JSON")
    parser.add_argument("--constraint-ignore-spaces", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--tensor-parallel-size", "--tp", type=int, default=1)
    parser.add_argument("--device-ids", type=lambda s: tuple(int(x) for x in s.split(",")), default=())
    for flag, default in (("memory-budget-mib", 0), ("device-reserve-mib", 0),
                          ("memory-workspace-mib", 0), ("graph-reserve-mib", 256)):
        parser.add_argument("--" + flag, type=int, default=default)


def engine_kwargs(args):
    kwargs = dict(
        enforce_eager=args.eager, tensor_parallel_size=args.tensor_parallel_size, backend=args.backend,
        max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        enable_chunked_prefill=not args.disable_chunked_prefill,
        max_num_partial_prefills=args.max_num_partial_prefills,
        gpu_memory_utilization=args.gpu_mem_util,
        enable_prefix_cache=not args.no_prefix_cache,
        recurrent_prefix_cache_bytes=args.recurrent_prefix_cache_mb * 2**20,
        draft_window_size=args.draft_window_size,
        spec_model=args.spec_model, spec_num_tokens=args.spec_num_tokens,
        enable_constraints=args.enable_constraints,
        constraint_ignore_spaces=args.constraint_ignore_spaces,
        device_ids=args.device_ids or tuple(range(args.device, args.device + args.tensor_parallel_size)), memory_budget_bytes=args.memory_budget_mib * 2**20,
        device_memory_reserve_bytes=args.device_reserve_mib * 2**20,
        memory_workspace_bytes=args.memory_workspace_mib * 2**20,
        graph_memory_reserve_bytes=args.graph_reserve_mib * 2**20)
    if args.dtype:
        kwargs["dtype"] = args.dtype
    if args.block_size is not None:
        kwargs["kvcache_block_size"] = args.block_size
    if args.banned_words is not None:
        kwargs["banned_words"] = args.banned_words
    modules = []
    for item in args.lora_module:
        name, sep, path = item.partition("=")
        if not sep or not name or not path:
            raise SystemExit(f"--lora-module requires NAME=PATH, got {item!r}")
        modules.append((name, path))
    if modules:
        kwargs.update(enable_lora=True, max_loras=args.max_loras,
                      max_lora_rank=args.max_lora_rank, lora_modules=tuple(modules))
    return kwargs, modules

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
        if cfg.precision not in ("auto", "float16", "bfloat16"):
            parser.error("CLI precision must be auto, float16 or bfloat16")
        data = cfg.as_dict()
        aliases = {
            "precision": "dtype", "gpu_memory_utilization": "gpu_mem_util",
            "kvcache_block_size": "block_size", "num_kvcache_blocks": "kv_blocks",
            "enforce_eager": "eager",
        }
        inverted = {
            "enable_chunked_prefill": "disable_chunked_prefill",
            "enable_prefix_cache": "no_prefix_cache",
            "enable_thinking": "no_think", "web_ui": "no_ui",
            "enable_path_constraints": "no_path_constraints",
        }
        defaults = {aliases.get(k, k): v for k, v in data.items()
                    if k not in inverted and k not in ("model", "device_ids")}
        defaults.update({dest: not data[key] for key, dest in inverted.items()})
        defaults["model"] = cfg.model
        defaults["device"] = cfg.device_ids[0] if cfg.device_ids else 0
        defaults["device_ids"] = tuple(cfg.device_ids)
        defaults["dtype"] = None if cfg.precision == "auto" else cfg.precision
        defaults["kv_blocks"] = None if cfg.num_kvcache_blocks < 0 else cfg.num_kvcache_blocks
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
        cfg.apply_environment()
    args = parser.parse_args(argv)
    args.model = args.model_override or args.model
    if not args.model:
        parser.error("model directory is required (positional, --model or --config)")
    return args
