import argparse
from collections import namedtuple
from itertools import islice
import json
import time

from tqdm import tqdm

from scripts.cli import add_engine_arguments, parse_args
import random

def load_prompts(path, category, num, seed):
    prompts = []
    with open(path, encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            item = json.loads(line)
            item_category = item.get("category")
            if category == "all" or item_category is None or item_category == category:
                prompts.append(item["turns"][0])
    if not prompts:
        raise SystemExit(f"No prompts found in {path} (category={category}).")
    if seed >= 0:
        random.Random(seed).shuffle(prompts)
    return prompts[:num] if num > 0 else prompts


def percentile(values, percent):
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100.0
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


BenchRow = namedtuple(
    "BenchRow", "output_tokens engine_tokens ttft_s wall_s repeat")


def run_seqs(llm, requests):
    """通过公开请求接口提交一批请求；轮询只读计数，不做 token 列表切片。"""
    seqs = [llm.add_request(prompt, sampling, lora_request=lora)
            for prompt, sampling, lora in requests]
    first = {seq.seq_id: None for seq in seqs}
    seen = {seq.seq_id: 0 for seq in seqs}
    t0 = time.perf_counter()
    while not llm.is_finished():
        llm.step()
        now = time.perf_counter()
        for seq in seqs:
            done = seq.num_completion_tokens
            if done > seen[seq.seq_id]:
                if first[seq.seq_id] is None:
                    first[seq.seq_id] = now - t0
                seen[seq.seq_id] = done
    wall = time.perf_counter() - t0
    output_counts, engine_counts = [], []
    eos = llm.eos_token_id
    for seq in seqs:
        engine_counts.append(seq.num_completion_tokens)
        # 兼容历史统计：主输出计数不含主 EOS；固定长度口径另读 engine_counts。
        visible = sum(t != eos for t in islice(seq.token_ids, seq.num_prompt_tokens, None))
        output_counts.append(visible)
    return output_counts, engine_counts, [first[seq.seq_id] for seq in seqs], wall


def request_progress(n, ttft, wall):
    if n >= 2:
        tpot_ms = (wall - ttft) / (n - 1) * 1000
        return f"TPOT={tpot_ms:.1f}ms/tok  TTFT={ttft * 1000:.1f}ms"
    return f"TPOT=n/a  TTFT={ttft * 1000:.1f}ms"


def print_graph_stats(label, stats, fallback_key):
    fallback = stats[fallback_key]
    total = stats["replay"] + fallback
    fields = {"captures_ok": stats["capture_success"],
              "captures_failed": stats["capture_failure"],
              "replays": stats["replay"], fallback_key: fallback,
              "replay_rate": f"{stats['replay'] / total if total else 0:.1%}",
              "bucket_hits": stats["bucket_hits"]}
    if "sampling_fallbacks" in stats:
        fields["sampling_fallbacks"] = stats["sampling_fallbacks"]
    print(f"{label} = " + ", ".join(f"{key}={value}" for key, value in fields.items()))


CORPUS = ("A distributed inference service stores key and value states for each request. "
          "It schedules work in batches and measures latency, throughput, and memory usage. "
          "Explain the design tradeoffs using concrete examples and careful reasoning. ")


def positive_list(text):
    try:
        values = [int(x.strip()) for x in text.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated positive integers") from exc
    if not values or any(x <= 0 for x in values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("values must be positive and unique")
    return values


def build_prompt(tokenizer, length):
    """保持 chat 模板与生成提示，填充后精确达到指定 token 数。"""
    marker = "BENCHMARK_CONTENT_MARKER_98127631"
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": marker}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
    if rendered.count(marker) != 1:
        raise ValueError("chat template must contain the marker exactly once")
    before, after = rendered.split(marker)
    prefix = tokenizer.encode(before, add_special_tokens=False)
    suffix = tokenizer.encode(after, add_special_tokens=False)
    question = tokenizer.encode("\nSummarize the passage in detail with examples.\n",
                                add_special_tokens=False)
    data = tokenizer.encode(CORPUS, add_special_tokens=False)
    remaining = length - len(prefix) - len(suffix) - len(question)
    if remaining < 0 or not data:
        raise ValueError(f"prompt length {length} too short for chat template")
    middle = (data * ((remaining + len(data) - 1) // len(data)))[:remaining]
    return prefix + middle + question + suffix


def measure(llm, prompt, output_tokens):
    from flashengine import SamplingParams
    params = SamplingParams(temperature=0.0, max_tokens=output_tokens, ignore_eos=True)
    llm.reset_measurement_stats()
    preempt0 = llm.preemption_count
    llm.synchronize()
    t0 = time.perf_counter()
    seq = llm.add_request(prompt, params)
    first = None
    while not llm.is_finished():
        llm.step()
        if first is None and seq.num_completion_tokens:
            first = time.perf_counter()
    llm.synchronize()
    end = time.perf_counter()
    n = seq.num_completion_tokens
    snapshot = llm.runtime_snapshot()
    spec = snapshot["spec"]
    graph = snapshot["graph"]
    rounds = spec.get("rounds", 0)
    ttft = (first - t0) if first is not None else None
    decode = end - first if first is not None else None
    tpot = decode / (n - 1) if decode is not None and n > 1 else None
    replay = graph.get("replay", 0)
    eager = graph.get("eager_rounds", graph.get("fallback", 0))
    return {
        "input_tokens": len(prompt), "output_tokens": n,
        "ttft_ms": ttft * 1000 if ttft is not None else None,
        "tpot_ms": tpot * 1000 if tpot is not None else None,
        "decode_tps": 1 / tpot if tpot and tpot > 0 else None,
        "request_tps": n / (end - t0) if end > t0 else None,
        "elapsed_ms": (end - t0) * 1000,
        "E": spec.get("committed", 0) / rounds if rounds else None,
        "spec_rounds": rounds, "spec_committed": spec.get("committed", 0),
        "graph_mode": snapshot["mode"], "graph_replays": replay,
        "eager_rounds": eager, "graph_fallbacks": graph.get("fallback", 0),
        "context_fallbacks": graph.get("ctx_fallbacks", 0),
        "context_limited_rounds": graph.get("context_limited_rounds", 0),
        "draft_page_limit_rounds": graph.get("draft_page_limit_rounds", 0),
        "graph_replay_rate": replay / (replay + eager) if replay + eager else None,
        "preemptions": llm.preemption_count - preempt0,
        "cached_prompt_tokens": seq.num_cached_tokens,
        "prefill_hit_blocks": seq.prefix_cache_hit_blocks,
        "prefill_query_tokens": seq.prefill_query_tokens,
        "draft_page_limit_reached": seq.draft_page_limit_reached,
        "draft_graph_limit_fallback": seq.draft_graph_limit_fallback,
    }

def run_long_context(llm, args):
    if max(args.lengths) + args.max_tokens > llm.config.max_model_len:
        raise ValueError("The longest prompt and output exceed max_model_len")
    if args.max_tokens < 1 or args.num_repeats < 1 or args.warmup < 0:
        raise ValueError("Invalid output length or benchmark repeats")
    for length in args.lengths:
        prompt = build_prompt(llm.tokenizer, length)
        for _ in range(args.warmup):
            measure(llm, prompt, args.max_tokens)
        results = [measure(llm, prompt, args.max_tokens) for _ in range(args.num_repeats)]
        for repeat, result in enumerate(results):
            result.update(model=args.model, backend=args.backend, spec_model=args.spec_model,
                          draft_window_size=args.draft_window_size, block_size=llm.config.kvcache_block_size,
                          repeat=repeat)
            line = json.dumps(result, ensure_ascii=False)
            print(line, flush=True)
            if args.output:
                with open(args.output, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
        rates = [r["decode_tps"] for r in results if r["decode_tps"] is not None]
        print(f"input={length} median_decode_tps={percentile(rates, 50):.2f}", flush=True)


def _build_parser():
    parser = argparse.ArgumentParser(
        description="Serial TPS/TTFT benchmark compatible with vllm bench serve.")
    parser.add_argument("model", nargs="?")
    parser.add_argument("--questions", default="bench_data/question.jsonl")
    parser.add_argument("--category", default="coding")
    parser.add_argument("--num-prompts", type=int, default=10)
    parser.add_argument("--num-repeats", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--ignore-eos", action="store_true",
                        help="忽略 EOS，固定生成到 max_tokens（纯解码性能口径）")
    # 多 LoRA：可重复传入 NAME=PATH；请求按轮转分配适配器（0=基座也参与的话用 base）。
    add_engine_arguments(parser)
    parser.add_argument("--output", help="Append long-context measurements to a JSONL file")
    parser.add_argument("--lengths", type=positive_list, help="Fixed prompt token lengths, e.g. 200,2000,4000,6000")
    return parser


def _benchmark_args_from_settings(parser, settings, options=None):
    """Framework 直接提供 RuntimeSettings 时，仅补齐基准专属参数。"""
    args = parser.parse_args([])
    args.model = settings.model
    args.backend = settings.backend
    args.spec_model = settings.spec_model
    args.draft_window_size = settings.draft_window_size
    args.temperature = settings.temperature
    args.top_p = settings.top_p
    args.top_k = settings.top_k
    args.no_think = not settings.enable_thinking
    args.max_tokens = settings.max_tokens
    args.questions = getattr(options, "questions", None) or "bench_data/question.jsonl"
    args.category = getattr(options, "category", None) or "coding"
    value = getattr(options, "num_prompts", None)
    args.num_prompts = 10 if value is None else value
    value = getattr(options, "num_repeats", None)
    args.num_repeats = 1 if value is None else value
    value = getattr(options, "seed", None)
    args.seed = 0 if value is None else value
    value = getattr(options, "warmup", None)
    args.warmup = 5 if value is None else value
    args.ignore_eos = bool(getattr(options, "ignore_eos", False))
    args.output = getattr(options, "output", None)
    args.lengths = getattr(options, "lengths", None)
    return args


def main(argv=None, *, settings=None, options=None):
    parser = _build_parser()
    if settings is None:
        args = parse_args(parser, argv)
    else:
        args = _benchmark_args_from_settings(parser, settings, options)


    # 先给一行反馈：torch/torch_npu 导入在板卡上需 ~20s，期间没有任何输出。
    print("[FlashEngine] Importing runtime (torch / torch_npu / transformers, "
          "may take ~20s on Ascend boards) ...", flush=True)

    if settings is None:
        from scripts.cli import settings_from_cli_args
        settings = settings_from_cli_args(args)
    settings.apply_environment()
    from flashengine import SamplingParams
    from flashengine.runtime import create_engine
    qs = None if args.lengths else load_prompts(args.questions, args.category, args.num_prompts, args.seed)
    thinking = "off" if args.no_think else "on(default)"

    lora_modules = list(settings.lora_modules)
    llm = create_engine(settings)
    if args.lengths:
        try:
            run_long_context(llm, args)
        finally:
            llm.close()
        return
    cfg = llm.config
    lora_requests = []
    if lora_modules:
        from flashengine.lora.config import LoRARequest
        lora_requests = [
            LoRARequest(lora_name=name, lora_path=path)
            for name, path in lora_modules
        ]
    pcache = "on" if cfg.enable_prefix_cache else "off"
    spec = (f"spec({cfg.spec_method},k={cfg.spec_num_tokens})"
            if args.spec_model else "decode")
    if cfg.draft_window_size:
        spec += f",draft_window={cfg.draft_window_size}"
    chunked = (
        f"on(budget={cfg.max_num_batched_tokens},partial={cfg.max_num_partial_prefills})"
        if cfg.enable_chunked_prefill else "off"
    )
    lora_desc = (f" | lora={len(lora_requests)} adapters "
                 f"({','.join(name for name, _ in lora_modules)})"
                 if lora_requests else " | lora=off")
    print(f"prompts: {len(qs)} (category={args.category}, seed={args.seed}) "
          f"x repeats={args.num_repeats} | mode={spec} | prefix_cache={pcache} | "
          f"chunked_prefill={chunked} | "
          f"max_tokens={args.max_tokens} | temp={args.temperature:g} | "
          f"top_p={args.top_p:g} | top_k={args.top_k} | thinking={thinking} | "
          f"ignore_eos={'on' if args.ignore_eos else 'off'}{lora_desc} | "
          f"protocol=vllm-bench-serve-compatible\n",
          flush=True)

    graph_stats = None
    spec_graph_stats = None
    draft_prefix_stats = None
    try:
        sp = SamplingParams(
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            top_p=args.top_p,
            top_k=args.top_k,
            ignore_eos=args.ignore_eos,
        )

        def chat(q):
            think_kwargs = {"enable_thinking": False} if args.no_think else {}
            text = llm.tokenizer.apply_chat_template(
                [{"role": "user", "content": q}],
                add_generation_prompt=True, tokenize=False, **think_kwargs)
            return llm.tokenizer.encode(text)

        for _ in range(args.warmup):
            warm_lora = lora_requests[0] if lora_requests else None
            run_seqs(llm, [(chat(qs[0]), sp, warm_lora)])

        llm.reset_measurement_stats()
        spec_stats = None
        k_stat = cfg.spec_num_tokens

        rows = []
        prompt_lens = []
        t_bench = time.perf_counter()
        with tqdm(total=len(qs) * args.num_repeats, desc="bench", unit="req",
                  dynamic_ncols=True) as pbar:
            for q in qs:
                tokens_in = chat(q)
                for rep in range(args.num_repeats):
                    prompt_lens.append(len(tokens_in))
                    lora = (lora_requests[len(rows) % len(lora_requests)]
                            if lora_requests else None)
                    outputs, engines, ttfts, wall = run_seqs(
                        llm, [(tokens_in, sp, lora)])
                    n = outputs[0]
                    ttft = ttfts[0] or 0.0
                    rows.append(BenchRow(n, engines[0], ttft, wall, rep))
                    pbar.set_postfix_str(request_progress(n, ttft, wall))
                    pbar.update(1)
        bench_wall = time.perf_counter() - t_bench
        runtime = llm.runtime_snapshot()
        if runtime["spec"]["enabled"]:
            spec_graph_stats = runtime["graph"]
            spec_stats = {**runtime["spec"], "pos": runtime["spec"]["positions"]}
        else:
            graph_stats = None if cfg.enforce_eager else runtime["graph"]
        draft_prefix_stats = (
            runtime["draft_prefix"] if cfg.spec_is_block_draft else None
        )
        pstats = runtime["cache"]
        recurrent_prefix_stats = (runtime["recurrent"]["prefix_cache"]
                                  if runtime.get("recurrent") else None)
    finally:
        llm.close()

    total_tok = sum(r.output_tokens for r in rows)
    total_engine_tok = sum(r.engine_tokens for r in rows)
    total_input_tok = sum(prompt_lens)
    request_wall = sum(r.wall_s for r in rows)
    decode_tok = sum(max(r.output_tokens - 1, 0) for r in rows)
    decode_wall = sum(max(r.wall_s - r.ttft_s, 0.0) for r in rows)
    host_overhead = max(bench_wall - request_wall, 0.0)
    ttfts = [r.ttft_s for r in rows]
    ttft_avg = sum(ttfts) / len(ttfts)
    ttft_med = percentile(ttfts, 50)
    tps = total_tok / bench_wall if bench_wall else 0.0
    tpot_s = [(r.wall_s - r.ttft_s) / (r.output_tokens - 1)
              for r in rows if r.output_tokens >= 2]
    tpot_ms_values = [v * 1000 for v in tpot_s]
    tpot_ms = sum(tpot_ms_values) / len(tpot_ms_values) if tpot_ms_values else 0.0
    e2el = [r.wall_s for r in rows]
    print("\n============ Benchmark Result ============")
    print(f"Successful requests:                 {len(rows)}")
    print(f"Benchmark duration (s):              {bench_wall:.2f}")
    print(f"Total input tokens:                  {total_input_tok}")
    print(f"Total generated tokens:              {total_tok} (engine output: {total_engine_tok}, "
          f"EOS removed: {total_engine_tok - total_tok})")
    print(f"Request throughput (req/s):          {len(rows) / bench_wall if bench_wall else 0.0:.2f}")
    print(f"Input token throughput (tok/s):      {total_input_tok / bench_wall if bench_wall else 0.0:.2f}")
    print(f"Output token throughput (tok/s):     {tps:.2f}")
    print(f"Total token throughput (tok/s):      "
          f"{(total_input_tok + total_tok) / bench_wall if bench_wall else 0.0:.2f}")
    print("---------------Time to First Token----------------")
    print(f"Mean TTFT (ms):                      {ttft_avg * 1000:.2f}")
    print(f"Median TTFT (ms):                    {ttft_med * 1000:.2f}")
    print(f"P99 TTFT (ms):                       {percentile(ttfts, 99) * 1000:.2f}")
    print("-----Time per Output Token (excl. 1st token)------")
    print(f"Mean TPOT (ms):                      {tpot_ms:.2f}")
    print(f"Median TPOT (ms):                    {percentile(tpot_ms_values, 50):.2f}")
    print(f"P99 TPOT (ms):                       {percentile(tpot_ms_values, 99):.2f}")
    print("----------------End-to-end Latency-----------------")
    print(f"Mean E2EL (ms):                      {sum(e2el) / len(e2el) * 1000:.2f}")
    print(f"Median E2EL (ms):                    {percentile(e2el, 50) * 1000:.2f}")
    print(f"P99 E2EL (ms):                       {percentile(e2el, 99) * 1000:.2f}")
    print("================ Engine Details ===================")
    print(f"Prompt length (tokens):              avg={total_input_tok / len(prompt_lens):.1f}, "
          f"min={min(prompt_lens)}, max={max(prompt_lens)}")
    print(f"Output length (tokens):              avg={total_tok / len(rows):.1f}, "
          f"min={min(r.output_tokens for r in rows)}, max={max(r.output_tokens for r in rows)}")
    print(
        "Request-wall throughput = "
        f"{total_tok / request_wall if request_wall else 0.0:.1f} tok/s   "
        f"Benchmark host overhead = {host_overhead:.3f} s"
    )
    print(
        "Steady-state decode throughput = "
        f"{decode_tok / decode_wall if decode_wall else 0.0:.1f} tok/s   "
        f"({decode_tok} tokens / {decode_wall:.2f} s after first-token latency)"
    )
    if graph_stats is not None:
        print_graph_stats("Decode graph runtime", graph_stats, "fallback")
    if spec_graph_stats is not None:
        print_graph_stats("Spec graph runtime", spec_graph_stats, "eager_rounds")
    if args.num_repeats > 1:
        cold = [r.ttft_s for r in rows if r.repeat == 0]
        warm = [r.ttft_s for r in rows if r.repeat > 0]
        if args.warmup > 0 and len(cold) > 1:
            cold = cold[1:]
        if cold:
            print(f"TTFT cold (rep=0, n={len(cold)}) = {sum(cold) / len(cold) * 1000:.1f} ms")
        if warm:
            print(f"TTFT warm (rep>0, n={len(warm)}) = {sum(warm) / len(warm) * 1000:.1f} ms")
    print(f"Prefix cache = {pcache}  "
          f"(requests={pstats['requests']}, prefix_hits={pstats['prefix_hits']}, "
          f"hit_rate={pstats['hit_rate']:.1%}, cached_blocks={pstats['cached_blocks']}, "
          f"new_blocks={pstats['new_blocks']})")
    if draft_prefix_stats is not None:
        print("Draft prefix snapshots = "
              f"saved={draft_prefix_stats['saved']}, "
              f"restored={draft_prefix_stats['restored']}, "
              f"evicted={draft_prefix_stats['evicted']}, "
              f"host_memory={draft_prefix_stats['bytes'] / (1 << 20):.1f} MiB")
    if recurrent_prefix_stats is not None:
        print("Recurrent prefix snapshots = "
              f"saved={recurrent_prefix_stats['saved']}, "
              f"restored={recurrent_prefix_stats['restored']}, "
              f"evicted={recurrent_prefix_stats['evicted']}, "
              f"host_memory={recurrent_prefix_stats['bytes'] / (1 << 20):.1f} MiB")
    if spec_stats is not None and spec_stats["rounds"]:
        rounds = spec_stats["rounds"]
        accepted = spec_stats["committed"] - rounds   # Σ 每轮接受 draft 数（提交数 - bonus）
        k = k_stat
        print(f"Acceptance length (E) = {spec_stats['committed'] / rounds:.3f}   "
              f"(avg committed/round = 1 bonus + accepted/rounds)")
        print(f"Token acceptance rate = {accepted / (rounds * k):.1%}   "
              f"(accepted {accepted} / drafted {rounds * k})")
        print("Per-position acceptance = "
              + " / ".join(f"{p / rounds:.1%}" for p in spec_stats["pos"]))
    print("===================================================")


if __name__ == "__main__":
    main()
