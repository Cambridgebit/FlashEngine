# Draft-only Sliding Window and Ring KV

## Usage

`draft_window_size=0` (default) preserves checkpoint attention and the existing cache layout. A positive value enables an independent bounded draft KV cache for DFlash and DSpark; EAGLE3 is rejected explicitly. The effective window is capped by `max_model_len` and must cover the speculative block. Native per-layer sliding windows are never widened, and native causality is preserved.

```bash
python -m scripts.openai_server /path/to/target \
  --backend ascend310p --spec-model /path/to/dflash \
  --max-model-len 32768 --max-num-seqs 1 \
  --draft-window-size 2048
```

The same flag is available in `scripts.benchmark` and `scripts.framework`. Python callers can pass `LLM(model, spec_model=draft, draft_window_size=2048)`. Unified JSON settings accept `"draft_window_size": 2048`.

## Invariants

- Target prefill, target KV allocation, verification width, logical positions, acceptance and commit remain on the original full-context path. There is no new target-only fallback.
- Draft layers read only a bounded tail. Dense backends gather chronological KV from modulo-addressed storage, then apply native causal/noncausal masks; 310P paged backends build independent bounded page tables and SplitFuse masks. Neither path uses target physical KV addresses for the windowed draft.
- Each live sequence owns one fixed ring slot, plus an isolated padding slot for graph capture/replay. Capacity covers the history window, page alignment and speculative scratch writes. Accepted target auxiliary features overwrite speculative data before it becomes readable history; rejected future positions are not part of the valid context.
- Long chunked prefills project only the still-relevant aligned tail. Prefix hits reconstruct draft state from hash-checked CPU auxiliary snapshots; if a required snapshot or recurrent checkpoint is missing, the scheduler shortens the hit and recomputes the missing target prefix. Snapshots are LRU-bounded to 1 GiB, and each live request retains at most one partial snapshot block.
- Cancel, finish and preemption release the draft slot and its transient metadata. The ring is allocated before target KV memory planning, and its resident memory is included in the budget. Ring memory is proportional to `(max_num_seqs + 1) * ring_capacity * draft_KV_bytes_per_token`; choose a realistic concurrency limit.

## Validation and tuning

Use the same model, prompts, output length, sampling parameters, speculative width and page size for A/B comparisons. Start with windows 0/512/1024/2048/4096, and lengths 2K/4K/8K/16K/32K. Inspect `runtime_snapshot()["spec"]` for `draft_window_size` and `draft_ring_capacity`, together with acceptance length, TPOT, graph replay/fallback and preemptions. Reducing the draft window can change proposal quality, so measure acceptance and greedy target-output parity; do not infer end-to-end speedup from the scan reduction alone.

CPU regression tests: `python -m unittest tests.test_draft_ring -v`. CUDA/CoreX/Ascend device-specific inference and graph performance must be measured on the corresponding hardware.

Design references: vLLM Ascend draft sliding-window design (https://vllm-ascend.atomgit.com/source/developer_guide/Design_Documents/speculative_kv_sliding_window.html); DeepInfer DFlash metadata (https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/model_executor/input_metadata/dflash.py); vLLM DFlashSlidingWindowManager (https://docs.vllm.ai/en/latest/api/vllm/v1/core/single_type_kv_cache_manager/).

## CUDA long-context graph coverage and kernel selection

CUDA block-draft graphs capture the full target context by default. Without a ring, the default includes a 2048-token narrow graph and a full graph. With an independent ring, one full target graph per batch bucket suffices by default; the draft bound remains `draft_window_size`, independent of the target bound. An explicit `FLASHENGINE_DFLASH_CTX_LADDER` can still choose narrow target buckets, and `FLASHENGINE_DFLASH_CTX_FULL=0` retains the legacy narrow-only behavior when a narrow bucket exists. Graph dispatch chooses the smallest *captured* target bound that covers every verify position, then a full graph if available. Existing backend-specific page limits and constraints remain in force; no new target-only decode path is introduced. Non-CUDA defaults are unchanged.

`FLASHENGINE_CUDA_DFLASH_RING_KERNEL=pack` (default): Triton directly loads modulo-addressed per-layer KV into FlashAttention's packed buffer, avoiding the all-layer chronological gather and dense masks. `gather` restores the earlier windowed gather for A/B. `direct` is an opt-in experimental split-KV Triton attention with FP32 partial maxima/sums and exact causal/noncausal window masks; it reads ring KV directly, without materializing a packed K/V buffer. It requires the CUDA FlashAttention draft path, GQA-compatible heads and head dimension <=256. Benchmark before enabling it in production.

`FLASHENGINE_SPEC_PROFILE=1` enables CUDA phase timing (requires CUDA Event external graph nodes for graph profiling). `runtime_snapshot()["spec_profile"]` reports separate mean milliseconds per graph/eager round for metadata host preparation, scatter, context-KV injection, draft proposals, target verify, and acceptance/device commit. Host readback includes waiting for the GPU, so it overlaps the GPU phase timings and must not be added to them. Eager CUDA-event intervals can include CPU launch gaps. Profiling is opt-in and perturbs throughput; use unprofiled runs for TPS. Non-CUDA graph event profiling is not implemented.

Host-side block-draft metadata uses CPU buffer views and skips EAGLE-only chain metadata and expanded target tables on non-paged-context backends. Target logical lengths and verify slots remain complete. Tests: `FLASHENGINE_TEST_CUDA_RING=1 python -m unittest discover -s tests -v` enables the optional CUDA kernel reference/replay test in addition to host tests.

### Local CUDA measurement (2026-12-05)

Qwen3-0.6B + Qwen3-0.6B-Dspark-fullvocab, RTX 4070 Laptop 8 GiB, BF16, BS=1, k=4, page=256, model length=8192, output=64, prefix cache off. Three repeats per length (direct: two). See `bench_results/long_context/dspark_graph_20261205-234956/` for raw local CSV/JSONL. Decode TPS, inputs 200 / 2000 / 4000 / 6000: baseline pre-graph-fix 92.02 / 37.78 / 20.43 / 22.21; full graph 91.16 / 83.16 / 68.23 / 60.95; window 512 pack 95.42 / 83.95 / 83.12 / 77.53; window 2048 pack 100.78 / 91.01 / 86.57 / 76.37; window 512 direct 110.64 / not measured / not measured / 85.39. New graph runs had 100% replay. This is a small sequential benchmark, not a production throughput guarantee. Ascend and CoreX hardware validation remains outstanding.
