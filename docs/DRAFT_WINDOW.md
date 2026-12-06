# Draft-only Sliding Window and Ring KV

> 精简后的当前入口以 [README](../README.md) 为准：`python -m scripts.openai_server` 和 `python -m scripts.benchmark`（长上下文使用 `--lengths`）。归档工具与历史测试命令见 `backup/pre-simplify-20261206`；本文历史数据保留，不作本次重构验收证据。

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

CUDA block-draft graphs capture the full target context by default. Without a ring, the default includes a 2048-token narrow graph and a full graph. With an independent ring, one full target graph per batch bucket suffices by default; the draft bound remains `draft_window_size`, independent of the target bound. An explicit `FLASHENGINE_DFLASH_CTX_LADDER` can still choose narrow target buckets, and `FLASHENGINE_DFLASH_CTX_FULL=0` retains the legacy narrow-only behavior when a narrow bucket exists. Graph dispatch chooses the smallest *captured* target bound that covers every verify position, then a full graph if available. Existing backend-specific page limits and constraints remain in force; no new target-only decode path is introduced. CoreX and Ascend 310P now also request full target graph coverage by default (see below).

`FLASHENGINE_CUDA_DFLASH_RING_KERNEL=pack` (default): Triton directly loads modulo-addressed per-layer KV into FlashAttention's packed buffer, avoiding the all-layer chronological gather and dense masks. `gather` restores the earlier windowed gather for A/B. `direct` is an opt-in experimental split-KV Triton attention with FP32 partial maxima/sums and exact causal/noncausal window masks; it reads ring KV directly, without materializing a packed K/V buffer. It requires the CUDA FlashAttention draft path, GQA-compatible heads and head dimension <=256. Benchmark before enabling it in production.

`FLASHENGINE_SPEC_PROFILE=1` enables CUDA phase timing (requires CUDA Event external graph nodes for graph profiling). `runtime_snapshot()["spec_profile"]` reports separate mean milliseconds per graph/eager round for metadata host preparation, scatter, context-KV injection, draft proposals, target verify, and acceptance/device commit. Host readback includes waiting for the GPU, so it overlaps the GPU phase timings and must not be added to them. Eager CUDA-event intervals can include CPU launch gaps. Profiling is opt-in and perturbs throughput; use unprofiled runs for TPS. Non-CUDA graph event profiling is not implemented.

Host-side block-draft metadata uses CPU buffer views and skips EAGLE-only chain metadata and expanded target tables on non-paged-context backends. Target logical lengths and verify slots remain complete. Tests: `FLASHENGINE_TEST_CUDA_RING=1 python -m unittest discover -s tests -v` enables the optional CUDA kernel reference/replay test in addition to host tests.

### Local CUDA measurement (2026-12-05)

Qwen3-0.6B + Qwen3-0.6B-Dspark-fullvocab, RTX 4070 Laptop 8 GiB, BF16, BS=1, k=4, page=256, model length=8192, output=64, prefix cache off. Three repeats per length (direct: two). See `bench_results/long_context/dspark_graph_20261205-234956/` for raw local CSV/JSONL. Decode TPS, inputs 200 / 2000 / 4000 / 6000: baseline pre-graph-fix 92.02 / 37.78 / 20.43 / 22.21; full graph 91.16 / 83.16 / 68.23 / 60.95; window 512 pack 95.42 / 83.95 / 83.12 / 77.53; window 2048 pack 100.78 / 91.01 / 86.57 / 76.37; window 512 direct 110.64 / not measured / not measured / 85.39. New graph runs had 100% replay. This is a small sequential benchmark, not a production throughput guarantee. Ascend and CoreX hardware validation remains outstanding.

## CoreX and Ascend 310P long-context execution

CoreX uses the same full-target graph coverage policy as CUDA. With a configured draft ring, the default is one full-context graph per batch bucket; otherwise the default ladder captures 2048 and the configured full context. The existing environment controls still apply. CoreX uses IXFormer and the backend-independent dense ring gather; CUDA-specific Triton kernels are not used.

310P target and draft graph page limits are independent:
- The target graph page budget defaults to the configured maximum model length rounded to pages, retaining a 4096-page cap for legacy target PA. SplitFuse v2 uses the configured target page budget. \`FLASHENGINE_310P_SPEC_GRAPH_MAX_CONTEXT=40960\` restores a narrower target graph bound for A/B or hardware compatibility; the bound is rounded up to a page.
- The legacy draft kernel retains its existing per-layer hard page limit. With an independent draft ring, its graph table is sized by the physical ring and each layer's window rather than the target context. Sliding-window mask construction uses host NZ layout directly and skips copying an unchanged mask to a live fixed graph buffer.
- The ring still uses the existing paged/masked SplitFuse capability check. On a runtime without the legacy arbitrary-mask operator, the bounded dense draft path is used. No new target-only decoding fallback is added.
- Fixed-width target verification uses \`FLASHENGINE_310P_VERIFY_ATTENTION=auto\` by default: when SplitFuse v2 is available, it sends one complete page table and full KV length per request, with fixed CPU query lengths and a compressed causal mask. This removes per-query duplicated tables and requests multi-query attention. \`splitfuse\` requires v2; \`pa\` selects the legacy per-query PA path. The latter now expands the request page table once on device, uses a fixed destination for graph replay, and trims the eager table to the actual target context. The target history is never truncated to the draft window.
- Graph padding has coherent target cumulative lengths on 310P; the padded request uses reserved dummy storage, not a live request's KV.

The new CPU tests cover logical contexts through 131072 tokens, physical ring slots, legacy NZ mask equivalence, fixed target page table addresses and SplitFuse v2 argument routing with a mock operator. CoreX / 310P graph capture, graph tiling, attention numerical parity and TPS require device-specific acceptance testing. The expanded graph budget beyond the previous 40960-token policy is not a hardware validation claim. Existing hard draft/backend page limits and explicit context-limit policy remain unchanged.

## CUDA target verify Split-KV

For CUDA block-draft verification with FlashAttention, the default
\`FLASHENGINE_CUDA_VERIFY_ATTENTION=splitkv\` uses the original varlen
attention for target graph bounds <=2048 and paged multi-query
\`flash_attn_with_kvcache\` with 8 KV splits for larger bounds. Default
capture includes a 2048 bucket and the full target context; CUDA greedy
variants cover both buckets. Target KV and bottom-right causal masking
retain the full verified context. Draft ring capacity is unchanged.
The explicit \`varlen\` setting restores the original verify operator for
reference comparisons; neither option changes speculative verification
to ordinary decoding. CoreX and 310P operator selection is unchanged.

Local RTX 4070 Laptop, Qwen3-0.6B + DSpark-fullvocab, BF16, BS=1,
k=4, draft window=512, page=256, context limit=8192, output=128,
prefix cache off, three repeats, unprofiled (median TPS):
200: 111.09 -> 111.82; 2000: 96.11 -> 100.30;
4000: 79.52 -> 85.17; 6000: 75.38 -> 86.11.
All 24 timed requests used speculative graphs with zero target-only
rounds or preemptions. The new operator passed FP16/BF16 reference
attention tolerance tests with random noncontiguous page tables, mixed
sequence lengths, and graph replay. Different floating-point reduction
orders can change greedy tokens: complete token hashes matched at 200
but differed at 2000, 4000, and 6000 in this test. This is not a
bit-exact replacement. Full-context attention still costs more as
context grows. Other devices/models and long-context structured
requests need further validation.

## Shared target verify interface

All target verification rounds now set explicit verify metadata in Context
and call BackendBase.verify_attention after storing the current Q rows in
KV. Prefill and ordinary decode retain their separate attention paths.
VerifyAttentionPolicy is selected at engine initialization, with the
kernel, metadata layout, graph page budget, optional context ladder and
greedy graph support supplied by the backend rather than CUDA-specific
decisions in ModelRunner.

- CUDA: request page tables and lengths; block drafts use varlen up to
  a 2048 graph bound, then the existing 8-way Split-KV kernel. EAGLE3
  retains its varlen target kernel. No changes to draft refill.
- CoreX: request page tables and lengths; IXFormer varlen remains the
  default. Explicit FLASHENGINE_COREX_VERIFY_ATTENTION=paged selects an
  experimental multi-query IXFormer cache adapter, using the existing
  HND layout and graph API. No assumed CUDA num_splits argument.
  Its host contract is tested with stubs, not a real vendor kernel.
- Ascend 310P: existing SplitFuse v2 request layout or legacy PA
  per-query layout, with backend-owned graph page budget and compact
  eager tables. This does not implement a new native AscendC Split-KV
  operator. The old per-query page expansion remains for legacy PA.

All verify kernels preserve full target history and causal alignment.
The separate spec_verify_graph flag describes capture of the verify
operation; it does not change unrelated prefill/rope/GDN semantics.
Runtime snapshots include target_verify_kernel (configured policy,
not a per-bucket kernel counter) and target_verify_metadata.

After this refactor, CUDA DSpark 0.6B BF16 BS=1, k=4, window=512,
output=128, max context=8192, prefix cache disabled, 1 warmup and 2 timed
requests per input: median decode TPS 113.23 / 100.61 / 86.64 / 87.41
at 200 / 2000 / 4000 / 6000 tokens respectively. All 8 timed requests
used speculative graphs, with zero eager/target-only rounds and
preemptions. All 65 regressions passed including both CUDA kernel tests.
This is a repeat measurement, not an isolated architectural A/B.
CoreX and 310P hardware performance and accuracy remain unverified.

## CoreX and 310P Split-KV candidates (not hardware-tested)

The mirrored IXFormer SDK implementation at
https://dev.modelhub.org.cn/dylanyunlong/project_6/src/commit/5862708b328f4e6dd8107fca3281984e1bca38ca/ixformer_sdk/contrib/vllm_flash_attn/flash_attn_interface.py
flattens query rows before calling vllm_paged_attention, requires
16-token HND pages, and requires num_splits=0. The previous paged
adapter's request-level lengths were therefore insufficient. The
explicit paged mode now expands page tables once per round, with the
actual causal length for each query, not the final request length.
It uses the vendor's own partition dispatch.

CoreX modes (FLASHENGINE_COREX_VERIFY_ATTENTION):
- varlen: existing default.
- paged: native IXFormer per-query PA; requires block size 16.
- splitkv: new grouped paged Triton kernel, directly reading HND KV,
  grouping all verify rows and GQA heads, partitioning KV and merging
  FP32 online-softmax state. This is a candidate, not a measured speedup.
  Requires a CoreX Triton compiler supporting the used dot/loop primitives.
  No use of the unsupported IXFormer num_splits argument.

310P modes (FLASHENGINE_310P_VERIFY_ATTENTION):
- auto/splitfuse/pa: existing native operator selection.
- splitkv: explicit experimental DFlash/DSpark path, reads NZ pages
  by bounded tile, groups query rows and GQA heads, batches four
  independent KV partitions, combines FP32 online-softmax statistics.
  Uses torch_npu tensor operations and matmul, not a fused AscendC binary.
  NZ gather/reshape support, Cube precision, graph capture, workspace
  and performance are unverified. Do not assume it is faster than
  native SplitFuse; no duplicated persistent full-history KV pool.

Research: https://github.com/vllm-project/vllm-ascend/issues/21562
reports a 310P3 continuous-KV prototype, not an integrated paged
speculative verifier. The generic A2/A3 FIA operator cannot simply
be assumed to support 310P. The present implementation does not copy
the prototype's persistent per-layer contiguous KV.

Neither candidate limits Target history or introduces a target-only
decoding path. Operator modes are explicit startup choices. This change
was checked for Python syntax and Git whitespace only; no unit tests,
Triton compilation, or CoreX/310P hardware tests were run for this change.

## Verify execution and host overlap (2026-12-06)

The existing FA2 Split-KV verify operator and full target context are
unchanged. The shared block-draft runtime now stages auxiliary rows in
a stable request-owned buffer before token readback, retaining only the
accepted slice. A partial draft-prefix page has fixed storage and is
updated incrementally, rather than cloned/concatenated every round.
CUDA full-page prefix snapshots use pinned host copies with readiness
events checked on restore; the device copy is ordered on the existing
stream. Other backends retain their supported copy semantics. No next
verify starts before its dependencies are committed. Up to eight queued
requests can prepare immutable prefix hashes under a shared 32-block
budget. GDN verify snapshot hashing uses a request-lifetime cursor.

FLASHENGINE_CUDA_VERIFY_SAMPLER=flashinfer is an explicit target-sampling
option using top-k-first nucleus sampling; torch remains default. The
native RNG and tie/rounding behavior may differ. CoreX and 310P retain
existing sampling; no verified equivalent native API was established.
CUDA profiling separates verify_model, verify_lm_head, verify_sampling.
LM-head timing includes auxiliary row copy and optional constraint bias;
sampling timing includes associated filtering. No layer-wise attention
versus MLP breakdown yet.

Local DSpark BF16 BS1, W512, page256, context16384, prefix cache on,
output64, 75% engine budget, profiling enabled, two timed runs per
condition after warmup. Greedy TPS at 200/6000/16000: before
109.57/86.55/59.51, after 107.66/93.24/66.39. Temperature .7,
top-k20/top-p.95: before 93.69/73.25/52.74, after
100.04/83.84/57.38, native 107.93/77.28/58.81.
Native sampling reduced per-round stochastic sampling from
0.596/0.557/0.598 ms to 0.147/0.143/0.146 ms. Native throughput
is not consistently better; random outputs and acceptance vary.
Sequential runs and GPU clocks/temperature confound causal attribution.

All 72 regressions including CUDA kernel tests passed. Real DFlash and
DSpark four-request queue tests each prepared 19 prefix blocks during
one readback and replayed graphs (181 and 136 respectively), zero eager
or target-only rounds in these tests. A 1543-token follow-up reused six
256-token blocks, prefilled seven tokens, and generated the same 32
greedy tokens as the uncached request for each model. CoreX/310P
hardware not tested. No full multi-step scheduler or KV quantization.
Logs: ~/vllm-lab/flashengine-agent-test/verify-overlap-20261206/
