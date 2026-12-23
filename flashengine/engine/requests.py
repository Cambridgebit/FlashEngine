"""单一驱动线程使用的公开请求句柄、取消和快照接口。"""

import math
from flashengine.engine.sequence import Sequence, SequenceStatus
from flashengine.sampling_params import SamplingParams


class RequestCapacityError(RuntimeError):
    pass


class EngineRequests:
    def add_request(self, prompt, sampling_params, audio=None, lora_request=None,
                    constraint=None):
        """登记一条请求。

        audio 为多模态音频的预处理产物（`AsrProcessor.build` 的返回值去掉 input_ids），
        字段：`mel`（[num_mel_bins, frames] 的 CPU 张量/数组）、`valid_frames`（int，
        conv 前的有效帧数）、`audio_span`（(start, end)，占位 token 在 prompt 里的区间）、
        `num_audio_tokens`（= end - start）。带音频的请求跳过前缀缓存。

        lora_request 为 `flashengine.lora.LoRARequest`：只在启动时 `lora_modules`
        注册过的适配器可用，否则直接报错（不静默回落到基座）。

        constraint 为结构化约束（`flashengine.structured.PathConstraint`），需要引擎开启
        `enable_path_constraints`：掩码在主机侧按语法状态生成，图内采样会绕过它。
        """
        if getattr(self, "_closed", False):
            raise RuntimeError("引擎已关闭")
        if constraint is not None and not getattr(
                self.config, "enable_path_constraints", False):
            raise ValueError(
                "请求带结构化约束，但引擎未开启 enable_path_constraints；"
                "请用 enable_path_constraints=True 构造引擎")
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        if (not isinstance(prompt, (list, tuple)) or not prompt
                or any(isinstance(t, bool) or not isinstance(t, int)
                       or not 0 <= t < self.config.model_config.vocab_size for t in prompt)):
            raise ValueError("prompt 必须为非空文本或词表内的 token IDs")
        sp = sampling_params
        if (isinstance(sp.max_tokens, bool) or not isinstance(sp.max_tokens, int)
                or sp.max_tokens < 1 or isinstance(sp.temperature, bool)
                or not math.isfinite(sp.temperature) or sp.temperature < 0
                or isinstance(sp.top_p, bool) or not isinstance(sp.ignore_eos, bool)
                or not math.isfinite(sp.top_p) or not 0 < sp.top_p <= 1
                or isinstance(sp.top_k, bool) or not isinstance(sp.top_k, int) or sp.top_k < 0):
            raise ValueError("采样参数或 max_tokens 无效")
        if (self.config.tensor_parallel_size > 1 and self.config.spec_model
                and sp.temperature > 1e-10):
            raise ValueError("Experimental TP+DFlash requires greedy temperature=0")
        if len(prompt) + sp.max_tokens > self.config.max_model_len:
            raise ValueError("prompt + max_tokens 超过 max_model_len；请显式调整请求")
        capacity = len(self.scheduler.block_manager.blocks) * self.config.kvcache_block_size
        if len(prompt) + sp.max_tokens > capacity:
            raise RequestCapacityError("单请求超出实际 KV 容量；请减少上下文或输出长度")
        # Fixed-width speculative verification can temporarily write beyond
        # the requested completion budget. Reject impossible requests at
        # admission rather than preempting/re-prefilling them forever.
        if getattr(self.config, "spec_model", "") and sp.max_tokens > 1:
            width = self.config.spec_num_tokens + 1
            last_anchor = min(len(prompt) + sp.max_tokens - 1,
                              self.config.max_model_len - width)
            limit = getattr(self.config, "dflash_max_spec_context", 0)
            if limit and getattr(self.config, "spec_method", "") in ("dflash", "dspark"):
                last_anchor = min(last_anchor, limit - 1)
            if last_anchor >= len(prompt) + 1 and last_anchor + width - 1 > capacity:
                raise RequestCapacityError(
                    "Insufficient KV capacity for a full speculative round; "
                    "reduce context/output length or increase KV capacity."
                )
        if len(self.scheduler.waiting) + len(self.scheduler.running) >= self.config.max_pending_requests:
            raise RequestCapacityError("请求队列已满")
        if audio is not None:
            audio = self.validate_audio(audio, len(prompt))
        lora_id = 0
        if lora_request is not None:
            manager = getattr(self.model_runner, "lora", None)
            if manager is None:
                raise RuntimeError(
                    "该请求指定了 LoRA 适配器，但引擎未启用 LoRA（enable_lora=True）")
            lora_id = manager.slot_of(lora_request.lora_name)
        seq = Sequence(list(prompt), sp, lora_id=lora_id)
        if audio is not None:
            seq.audio = audio
            # 占位 token 序列相同不代表隐层相同（音频特征不同），不能被前缀缓存复用。
            seq.skip_prefix_cache = True
        if constraint is not None:
            seq.path_constraint = constraint
            seq.path_state = constraint.initial_state()
            seq.path_committed = 0
        self.scheduler.add(seq)
        return seq

    def roll_context(self, request, reserve: int = 512):
        """为已完成的 auto-continue 序列切出新尾部窗口并登记到调度器。"""
        max_len = int(self.config.max_model_len)
        reserve = min(max(int(reserve or 1), 1), max(max_len - 1, 1))
        prompt_cap = max(1, max_len - reserve)
        prompt_ids = list(request.token_ids[-prompt_cap:])
        if not prompt_ids:
            return None
        segment_max = max_len - len(prompt_ids)
        if segment_max < 1:
            return None
        seq = Sequence(prompt_ids, SamplingParams(
            temperature=request.temperature,
            max_tokens=segment_max,
            top_p=request.top_p,
            top_k=request.top_k,
            ignore_eos=request.ignore_eos,
        ), lora_id=request.lora_id)
        seq.prefix_cache_hit_blocks = request.prefix_cache_hit_blocks
        seq.prefill_query_tokens = request.prefill_query_tokens
        seq.prefill_splitfuse_used = request.prefill_splitfuse_used
        seq.prefill_prefix_recomputed = request.prefill_prefix_recomputed
        seq.constraint_base_state = getattr(request, "constraint_state", 0)
        seq.constraint_state = seq.constraint_base_state
        seq.constraint_committed = 0
        path_constraint = getattr(request, "path_constraint", None)
        if path_constraint is not None:
            seq.path_constraint = path_constraint
            seq.path_state = getattr(
                request, "path_state", path_constraint.initial_state())
            seq.path_committed = 0
        self.scheduler.add(seq)
        return seq

    @staticmethod
    def validate_audio(audio, prompt_len: int) -> dict:
        """规整多模态请求：audio_span 是 prompt 里 <|audio_pad|> 占位符的 [start, end)。"""
        start, end = (int(v) for v in audio["audio_span"])
        if not 0 <= start < end <= prompt_len:
            raise ValueError("audio_span 必须落在 prompt 的 token 区间内")
        normalized = dict(audio)
        normalized["audio_span"] = (start, end)
        normalized["num_audio_tokens"] = end - start
        return normalized

    def cancel_request(self, request):
        """须与 step 在同一线程串行调用；同时释放 partial prefill 和投机状态。"""
        seq_id = request.seq_id if isinstance(request, Sequence) else request
        scheduler = self.scheduler
        seq = next((s for s in (*scheduler.waiting, *scheduler.running) if s.seq_id == seq_id), None)
        if seq is None:
            return False
        self._on_preempt_release(seq)
        scheduler.block_manager.deallocate(seq)
        for queue in (scheduler.waiting, scheduler.running):
            try:
                queue.remove(seq)
            except ValueError:
                pass
        seq.status = SequenceStatus.FINISHED
        seq.finish_reason = "cancelled"
        return True

    def request_snapshot(self, seq, offset=0):
        """返回拥有独立存储的增量；句柄由调用方持有，引擎不积累已完成请求。"""
        if not 0 <= offset <= seq.num_completion_tokens:
            raise ValueError("增量 offset 无效")
        reason = getattr(seq, "finish_reason", "")
        if seq.is_finished and not reason:
            eos_ids = getattr(self.config, "eos_ids", ()) or (self.config.eos,)
            reason = ("stop" if not seq.ignore_eos and seq.last_token in eos_ids else "length")
        return {"request_id": seq.seq_id,
                "token_ids": seq.token_ids[seq.num_prompt_tokens + offset:],
                "prompt_tokens": seq.num_prompt_tokens,
                "completion_tokens": seq.num_completion_tokens,
                "finished": seq.is_finished, "finish_reason": reason}
