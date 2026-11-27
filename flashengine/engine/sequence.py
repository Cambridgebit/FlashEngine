from copy import copy
from enum import Enum, auto
from itertools import count

from flashengine.sampling_params import SamplingParams


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    block_size = 256
    counter = count()

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams(),
                 lora_id: int = 0):
        self.seq_id = next(Sequence.counter)
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(token_ids)
        # 0 = 基座权重；1..max_loras = 适配器槽位（LoRAManager 注册时分配）。
        self.lora_id = lora_id
        self.num_cached_tokens = 0
        self.num_scheduled_tokens = 0
        self.is_prefill = True
        self.prefix_cache_hit_blocks = 0
        self._prefix_cache_hit_pending = 0
        self.prefill_query_tokens = 0
        self.prefill_splitfuse_used = False
        self.prefill_prefix_recomputed = False
        self.spec_cold = True
        self.draft_page_limit_reached = False
        self.draft_graph_limit_fallback = False
        # 多模态音频请求：audio = {"mel", "valid_frames", "audio_span", "num_audio_tokens"}；
        # audio_embeds 是音频塔编码缓存（设备侧），分块 prefill 时只编码一次；
        # 带音频的序列跳过前缀缓存——占位 token 相同但音频特征不同，命中会读到别人的 KV。
        self.audio = None
        self.audio_embeds = None
        self.skip_prefix_cache = False
        # 禁词约束的自动机状态：只由已生成 token 推进，不含提示词。
        self.constraint_state = 0
        self.constraint_base_state = 0
        self.constraint_committed = 0
        # 结构化约束（JSON Schema / 工具调用语法）：状态同样是"生成历史"的函数。
        self.path_constraint = None
        self.path_state = None
        self.path_committed = 0
        self.block_table = []
        self.temperature = sampling_params.temperature
        self.top_p = sampling_params.top_p
        self.top_k = sampling_params.top_k
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    def __len__(self):
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]

    @property
    def num_blocks(self):
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def __getstate__(self):
        last_state = self.last_token if not self.is_prefill else self.token_ids
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens,
                self.block_table, self.temperature, self.top_p, self.top_k, last_state,
                self.prefix_cache_hit_blocks, self._prefix_cache_hit_pending,
                self.prefill_query_tokens, self.prefill_splitfuse_used,
                self.prefill_prefix_recomputed, self.constraint_state,
                self.constraint_base_state, self.constraint_committed)

    def __setstate__(self, state):
        (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens,
         self.block_table, self.temperature, self.top_p, self.top_k, last_state,
         self.prefix_cache_hit_blocks, self._prefix_cache_hit_pending,
         self.prefill_query_tokens, self.prefill_splitfuse_used,
         self.prefill_prefix_recomputed, self.constraint_state,
         self.constraint_base_state, self.constraint_committed) = state
        if isinstance(last_state, list):
            self.token_ids = last_state
            self.last_token = self.token_ids[-1]
        else:
            self.token_ids = []
            self.last_token = last_state
        # 音频仅在本 rank 数据处理；TP=1 是本能力的前置条件（config 已门控）。
        self.audio = None
        self.audio_embeds = None
        self.skip_prefix_cache = False
