'Qwen3-ASR-1.7B（`model_type=qwen3_asr`）目标模型：音频塔 + 多模态投影 + Qwen3 文本骨干。'
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from flashengine.layers.embed_head import ParallelLMHead
from flashengine.models.qwen3 import (
    PACKED_MODULES_MAPPING,
    Qwen3Model,
)
from flashengine.utils.loader import default_weight_loader
AUDIO_PAD_ID = 151676
AUDIO_START_ID = 151669
AUDIO_END_ID = 151670


class SinusoidsPositionEmbedding(nn.Module):
    '加性正弦位置表 `[length, channels]`（Whisper 式，非学习参数）。'
    def __init__(self, length: int, channels: int, max_timescale: int = 10000) -> None:
        super().__init__()
        if channels % 2 != 0:
            raise ValueError("SinusoidsPositionEmbedding 需要偶数 channels")
        self.length = length
        self.channels = channels
        self.max_timescale = max_timescale
        self.register_buffer(
            "positional_embedding", self._build(length, channels, max_timescale),
            persistent=False,
        )
    @staticmethod
    def _build(length: int, channels: int, max_timescale: int) -> torch.Tensor:
        log_timescale_increment = np.log(max_timescale) / (channels // 2 - 1)
        inv_timescales = torch.exp(
            -log_timescale_increment * torch.arange(channels // 2).float()
        )
        scaled_time = torch.arange(length)[:, np.newaxis] * inv_timescales[np.newaxis, :]
        return torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1)
    def forward(self, seqlen: int) -> torch.Tensor:
        return self.positional_embedding[:seqlen, :]


def _window_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    '单个窗口内的非因果全连接注意力（q/k/v: `[1, heads, len, head_dim]`）。'
    attn = torch.matmul(q, k.transpose(-1, -2)) * scale
    attn = torch.softmax(attn, dim=-1, dtype=torch.float32).to(q.dtype)
    return torch.matmul(attn, v)


class Qwen3ASRAudioAttention(nn.Module):
    '音频塔多头注意力：**每个窗口内**全连接、非因果（非因果 = 不做 causal mask）。'
    def __init__(self, config) -> None:
        super().__init__()
        self.embed_dim = config.d_model
        self.num_heads = config.encoder_attention_heads
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(
                f"d_model ({self.embed_dim}) 必须能被子数 encoder_attention_heads"
                f" ({self.num_heads}) 整除"
            )
        self.head_dim = self.embed_dim // self.num_heads
        self.scaling = self.head_dim ** -0.5
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
    def forward(self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        q = self.q_proj(hidden_states).view(seq_length, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(seq_length, self.num_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(seq_length, self.num_heads, self.head_dim)
        q = q.transpose(0, 1).unsqueeze(0)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        attn_outputs = [
            _window_attention(qq, kk, vv, self.scaling)
            for qq, kk, vv in zip(
                torch.split(q, lengths, dim=2),
                torch.split(k, lengths, dim=2),
                torch.split(v, lengths, dim=2),
            )
        ]
        # 逐窗拼接：各窗长度不同，必须在序列维（dim=2）cat；HF 的 eager 路径先
        attn_output = torch.cat(attn_outputs, dim=2)  # [1, H, N, D]
        attn_output = attn_output.transpose(1, 2)
        attn_output = attn_output.reshape(seq_length, -1).contiguous()
        return self.out_proj(attn_output)


class Qwen3ASRAudioEncoderLayer(nn.Module):
    """音频塔单层：pre-LN 注意力 + 残差，pre-LN FFN + 残差（fp16 输出 clamp）。"""
    def __init__(self, config) -> None:
        super().__init__()
        self.embed_dim = config.d_model
        self.self_attn = Qwen3ASRAudioAttention(config)
        # 注意：checkpoint 里这两个 LayerNorm **带 bias**，不能用 RMSNorm 替代。
        self.self_attn_layer_norm = nn.LayerNorm(self.embed_dim)
        self.fc1 = nn.Linear(self.embed_dim, config.encoder_ffn_dim)
        self.fc2 = nn.Linear(config.encoder_ffn_dim, self.embed_dim)
        self.final_layer_norm = nn.LayerNorm(self.embed_dim)
    def forward(self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states = self.self_attn(hidden_states, cu_seqlens)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.fc1(hidden_states)
        hidden_states = F.gelu(hidden_states)
        hidden_states = self.fc2(hidden_states)
        hidden_states = residual + hidden_states
        # 310P 强制 fp16：HF 同款 clamp，避免 fp16 溢出成 inf。
        if hidden_states.dtype == torch.float16:
            clamp_value = torch.finfo(hidden_states.dtype).max - 1000
            hidden_states = torch.clamp(
                hidden_states, min=-clamp_value, max=clamp_value)
        return hidden_states


def _post_cnn_length(lengths: torch.Tensor) -> torch.Tensor:
    """三次 (k=3,s=2,p=1) 卷积后的长度；零长度输入保持 0（与 HF 同式）。"""
    for _ in range(3):
        lengths = torch.where(
            lengths > 0, (lengths - 1) // 2 + 1, torch.zeros_like(lengths))
    return lengths


def feat_extract_output_lengths(input_lengths: torch.Tensor, n_window: int = 50) -> torch.Tensor:
    'HF `_get_feat_extract_output_lengths`：音频帧数 → 音频 token 数。'
    chunk_len = n_window * 2
    extra = (chunk_len + 7) // 8
    input_lengths_leave = input_lengths % chunk_len
    feat_lengths = (input_lengths_leave - 1) // 2 + 1
    return ((feat_lengths - 1) // 2 + 1 - 1) // 2 + 1 + (input_lengths // chunk_len) * extra


class Qwen3ASRAudioEncoder(nn.Module):
    """Whisper 风格音频塔：conv 下采样 + 正弦位置 + N 层窗口注意力 + ln_post。"""
    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        embed_dim = config.d_model
        self.embed_dim = embed_dim
        self.num_mel_bins = config.num_mel_bins
        self.n_window = config.n_window
        self.n_window_infer = config.n_window_infer
        chunk_len = self.n_window * 2
        freq_bins = chunk_len  # 占位，下面按 num_mel_bins 计算，避免歧义
        freq_bins = self.num_mel_bins
        for _ in range(3):
            freq_bins = (freq_bins + 1) // 2
        self.num_freq_bins = freq_bins
        self.time_steps = (chunk_len + 7) // 8
        self.downsample_hidden_size = config.downsample_hidden_size
        self.conv2d1 = nn.Conv2d(1, config.downsample_hidden_size, 3, 2, padding=1)
        self.conv2d2 = nn.Conv2d(
            config.downsample_hidden_size, config.downsample_hidden_size, 3, 2, padding=1)
        self.conv2d3 = nn.Conv2d(
            config.downsample_hidden_size, config.downsample_hidden_size, 3, 2, padding=1)
        self.conv_out = nn.Linear(
            config.downsample_hidden_size * freq_bins, embed_dim, bias=False)
        self.positional_embedding = SinusoidsPositionEmbedding(
            config.max_position_embeddings, embed_dim)
        self.layers = nn.ModuleList(
            [Qwen3ASRAudioEncoderLayer(config) for _ in range(config.encoder_layers)])
        self.ln_post = nn.LayerNorm(embed_dim)
    def _cu_seqlens(
        self,
        chunk_lengths: torch.Tensor,
        feature_lens: torch.Tensor,
    ) -> torch.Tensor:
        """按样本把压平序列切成 ≤window_aftercnn 的窗口，返回 int32 累计边界。"""
        aftercnn_lens = feat_extract_output_lengths(feature_lens, self.n_window)
        feature_lens_after_cnn = feat_extract_output_lengths(
            chunk_lengths, self.n_window)
        max_len_after_cnn = feature_lens_after_cnn.max().item()
        window_aftercnn = max_len_after_cnn * (
            self.n_window_infer // (self.n_window * 2))
        if window_aftercnn <= 0:
            raise ValueError(
                f"非法注意力窗口 window_aftercnn={window_aftercnn}"
                f"（n_window_infer={self.n_window_infer}, n_window={self.n_window}）")
        cu_chunk_lens = [0]
        for cnn_len in aftercnn_lens.tolist():
            cu_chunk_lens += [window_aftercnn] * (cnn_len // window_aftercnn)
            remainder = cnn_len % window_aftercnn
            if remainder != 0:
                cu_chunk_lens += [remainder]
        # 常量张量在 CPU 建好再搬设备（310P 旧驱动对 NPU 侧构造更敏感）。
        return torch.tensor(cu_chunk_lens, dtype=torch.int64).to(
            feature_lens.device).cumsum(-1, dtype=torch.int32)
    def forward(
        self,
        input_features: torch.Tensor,
        input_features_mask: torch.Tensor,
    ) -> torch.Tensor:
        '`input_features`: `[B,128,T_padded]`（T 为 chunk_len 整数倍，右侧补零）；'
        if input_features.dim() != 3:
            raise ValueError(
                f"input_features 期望 [B, mel, T]，收到 {tuple(input_features.shape)}")
        batch_size, num_mel_bins, padded_feature_length = input_features.shape
        chunk_len = self.n_window * 2
        if padded_feature_length % chunk_len != 0:
            raise ValueError(
                f"mel 帧数必须是 n_window*2={chunk_len} 的整数倍，"
                f"收到 {padded_feature_length}")
        num_chunks = padded_feature_length // chunk_len
        input_features = input_features.to(self.conv2d1.weight.dtype)
        # 长度和窗口边界仅供主机调度，避免 310P 上整数 FloorDiv AICPU 算子。
        input_features_mask = input_features_mask.to(device="cpu", dtype=torch.long)
        feature_lens = input_features_mask.sum(-1)
        chunk_lengths = (
            input_features_mask
            .view(batch_size, num_chunks, chunk_len)
            .sum(dim=-1)
            .reshape(-1)
        )
        cu_seqlens = self._cu_seqlens(chunk_lengths, feature_lens)
        chunked = (
            input_features
            .view(batch_size, num_mel_bins, num_chunks, chunk_len)
            .permute(0, 2, 1, 3)
            .reshape(batch_size * num_chunks, 1, num_mel_bins, chunk_len)
        )
        conv_out = F.gelu(self.conv2d1(chunked))
        conv_out = F.gelu(self.conv2d2(conv_out))
        conv_out = F.gelu(self.conv2d3(conv_out))
        total_chunks, conv_channels, freq_bins, time_steps = conv_out.size()
        conv_out = self.conv_out(
            conv_out.permute(0, 3, 1, 2).contiguous()
            .view(total_chunks, time_steps, conv_channels * freq_bins))
        conv_out = conv_out + self.positional_embedding(time_steps).to(conv_out.dtype)
        # ---- 有效帧压平：每块只保留前 chunk_post_cnn_len 行 ----
        chunk_post_cnn_lens = _post_cnn_length(chunk_lengths)
        # 避免 NPU 上 nonzero 的动态形状（padding 掩码恒为前缀）。
        counts = chunk_post_cnn_lens.detach().to("cpu").tolist()
        valid_indices = [
            chunk * time_steps + row
            for chunk, count in enumerate(counts)
            for row in range(int(count))
        ]
        if not valid_indices:
            raise ValueError(
                "音频塔没有有效帧（input_features_mask 全 0 或 valid_frames=0）")
        index = torch.tensor(valid_indices, dtype=torch.long)
        hidden_states = torch.index_select(
            conv_out.reshape(-1, conv_out.shape[-1]), 0, index.to(conv_out.device))
        for layer in self.layers:
            hidden_states = layer(hidden_states, cu_seqlens)
        return self.ln_post(hidden_states)


class Qwen3ASRMultiModalProjector(nn.Module):
    """音频 → 文本 hidden 投影：`linear_1 + gelu + linear_2`（checkpoint 的 proj1/proj2）。"""
    def __init__(self, audio_config) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(audio_config.d_model, audio_config.d_model)
        self.linear_2 = nn.Linear(audio_config.d_model, audio_config.output_dim)
    def forward(self, audio_features: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.gelu(self.linear_1(audio_features)))


def _thinker_section(hf_config, key: str):
    '取原始 Qwen 检查点 `config.json` 里 `thinker_config[key]` 的 dict（若有）。'
    thinker = getattr(hf_config, "thinker_config", None)
    if isinstance(thinker, dict):
        section = thinker.get(key)
        if isinstance(section, dict):
            return section
    return None


def resolve_audio_config(hf_config):
    """解析音频塔 config：优先原始 `thinker_config.audio_config`，其次 hf_config.audio_config。"""
    from transformers.models.qwen3_asr.configuration_qwen3_asr import (
        Qwen3ASREncoderConfig,
    )
    section = _thinker_section(hf_config, "audio_config")
    if section is not None:
        allowed = set(Qwen3ASREncoderConfig().to_dict().keys())
        kwargs = {k: v for k, v in section.items() if k in allowed}
        kwargs.pop("model_type", None)
        return Qwen3ASREncoderConfig(**kwargs)
    audio_config = getattr(hf_config, "audio_config", None)
    if audio_config is None or not hasattr(audio_config, "d_model"):
        raise NotImplementedError(
            "无法从 hf_config 解析 Qwen3-ASR 的 audio_config：既没有 "
            "thinker_config.audio_config，也没有 audio_config 属性"
        )
    return audio_config


def resolve_text_config(hf_config):
    """文本骨干 config：多模态壳取 `text_config`，纯文本 config 原样返回。"""
    return getattr(hf_config, "text_config", hf_config)


class Qwen3ASRForConditionalGeneration(nn.Module):
    'Qwen3-ASR 目标模型：音频塔 + 投影 + Qwen3 文本骨干（tied lm_head）。'
    packed_modules_mapping = PACKED_MODULES_MAPPING
    def __init__(self, hf_config) -> None:
        super().__init__()
        self.config = hf_config
        self.text_config = resolve_text_config(hf_config)
        self.audio_config = resolve_audio_config(hf_config)
        self.audio_token_id = int(
            getattr(hf_config, "audio_token_id", AUDIO_PAD_ID))
        # 音频塔 + 投影（纯 torch）。**必须在 CPU 上构造**：引擎建模型时默认设备已是
        # NPU，而 nn.Linear/nn.Conv2d 的默认 reset_parameters（uniform_/kaiming）在 310P
        # 旧驱动上走 AICPU 会直接报 `aicpu exception` 并污染流（507018）。此处 init 在
        with torch.device("cpu"):
            self.audio_tower = Qwen3ASRAudioEncoder(self.audio_config)
            self.multi_modal_projector = Qwen3ASRMultiModalProjector(self.audio_config)
        default_device = torch.get_default_device()
        self.audio_tower = self.audio_tower.to(default_device)
        self.multi_modal_projector = self.multi_modal_projector.to(default_device)
        self.model = Qwen3Model(self.text_config)
        self.lm_head = ParallelLMHead(
            self.text_config.vocab_size, self.text_config.hidden_size)
        if getattr(self.text_config, "tie_word_embeddings", True):
            self.lm_head.weight.data = self.model.embed_tokens.weight.data
    def encode_audio(
        self,
        mel: torch.Tensor,
        valid_frames: int | torch.Tensor,
    ) -> torch.Tensor:
        '音频塔 + 投影：`mel [128,T]`（或 `[B,128,T]`）→ 计算 dtype 的 `[N,2048]`。'
        chunk_len = self.audio_tower.n_window * 2
        if mel.dim() == 2:
            mel = mel.unsqueeze(0)
            valid = [int(valid_frames)]
        elif mel.dim() == 3:
            if isinstance(valid_frames, torch.Tensor):
                valid = [int(v) for v in valid_frames.tolist()]
            elif isinstance(valid_frames, (list, tuple)):
                valid = [int(v) for v in valid_frames]
            else:
                valid = [int(valid_frames)] * mel.shape[0]
        else:
            raise ValueError(f"mel 期望 [128,T] 或 [B,128,T]，收到 {tuple(mel.shape)}")
        total_frames = mel.shape[2]
        pad = (-total_frames) % chunk_len
        if pad:
            mel = F.pad(mel, (0, pad))
        padded_frames = mel.shape[2]
        device = mel.device
        positions = torch.arange(padded_frames, device=device)
        mask = torch.stack([
            (positions < max(0, min(int(v), padded_frames))).to(torch.long)
            for v in valid
        ])
        with torch.no_grad():
            hidden_states = self.audio_tower(mel, mask)
            audio_embeds = self.multi_modal_projector(hidden_states)
        # token 数自检：行数必须等于公式值（否则是 mel 补零/valid_frames 口径不一致）。
        frames_tensor = torch.tensor(valid, dtype=torch.long)
        expected = int(
            feat_extract_output_lengths(
                frames_tensor, self.audio_tower.n_window).sum().item())
        if audio_embeds.shape[0] != expected:
            raise ValueError(
                "音频 token 数与公式不一致：塔输出 "
                f"{audio_embeds.shape[0]} 行 vs 期望 {expected}（valid_frames={valid}）")
        return audio_embeds
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        audio_embeds: torch.Tensor | None = None,
        audio_slots: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = self.model.embed_tokens(input_ids)
        if audio_embeds is not None:
            if audio_slots is None:
                raise ValueError("audio_embeds 非空时必须给 audio_slots（扁平 batch 行号）")
            hidden_states = hidden_states.index_copy(
                0,
                audio_slots.to(torch.long).to(hidden_states.device),
                audio_embeds.to(hidden_states.dtype).to(hidden_states.device),
            )
        #（ASR 不开投机，无需 aux 隐层捕获）。
        residual = None
        for layer in self.model.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.model.norm(hidden_states, residual)
        return hidden_states
    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)
    def _copy_param(self, target: str, tensor: torch.Tensor) -> None:
        param = self.get_parameter(target)
        if param.shape != tensor.shape:
            raise ValueError(
                f"权重形状不匹配 {target}: checkpoint {tuple(tensor.shape)} vs "
                f"模型 {tuple(param.shape)}")
        param.data.copy_(tensor)
    def load_weights(self, weights) -> None:
        'vllm 式流式装载。`weights`: Iterable[(name, tensor)]。'
        tied = bool(getattr(self.text_config, "tie_word_embeddings", True))
        loaded: set[str] = set()
        ignored: list[str] = []
        for name, tensor in weights:
            if name.startswith("thinker."):
                name = name[len("thinker."):]
            if name.startswith("audio_tower.proj1."):
                target = "multi_modal_projector.linear_1." + name.rsplit(".", 1)[-1]
            elif name.startswith("audio_tower.proj2."):
                target = "multi_modal_projector.linear_2." + name.rsplit(".", 1)[-1]
            elif name.startswith("audio_tower."):
                target = name
            elif name == "lm_head.weight":
                if tied:
                    ignored.append(name)
                    continue
                target = name
            elif name.startswith("model."):
                for key, (module_name, shard_id) in PACKED_MODULES_MAPPING.items():
                    if key in name:
                        target = name.replace(key, module_name)
                        param = self.get_parameter(target)
                        param.weight_loader(param, tensor, shard_id)
                        loaded.add(target)
                        break
                else:
                    param = self.get_parameter(name)
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader)
                    weight_loader(param, tensor)
                    loaded.add(name)
                continue
            else:
                raise NotImplementedError(f"Qwen3-ASR 未识别的权重键 {name!r}")
            self._copy_param(target, tensor)
            loaded.add(target)
        self._num_loaded_weights = len(loaded)
        self._ignored_weight_keys = tuple(ignored)
