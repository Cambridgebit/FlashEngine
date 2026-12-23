import argparse
import hmac
import json
import math
import os
import pathlib
import signal
import select
import socket
import sys
import threading
import time
from collections import deque
from email import policy as _email_policy
from email.parser import BytesParser
from urllib.parse import urlsplit

from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from flashengine.engine.observer import EngineObserver
from flashengine.lora import LoRARequest
from flashengine.protocol import (
    PROTOCOLS,
    ParsedOutput,
    normalize_messages,
    parse_output,
    render_chat,
    resolve_protocol,
)
from flashengine.version import SERVICE_NAME, VERSION



engine = None
_tokenizer = None
_eos = None
_eos_ids = frozenset()
_max_body_bytes = 32 * 1024 * 1024
_socket_timeout = 60.0
_model_name = "flashengine"
_api_key = None
_default_temperature = 0.0
_default_top_p = 1.0
_default_top_k = 0
_max_model_len = 4096
# 多 LoRA：{适配器名: 槽位}，由启动参数 --lora-module 填充；基座用 _model_name。
_lora_modules: list[tuple[str, str]] = []
_lora_slots: dict[str, int] = {}

def _is_eos_token(token) -> bool:
    if _eos_ids:
        return token in _eos_ids
    return _eos is not None and token == _eos

_default_thinking = None
_default_reserve = 512
# ---- OpenAI 工具调用 / 结构化输出 ----
_tool_protocol = "auto"          # --tool-protocol：auto = 按 chat template 探测
_resolved_protocol = "hermes"    # 启动时解析一次的协议名，请求路径只读
_enable_path_constraints = True  # --no-path-constraints 关闭（工具请求退化为只解析）
_max_tools = 64                  # --max-tools：单请求 tools 数量上限
# 协议标记之外的 special token 文本（解码时剥掉，例如 <|im_end|> / </s>）。工具调用
# 标记本身（<function>、<tool_call>…）必须保留给协议解析，不能一起剥。
_strip_special_texts = ()
_ui_enabled = True
_ui_html_path = None
_ui_html_cache = None
_ui_html_failed = False
_raw_log_path = None                 # --raw-log：模型原始输出 JSONL 落盘路径
_raw_log_fh = None
_raw_log_lock = threading.Lock()
_engine_failure = None               # 引擎线程的致命异常：就绪端点据此报告 NOT_READY
# ---- Qwen3-ASR 音频转写 ----
_asr_processor = None                # AsrProcessor；仅 qwen3_asr 模型初始化，其它模型保持 None
_asr_max_tokens = 256                # 转写默认输出上限（官方推荐 256，长音频可调）
_asr_max_upload_bytes = 32 * 1024 * 1024   # multipart 请求体上限，防超大上传打爆内存
_asr_build_lock = threading.Lock()   # processor.build 是 CPU 侧 tokenizer/mel，串行化避免并发争用


def _webui_html():
    global _ui_html_cache, _ui_html_failed
    if _ui_html_cache is None and not _ui_html_failed:
        path = (pathlib.Path(_ui_html_path) if _ui_html_path
                else pathlib.Path(__file__).with_name("webui.html"))
        try:
            _ui_html_cache = path.read_bytes()
        except OSError as exc:
            _ui_html_failed = True
            _log("WARN", f"Web 控制台不可用（读不到 {path}：{exc}）")
    return _ui_html_cache

_TAG_W = 5
_TAG_COLORS = {
    "HTTP": "\033[90m", "REQ": "\033[94m", "DONE": "\033[92m",
    "INFO": "\033[96m", "WARN": "\033[93m", "ERROR": "\033[91m",
}
_RESET = "\033[0m"
_use_color = sys.stdout.isatty()


def _ts():
    return f"{time.strftime('%H:%M:%S')}.{(time.time_ns() // 1_000_000) % 1000:03d}"


def _log(tag, msg):
    label = f"[{tag:<{_TAG_W}}]"
    if _use_color:
        color = _TAG_COLORS.get(tag)
        if color:
            label = f"{color}{label}{_RESET}"
    print(f"{_ts()} {label} {msg}", flush=True)


def _open_raw_log(path):
    """打开模型原始输出日志（JSONL 追加写）。失败只告警，不影响服务。

    日志含完整对话、工具定义与工具返回，属敏感数据：文件不存在时创建并显式设为 0600
    （不依赖调用方的 umask）。已存在的文件不改权限，避免悄悄收窄运维的既有约定。
    """
    global _raw_log_path, _raw_log_fh
    if not path:
        return
    try:
        created = not os.path.exists(path)
        fh = open(path, "a", encoding="utf-8", buffering=1)
        if created:
            try:
                os.chmod(path, 0o600)
            except OSError as exc:
                _log("WARN", f"raw log 权限设置失败（{path}: {exc}）")
    except OSError as exc:
        _log("WARN", f"raw output 日志不可用（{path}: {exc}），本次运行不记录原始输出")
        return
    _raw_log_path = path
    _raw_log_fh = fh
    _log("INFO", f"Raw output 日志: {path}（每请求一行 JSONL，权限 0600）")


def _log_raw_input(request_id, endpoint, raw_body):
    """Record the original JSON before generation, including interrupted requests."""
    global _raw_log_fh
    if _raw_log_fh is None:
        return
    record = {"event": "input", "request_id": request_id, "t": time.time(),
              "endpoint": endpoint, "input_raw": raw_body}
    try:
        with _raw_log_lock:
            if _raw_log_fh is not None:
                _raw_log_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except (OSError, ValueError) as exc:
        _raw_log_fh = None
        _log("WARN", f"raw log 写失败（{_raw_log_path}: {exc}），后续不再记录")


def _log_raw(st, output, ct, reason):
    """把单次请求的模型原始输出与元信息追加到 --raw-log 指定的文件。"""
    global _raw_log_fh
    fh = _raw_log_fh
    if fh is None:
        return
    now = st.t_done if st.t_done is not None else time.perf_counter()
    prefill_ms = (st.t_first - st.t_started) * 1000 if (st.t_first and st.t_started) else 0.0
    queue_ms = (st.t_started - st.t_add) * 1000 if st.t_started else 0.0
    model_wall = now - st.t_started if st.t_started else now - st.t_add
    e2e_ms = (now - st.t_http) * 1000
    tpot_ms = ((now - st.t_first) / (ct - 1) * 1000
               if st.t_first is not None and ct > 1 else 0.0)
    record = {
        "event": "output",
        "request_id": getattr(st, "raw_request_id", None),
        "t": time.time(),
        "ts": _ts(),
        "rid": st.rid,
        "endpoint": st.endpoint,
        "model": _model_name,
        "client": st.client,
        "stream": bool(st.stream),
        "temperature": st.temperature,
        "top_p": st.top_p,
        "top_k": st.top_k,
        "thinking": st.thinking,
        "prompt_tokens": st.prompt_tokens,
        "completion_tokens": ct,
        "prompt_build_ms": (round(st.prompt_build_ms, 2)
                            if getattr(st, "prompt_build_ms", None) is not None else None),
        "finish": reason,
        "execution_path": st.execution_path,
        "e": round(st.spec_committed / st.spec_rounds, 3) if st.spec_rounds else None,
        "ttft_ms": round(prefill_ms, 1),
        "tpot_ms": round(tpot_ms, 2),
        "tps": round(ct / model_wall, 2) if model_wall > 0 else 0.0,
        "queue_ms": round(queue_ms, 1),
        "e2e_ms": round(e2e_ms, 1),
        "ctx_tokens": st.seq.num_tokens,
        "max_model_len": _max_model_len,
        "prefix_hit_blocks": st.seq.prefix_cache_hit_blocks,
        "tools": st.tools,
        "tool_choice": st.tool_mode,
        "constraint": st.constraint,
        # 模型完整生成文本（含思考段；仅剔除 eos 与已命中的 stop 串）
        "output": output,
    }
    try:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with _raw_log_lock:
            fh.write(line)
    except (OSError, ValueError) as exc:
        _raw_log_fh = None
        _log("WARN", f"raw output 写失败（{_raw_log_path}: {exc}），后续不再记录")


def _close_raw_log():
    global _raw_log_fh
    if _raw_log_fh is None:
        return
    with _raw_log_lock:
        try:
            _raw_log_fh.flush()
            _raw_log_fh.close()
        except OSError:
            pass
        _raw_log_fh = None


class _CountingWriter:

    def __init__(self, wfile, box):
        self._wfile = wfile
        self._box = box

    def write(self, data):
        self._box["n"] = self._box.get("n", 0) + len(data)
        return self._wfile.write(data)

    def flush(self):
        return self._wfile.flush()

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    def __getattr__(self, name):
        return getattr(self._wfile, name)   # 透传 closed 等底层属性


engine_lock = threading.RLock()      # 保护 add / step / abort / _active
_wakeup = threading.Event()          # 有请求加入 / 中止时唤醒 driver
_shutdown = threading.Event()
_active = {}                         # seq_id -> _Request

TPS_INTERVAL = 10.0                  # [INFO] 周期聚合打印间隔（秒，vLLM 默认风格）
_gen_lock = threading.Lock()
_window = dict(gen=0, prompt=0, steps=0, prefill_steps=0, decode_steps=0,
               busy=0.0, spec_rounds=0, spec_committed=0)
_warned_execution_paths = set()
_metrics_started = time.time()
_QUIET_HTTP_PATHS = frozenset({"/v1/stats", "/stats"})
_ui_polls = 0
_requests_recent = deque(maxlen=200)
_engine_info_cache = None
_metrics_total = {
    "generated_tokens": 0,
    "prompt_tokens_computed": 0,
    "engine_steps": 0,
    "prefill_steps": 0,
    "decode_steps": 0,
    "engine_busy_seconds": 0.0,
    "spec_rounds": 0,
    "spec_committed_tokens": 0,
    "spec_accepted_tokens": 0,
    "requests_finished": 0,
    "request_errors": 0,
    "transcription_requests": 0,
    "transcription_errors": 0,
    "transcription_audio_seconds": 0.0,
    "ttft_seconds_sum": 0.0,
    "ttft_seconds_count": 0,
}


class _Request:

    def __init__(self, seq, max_tokens, rid, t_http=None, auto_continue=False):
        self.seq = seq
        self.max_tokens = max_tokens
        self.auto_continue = auto_continue
        self.segment = 0
        self.rid = rid
        self.prompt_tokens = seq.num_prompt_tokens
        self.t_add = time.perf_counter()   # 入队（引擎受理）时刻
        self.t_http = self.t_add if t_http is None else t_http
        self.t_started = None              # 首次被引擎调度（开始处理）时刻
        self.t_first = None                # 首个 token 产出时刻（driver 写入）
        self.t_done = None                 # 完成时刻
        self.prompt_build_ms = None        # 模板渲染 + tokenize 计时（服务器入口到入队前）
        self.cached_prompt_tokens = 0
        self.tokens = deque()        # driver 追加已生成的 token（eos 已剔除）
        self.recent_tokens = deque(maxlen=256)
        self.generated_tokens = 0    # host-side hard limit, independent of engine path
        self.n_seen = 0
        self.event = threading.Event()
        self.finished = False
        self.cancel_requested = False   # async cancel flag: see _cancel_http / _reap_cancelled_locked
        self.finish_reason = None
        self.error = None
        self.spec_rounds = 0
        self.spec_committed = 0
        self.endpoint = ""
        self.stream = False
        self.client = ""
        self.temperature = 0.0
        self.top_p = 1.0
        self.top_k = 0
        self.thinking = "on"
        self.evicted = 0
        self.preview = ""
        self.execution_path = "eager"
        self.preempt0 = 0
        # 带 tools / response_format 的请求要按模型原生协议解析，解码时不能使用
        # skip_special_tokens=True（会把 <function>/<param> 这类标记一起剥掉）。
        self.protocol_aware = False
        self.tools = 0              # 本请求带的 tools 数量（[REQ] / --raw-log 用）
        self.tool_mode = "none"     # auto / none / required
        self.constraint = None      # 结构化约束短名（None = 不约束）


def _bump_tokens(n):
    with _gen_lock:
        _window["gen"] += n
        _metrics_total["generated_tokens"] += n


def _record_engine_step(num_tokens, elapsed):
    with _gen_lock:
        _window["steps"] += 1
        _window["busy"] += elapsed
        _metrics_total["engine_steps"] += 1
        _metrics_total["engine_busy_seconds"] += elapsed
        if num_tokens > 0:
            _window["prompt"] += num_tokens
            _window["prefill_steps"] += 1
            _metrics_total["prompt_tokens_computed"] += num_tokens
            _metrics_total["prefill_steps"] += 1
        elif num_tokens < 0:
            _window["decode_steps"] += 1
            _metrics_total["decode_steps"] += 1


def _metrics_values():
    with engine_lock:
        with _gen_lock:
            totals = _metrics_total.copy()
        runtime = engine.runtime_snapshot()
        scheduler_stats = runtime["scheduler"]
        cache = runtime["cache"]
        graph_kind, graph = _graph_stats()
        values = {
            "flashengine_start_time_seconds": _metrics_started,
            **{f"flashengine_{key}_total": value for key, value in totals.items()
               if not key.startswith("ttft_")},
            "flashengine_ttft_seconds_sum": totals["ttft_seconds_sum"],
            "flashengine_ttft_seconds_count": totals["ttft_seconds_count"],
            "flashengine_running_requests": scheduler_stats["running"],
            "flashengine_waiting_requests": scheduler_stats["waiting"],
            "flashengine_active_requests": scheduler_stats["active"],
            "flashengine_partial_prefills": scheduler_stats["partial_prefills"],
            "flashengine_scheduler_chunked_prefill_steps_total": (
                scheduler_stats["chunked_prefill_steps"]
            ),
            "flashengine_scheduler_preemptions_total": scheduler_stats["preemptions"],
            "flashengine_kv_blocks_used": cache["used_blocks"],
            "flashengine_kv_blocks_total": cache["total_blocks"],
            "flashengine_prefix_requests_total": cache["requests"],
            "flashengine_prefix_hit_requests_total": cache["prefix_hits"],
            "flashengine_prefix_hit_blocks_total": cache.get(
                "prefix_hit_blocks", cache["cached_blocks"]),
            "flashengine_prefix_cached_blocks_total": cache["cached_blocks"],
            "flashengine_prefix_new_blocks_total": cache["new_blocks"],
        }
        for key, value in cache.get("evict", {}).items():
            values[f"flashengine_evict_{key}_total"] = value
        for key, value in runtime["prefill"].items():
            values[f"flashengine_prefill_{key}_total"] = value
        if runtime.get("recurrent"):
            state_prefix = runtime["recurrent"]["prefix_cache"]
            for key in ("saved", "restored", "evicted"):
                values[f"flashengine_recurrent_prefix_{key}_total"] = state_prefix[key]
            values["flashengine_recurrent_prefix_snapshot_bytes"] = state_prefix["bytes"]
        draft_prefix = runtime["draft_prefix"]
        values["flashengine_draft_prefix_snapshots_saved_total"] = draft_prefix["saved"]
        values["flashengine_draft_prefix_snapshots_restored_total"] = draft_prefix["restored"]
        values["flashengine_draft_prefix_snapshots_evicted_total"] = draft_prefix["evicted"]
        values["flashengine_draft_prefix_snapshot_bytes"] = draft_prefix["bytes"]
        if graph_kind and graph is not None:
            values[f"flashengine_{graph_kind}_graph_replays_total"] = graph.get("replay", 0)
            if graph_kind == "spec":
                values["flashengine_spec_constrained_graph_replays_total"] = graph.get("constrained_graph_replays", 0)
            values[f"flashengine_{graph_kind}_graph_fallbacks_total"] = graph.get(
                "eager_rounds", graph.get("fallback", 0))
    return values


def _prometheus_metrics():
    return "".join(
        f"{key} {value}\n" for key, value in _metrics_values().items()
    ).encode("ascii")


def _is_ready():
    """就绪 = 引擎已构造 + 未进入停机 + 引擎线程未记录致命异常。"""
    return engine is not None and not _shutdown.is_set() and _engine_failure is None


def _engine_info():
    global _engine_info_cache
    if _engine_info_cache is not None:
        return _engine_info_cache
    runtime = engine.runtime_snapshot()
    core = runtime["engine"]
    spec = runtime["spec"]
    cfg = engine.config
    info = {
        "model": _model_name,
        "model_path": cfg.model,
        "backend": core["backend"],
        "backend_info": core["backend_info"],
        "graph_mode": core["graph_mode"],
        "enforce_eager": core["enforce_eager"],
        "spec_enabled": spec["enabled"],
        "spec_method": spec["method"],
        "spec_model": core["spec_model"],
        "spec_num_tokens": spec["num_tokens"],
        "max_model_len": cfg.max_model_len,
        "max_num_seqs": cfg.max_num_seqs,
        "max_num_batched_tokens": cfg.max_num_batched_tokens,
        "enable_chunked_prefill": bool(cfg.enable_chunked_prefill),
        "max_num_partial_prefills": cfg.max_num_partial_prefills,
        "enable_prefix_cache": bool(cfg.enable_prefix_cache),
        "kvcache_block_size": cfg.kvcache_block_size,
        "num_kvcache_blocks": runtime["cache"]["total_blocks"],
        "dtype": core["dtype"],
        "tensor_parallel_size": cfg.tensor_parallel_size,
        "default_temperature": _default_temperature,
        "default_top_p": _default_top_p,
        "default_top_k": _default_top_k,
        "default_thinking": "off" if _default_thinking is False else "template",
        "reserve_output": _default_reserve,
        "tool_protocol": _resolved_protocol,
        "path_constraints": bool(_enable_path_constraints),
        "max_tools": _max_tools,
        "execution_path": _execution_path(_default_temperature),
    }
    _engine_info_cache = info
    return info


def _stats_json():
    with _gen_lock:
        requests = list(_requests_recent)
    return {
        "info": _engine_info(),
        "metrics": _metrics_values(),
        "requests": requests,
        "now": time.time(),
    }


def _graph_stats():
    runtime = engine.runtime_snapshot()
    kind = "spec" if runtime["spec"]["enabled"] else "decode"
    graph = runtime["graph"]
    return (kind, graph) if graph else (None, None)


def _execution_path(temperature):
    return engine.execution_path(temperature)


def _tps_loop():
    global _ui_polls
    last_t = time.perf_counter()
    last_graph_replay = 0
    last_graph_eager = 0
    while not _shutdown.wait(TPS_INTERVAL):
        now = time.perf_counter()
        elapsed = max(now - last_t, 1e-9)
        last_t = now
        with _gen_lock:
            current = _window.copy()
            for key in _window:
                _window[key] = 0.0 if key == "busy" else 0
        gen, prompt, steps = (current[key] for key in ("gen", "prompt", "steps"))
        prefill_steps, decode_steps, busy = (
            current[key] for key in ("prefill_steps", "decode_steps", "busy"))
        rounds, committed = (current[key]
                             for key in ("spec_rounds", "spec_committed"))
        with engine_lock:
            n_active = len(_active)
            n_running = len(engine.scheduler.running)
            n_waiting = len(engine.scheduler.waiting)
            scheduler_stats = engine.scheduler.get_stats()
            n_partial = scheduler_stats["partial_prefills"]
            bm = engine.scheduler.block_manager
            used_blocks = len(bm.used_block_ids)
            all_blocks = len(bm.blocks)
            s = engine.scheduler.block_manager.stats
            total_blocks = s["cached_blocks"] + s["new_blocks"]
            graph_kind, graph = _graph_stats()
        if not (gen or prompt or steps or n_active or n_waiting):
            continue    # 空闲窗口不打印；_ui_polls 不在此清零，留到下次有输出时汇总
        with _gen_lock:
            polls, _ui_polls = _ui_polls, 0
        cache = f"{s['cached_blocks'] / total_blocks * 100:.1f}%" if total_blocks else "0.0%"
        kv_usage = used_blocks / all_blocks * 100 if all_blocks else 0.0
        avg_e = f"{committed / rounds:.2f}" if rounds else "-"
        graph_text = ""
        if graph is not None:
            replay = graph.get("replay", 0)
            eager = graph.get("eager_rounds", graph.get("fallback", 0))
            d_replay = max(replay - last_graph_replay, 0)
            d_eager = max(eager - last_graph_eager, 0)
            last_graph_replay, last_graph_eager = replay, eager
            graph_total = d_replay + d_eager
            graph_rate = d_replay / graph_total * 100 if graph_total else 0.0
            graph_text = f" {graph_kind}_graph={graph_rate:.1f}%({d_replay}/{graph_total})"
        _log(
            "INFO",
            f"Avg prompt throughput: {prompt / elapsed:.1f} tok/s, "
            f"Avg generation throughput: {gen / elapsed:.1f} tok/s, "
            f"Running: {n_running} reqs, Waiting: {n_waiting} reqs "
            f"(partial_prefill={n_partial}), "
            f"KV cache usage: {kv_usage:.1f}%, Prefix cache hit rate: {cache}, "
            f"Engine busy: {min(busy / elapsed * 100, 100.0):.1f}%, "
            f"Steps: {steps} (prefill={prefill_steps}, decode={decode_steps}), "
            f"Avg E: {avg_e}{graph_text}"
            + (f" ui_polls={polls}" if polls else ""),
        )


def _drain(queue):
    out = []
    while queue:
        out.append(queue.popleft())
    return out


def _abort(seq):
    with engine_lock:
        engine.cancel_request(seq)


def _log_request(st):
    wait_ms = (st.t_started - st.t_add) * 1000
    max_out = "auto(EOS)" if st.auto_continue else f"{st.max_tokens}tok"
    tool_text = (f" tools={st.tools} choice={st.tool_mode}"
                 f" constraint={st.constraint or '-'}"
                 if (st.tools or st.constraint) else "")
    _log("REQ", f"{st.rid} {st.endpoint} stream={'on' if st.stream else 'off'} "
                f"client={st.client} prompt={st.prompt_tokens}tok max_out={max_out} "
                f"temp={st.temperature:g} top_p={st.top_p:g} top_k={st.top_k} "
                f"think={st.thinking} path={st.execution_path} evict={st.evicted} "
                f"queue={wait_ms:.0f}ms{tool_text} | {st.preview}")


def _log_done(st, ct, reason, output=""):
    now = st.t_done if st.t_done is not None else time.perf_counter()
    st.t_done = now
    prefill_ms = (st.t_first - st.t_started) * 1000 if (st.t_first and st.t_started) else 0.0
    queue_ms = (st.t_started - st.t_add) * 1000 if st.t_started else 0.0
    model_wall = now - st.t_started if st.t_started else now - st.t_add
    e2e_wall = now - st.t_http
    tps = ct / model_wall if model_wall > 0 else 0.0
    tpot_ms = ((now - st.t_first) / (ct - 1) * 1000
               if st.t_first is not None and ct > 1 else 0.0)
    with _gen_lock:
        _metrics_total["requests_finished"] += 1
        if st.t_first is not None and st.t_started is not None:
            _metrics_total["ttft_seconds_sum"] += st.t_first - st.t_started
            _metrics_total["ttft_seconds_count"] += 1
    used = st.seq.num_tokens
    used_pct = used / _max_model_len * 100 if _max_model_len else 0.0
    preempts = engine.scheduler.stats["preemptions"] - st.preempt0
    e_str = f"{st.spec_committed / st.spec_rounds:.2f}" if st.spec_rounds else "-"
    cacheable = max((st.prompt_tokens - 1) // Sequence.block_size, 0)
    cached = st.cached_prompt_tokens // Sequence.block_size
    cache = f"{cached / cacheable * 100:.0f}%({cached}/{cacheable}blk)" if cacheable else "-"
    seq = st.seq
    hit_blocks = seq.prefix_cache_hit_blocks
    query_tokens = seq.prefill_query_tokens
    splitfuse = seq.prefill_splitfuse_used
    recomputed = seq.prefill_prefix_recomputed
    with _gen_lock:
        _requests_recent.appendleft({
            "t": time.time(),
            "rid": st.rid,
            "endpoint": st.endpoint,
            "stream": bool(st.stream),
            "path": st.execution_path,
            "prompt_tokens": st.prompt_tokens,
            "completion_tokens": ct,
            "ttft_ms": round(prefill_ms, 1),
            "tpot_ms": round(tpot_ms, 2),
            "tps": round(tps, 2),
            "queue_ms": round(queue_ms, 1),
            "e2e_ms": round(e2e_wall * 1000, 1),
            "ctx_tokens": used,
            "spec_rounds": st.spec_rounds,
            "spec_committed": st.spec_committed,
            "e": round(st.spec_committed / st.spec_rounds, 3) if st.spec_rounds else None,
            "prefix_hit_blocks": cached,
            "prefix_cacheable_blocks": cacheable,
            "prefill_cache_hit_blocks": hit_blocks,
            "prefill_query_tokens": query_tokens,
            "prefill_splitfuse": bool(splitfuse),
            "prefix_recomputed": bool(recomputed),
            "temperature": st.temperature,
            "evicted": st.evicted,
            "finish": reason,
            "preview": st.preview,
        })
    _log("DONE", f"{st.rid} in={st.prompt_tokens}tok out={ct}tok E={e_str} "
                 f"TTFT={prefill_ms:.0f}ms TPOT={tpot_ms:.1f}ms/tok TPS={tps:.1f}tok/s "
                 f"queue={queue_ms:.0f}ms E2E={e2e_wall * 1000:.0f}ms "
                 f"ctx={used}/{_max_model_len}({used_pct:.0f}%) cache={cache} "
                 f"prefill_hit={hit_blocks}blk query={query_tokens}tok "
                 f"splitfuse={'yes' if splitfuse else 'no'} "
                 f"prefix_recompute={'yes' if recomputed else 'no'} "
                 f"path={st.execution_path} finish={reason}"
                 + (f" preempt={preempts}" if preempts else ""))
    _log_raw(st, output, ct, reason)
    if used_pct >= 95 or preempts:
        _log("WARN", f"{st.rid} 逼近上下文上限：ctx={used}/{_max_model_len}"
                     f"({used_pct:.0f}%) preempt={preempts} finish={reason}——"
                     f"更早轮次已被滑动窗口移出窗口（可持续续聊）；若要更长窗口请增大 "
                     f"--max-model-len，KV 池不足则调低 --gpu-mem-util 或 --max-num-seqs")



def _roll_auto_context(st):
    old_seq = st.seq
    max_len = engine.config.max_model_len
    reserve = min(max(_default_reserve, 1), max_len - 1)
    prompt_cap = max(1, max_len - reserve)
    prompt_ids = old_seq.token_ids[-prompt_cap:]
    if not prompt_ids:
        return False
    segment_max = max_len - len(prompt_ids)
    if segment_max < 1:
        return False

    new_seq = Sequence(prompt_ids, SamplingParams(
        temperature=old_seq.temperature,
        max_tokens=segment_max,
        top_p=old_seq.top_p,
        top_k=old_seq.top_k,
        ignore_eos=old_seq.ignore_eos,
    ), lora_id=old_seq.lora_id)
    new_seq.prefix_cache_hit_blocks = old_seq.prefix_cache_hit_blocks
    new_seq.prefill_query_tokens = old_seq.prefill_query_tokens
    new_seq.prefill_splitfuse_used = old_seq.prefill_splitfuse_used
    new_seq.prefill_prefix_recomputed = old_seq.prefill_prefix_recomputed
    # 禁词约束：滚动上下文换了新序列，但自动机状态必须接着上一段，否则跨段禁词会漏检。
    new_seq.constraint_base_state = getattr(old_seq, "constraint_state", 0)
    new_seq.constraint_state = new_seq.constraint_base_state
    new_seq.constraint_committed = 0
    # 结构化约束同样要跨段续写：窗口截断时语法可能还没到接受态，状态必须接着上一段，
    # 否则续写的 JSON/工具调用会从语法起点重新开始，掩码与已生成文本对不上。
    path_constraint = getattr(old_seq, "path_constraint", None)
    if path_constraint is not None:
        new_seq.path_constraint = path_constraint
        new_seq.path_state = getattr(old_seq, "path_state",
                                     path_constraint.initial_state())
        new_seq.path_committed = 0

    scheduler = engine.scheduler
    # old_seq 已在 step 的 postprocess/commit 中完成资源回收与状态释放，
    # 这里只清理调度队列并登记新序列。
    try:
        scheduler.running.remove(old_seq)
    except ValueError:
        pass
    try:
        scheduler.waiting.remove(old_seq)
    except ValueError:
        pass
    scheduler.add(new_seq)
    _active.pop(old_seq.seq_id, None)
    st.seq = new_seq
    st.n_seen = 0
    st.segment += 1
    _active[new_seq.seq_id] = st
    return True


def _has_repetition_loop(tokens):
    values = list(tokens)
    if len(values) < 32:
        return False
    max_period = min(64, len(values) // 4)
    for period in range(1, max_period + 1):
        tail = values[-period * 4:]
        if (tail[:period] == tail[period:2 * period]
                == tail[2 * period:3 * period]
                == tail[3 * period:]):
            return True
    return False

def _engine_loop():
    global _engine_failure
    while not _shutdown.is_set():
        with engine_lock:
            _reap_cancelled_locked()
            if _active and not engine.is_finished():
                try:
                    step_t0 = time.perf_counter()
                    _, num_tokens = engine.step()
                    step_elapsed = time.perf_counter() - step_t0
                    _record_engine_step(num_tokens, step_elapsed)
                except Exception as exc:    # 引擎异常：让所有存活请求报错退出
                    # 记录致命异常：/ready 与 /healthy 据此返回 503，托管脚本不会
                    # 把「HTTP 端口还在、引擎已死」的服务当成就绪。
                    first_failure = _engine_failure is None
                    _engine_failure = str(exc)
                    try:
                        tb = exc.__traceback__
                        frames = []
                        while tb is not None:
                            frames.append((tb.tb_frame.f_code.co_name[:80], tb.tb_lineno))
                            tb = tb.tb_next
                        print("[FE_ENGINE_DIAG]", {"t": time.time(), "first": first_failure,
                              "error_type": type(exc).__name__[:80], "frames": frames[-7:],
                              "active": len(_active)}, file=sys.stderr, flush=True)
                    except (OSError, ValueError):
                        pass
                    with _gen_lock:
                        _metrics_total["request_errors"] += len(_active)
                    for st in list(_active.values()):
                        _abort(st.seq)
                        st.error = str(exc)
                        st.finished = True
                        st.event.set()
                    _active.clear()
                    continue
                done = []
                step_new_tokens = 0
                for st in list(_active.values()):
                    seq = st.seq
                    error = getattr(seq, "output_error", None)
                    if error is not None:
                        _abort(seq)
                        st.error = str(error)
                        st.finished = True
                        st.event.set()
                        done.append(seq.seq_id)
                        continue
                    n_comp = seq.num_tokens - seq.num_prompt_tokens
                    if n_comp > st.n_seen:
                        new_tokens = [t for t in seq.token_ids[
                            seq.num_prompt_tokens + st.n_seen: seq.num_tokens]
                            if not _is_eos_token(t)]
                        if not st.auto_continue:
                            remaining = st.max_tokens - st.generated_tokens
                            new_tokens = new_tokens[:max(remaining, 0)]
                        if new_tokens:
                            if st.t_first is None:
                                st.t_first = time.perf_counter()
                            st.tokens.extend(new_tokens)
                            st.generated_tokens += len(new_tokens)
                            if st.auto_continue:
                                st.recent_tokens.extend(new_tokens)
                            step_new_tokens += len(new_tokens)
                            st.event.set()   # 立即唤醒 HTTP 线程（原先仅 finish 时 set，
                        st.n_seen = n_comp
                        if (not st.auto_continue
                                and st.generated_tokens >= st.max_tokens):
                            _abort(seq)
                            st.t_done = time.perf_counter()
                            st.finish_reason = ("stop" if _is_eos_token(seq.last_token)
                                                else "length")
                            st.finished = True
                            st.event.set()
                            done.append(seq.seq_id)
                            continue
                        if (st.auto_continue
                                and _has_repetition_loop(st.recent_tokens)):
                            _abort(seq)
                            st.t_done = time.perf_counter()
                            st.finish_reason = "stop"
                            st.finished = True
                            st.event.set()
                            _log("WARN", f"{st.rid} auto continuation stopped by "
                                 "repetition guard; set max_tokens explicitly or "
                                 "use a clean chat-template boundary")
                            done.append(seq.seq_id)
                            continue
                    if seq.is_finished:
                        if (st.auto_continue and
                                (not _is_eos_token(seq.last_token)) and
                                seq.num_tokens >= _max_model_len):
                            if _roll_auto_context(st):
                                continue
                        st.t_done = time.perf_counter()
                        st.finish_reason = ("stop" if _is_eos_token(seq.last_token)
                                            else "length")
                        st.finished = True
                        st.event.set()
                        done.append(seq.seq_id)
                if step_new_tokens:
                    _bump_tokens(step_new_tokens)
                for seq_id in done:
                    _active.pop(seq_id, None)
                continue
            for seq_id, st in list(_active.items()):
                if not st.seq.is_finished:
                    continue
                error = getattr(st.seq, "output_error", None)
                if error is not None:
                    st.error = str(error)
                else:
                    if st.t_done is None:
                        st.t_done = time.perf_counter()
                        st.finish_reason = ("stop" if _is_eos_token(st.seq.last_token)
                                            else "length")
                st.finished = True
                st.event.set()
                _active.pop(seq_id, None)
        _wakeup.wait(timeout=0.05)   # 仅空转时等待唤醒
        _wakeup.clear()



def _apply_stop(text, stop):
    if not stop:
        return text, False
    p = -1
    for s in stop:
        q = text.find(s)
        if q != -1 and (p == -1 or q < p):
            p = q
    return (text[:p], True) if p != -1 else (text, False)


def _constraint_output(tokens, final=False):
    """在发送前检查完整解码文本，拒绝可能绕过 token 掩码的输出。"""
    text = _tokenizer.decode(tokens, skip_special_tokens=True,
                             clean_up_tokenization_spaces=False)
    cfg = engine.config
    if getattr(cfg, "constraint_ignore_spaces", False):
        text_to_check = text.translate({ord(c): None for c in " \t\n\r"})
        words = [w.translate({ord(c): None for c in " \t\n\r"}) for w in cfg.banned_words]
    else:
        text_to_check, words = text, cfg.banned_words
    if any(word and word in text_to_check for word in words):
        raise RuntimeError("约束输出包含禁词，已停止发送")
    if final and "\ufffd" in text:
        raise RuntimeError("约束输出包含无效 UTF-8，已停止发送")
    return text if final else text.rstrip("\ufffd")


_PROTOCOL_MARKERS = {
    "xml_function": ("<function", "</function>", "<param", "</param>"),
    "hermes": ("<tool_call>", "</tool_call>"),
    "deepseek_v3": ("<｜｜tool▁calls▁begin｜｜>", "<｜｜tool▁call▁begin｜｜>",
                    "<｜｜tool▁sep｜｜>", "<｜｜tool▁call▁end｜｜>",
                    "<｜｜tool▁calls▁end｜｜>"),
}


def _configure_special_stripping(tokenizer, protocol):
    """准备"解码时剥掉哪些 special token 文本"。

    带 tools 的请求必须保留协议标记（``<function`` / ``<tool_call>`` / DeepSeek 专用分隔
    符）给协议解析，只剥掉会话控制标记（``<|im_end|>`` / ``</s>`` 等）。普通请求仍然走
    ``skip_special_tokens=True``，行为不变。
    """
    global _strip_special_texts
    keep = _PROTOCOL_MARKERS.get(protocol, ())
    pieces = set()
    added = getattr(tokenizer, "added_tokens_decoder", {}) or {}
    for entry in added.values():
        if not getattr(entry, "special", False):
            continue
        content = getattr(entry, "content", None)
        if not content:
            continue
        if any(content.startswith(marker) for marker in keep):
            continue
        pieces.add(content)
    _strip_special_texts = tuple(sorted(pieces, key=len, reverse=True))


def _decode_protocol_aware(tokens):
    """保留协议标记的解码：special token 先按字面解出，再剥掉会话控制标记。"""
    text = _tokenizer.decode(tokens, skip_special_tokens=False,
                             clean_up_tokenization_spaces=False)
    for piece in _strip_special_texts:
        if piece in text:
            text = text.replace(piece, "")
    return text


def _final_generated_text(st, tokens, constrained):
    """按请求种类选择解码口径：禁词约束 > 协议解析 > 普通文本。"""
    if constrained:
        return _constraint_output(tokens, final=True)
    if getattr(st, "protocol_aware", False):
        return _decode_protocol_aware(tokens)
    return _tokenizer.decode(tokens, skip_special_tokens=True,
                             clean_up_tokenization_spaces=False)


def _client_closed(connection):
    try:
        readable, _, _ = select.select([connection], [], [], 0)
        return bool(readable and connection.recv(1, socket.MSG_PEEK) == b"")
    except (ConnectionResetError, BrokenPipeError, OSError):
        return True


def _cancel_http(st):
    # 非阻塞取消：HTTP 线程命中 stop / 客户端断开时，驱动线程通常正持 engine_lock
    # 在 engine.step() 里跑整轮 NPU 前向。旧实现直接抢锁会被饿到序列自然 EOS，
    # stop 之后的续写全部白算（业务日志实测占总 decode 33.6%）。这里只置标志并唤醒
    # 驱动线程，由 _reap_cancelled_locked 在下一轮调度前统一 cancel。
    st.cancel_requested = True
    st.finished = True
    st.event.set()
    _wakeup.set()


def _reap_cancelled_locked():
    """回收 _cancel_http 标记的请求；调用者必须已持有 engine_lock。"""
    for seq_id in [sid for sid, st in _active.items() if st.cancel_requested]:
        st = _active.pop(seq_id, None)
        if st is None:
            continue
        if engine is not None:
            engine.cancel_request(st.seq)
        if st.t_done is None:
            st.t_done = time.perf_counter()
        st.event.set()


def _run_llm(st, stop, emit):
    from flashengine.streaming import IncrementalText, StopStream
    constrained = bool(getattr(engine.config, "enable_constraints", False))
    def wait():
        if not st.finished and getattr(st, "connection", None) is not None and _client_closed(st.connection):
            _cancel_http(st)
            raise BrokenPipeError("client disconnected")
        if st.event.wait(timeout=0.05):
            st.event.clear()
    if emit is None and not stop:
        while not st.finished:
            wait()
        gen = _drain(st.tokens)
        if st.error:
            raise RuntimeError(st.error)
        return _final_generated_text(st, gen, constrained), st.finish_reason or "stop", len(gen)

    emit = emit or (lambda _: None)
    protocol = bool(getattr(st, "protocol_aware", False)) and not constrained
    # DecodeStream handles token boundaries, including split UTF-8, without
    # re-decoding the entire generated history at every speculative commit.
    decoder = IncrementalText(_tokenizer, strip=_strip_special_texts if protocol else (),
                              skip_special=not protocol)
    stopper = StopStream(stop)
    gen = []
    sent = []
    checked_tail = ""
    words = tuple(getattr(engine.config, "banned_words", ())) if constrained else ()
    ignore_spaces = bool(constrained and getattr(engine.config, "constraint_ignore_spaces", False))
    spaces = {ord(c): None for c in " \t\n\r"}
    if ignore_spaces:
        words = tuple(w.translate(spaces) for w in words)
    max_word = max(map(len, words), default=0)

    def send(text):
        if not text:
            return
        try:
            emit(text)
        except (BrokenPipeError, ConnectionResetError, OSError):
            _cancel_http(st)
            raise
        sent.append(text)

    def checked(text):
        nonlocal checked_tail
        if not constrained:
            return text
        value = text.translate(spaces) if ignore_spaces else text
        probe = checked_tail + value
        if any(w and w in probe for w in words):
            _cancel_http(st)
            raise RuntimeError("Banned word in constrained output")
        checked_tail = probe[-max_word:] if max_word else ""
        return text

    while not st.finished:
        wait()
        new = _drain(st.tokens)
        if not new:
            continue
        gen.extend(new)
        delta, hit = stopper.feed(checked(decoder.feed(new)))
        send(delta)
        if hit:
            _cancel_http(st)
            return "".join(sent), "stop", len(gen)
    gen.extend(_drain(st.tokens))
    if st.error:
        raise RuntimeError(st.error)
    final = _final_generated_text(st, gen, constrained)
    final, hit = _apply_stop(final, stop)
    prefix = "".join(sent)
    if not final.startswith(prefix):
        raise RuntimeError("Incremental decoder changed already emitted text")
    send(final[len(prefix):])
    return final, "stop" if hit else st.finish_reason or "stop", len(gen)



# ---------------------------------------------------------------------------
# 工具调用 / 结构化输出：请求字段解析与校验
# ---------------------------------------------------------------------------

def _parse_tools(body):
    """校验请求里的 ``tools``；返回列表或 None（未提供/空数组）。

    形状校验交给 :func:`flashengine.structured.protocols.tool_pairs`：约束语法与响应
    解析必须吃同一份工具定义，server 不能自己放宽或收紧。工具定义本身要占上下文预算，
    所以这里只做校验，渲染时把整份 ``tools`` 一起交给 chat template。
    """
    tools = body.get("tools")
    if tools is None:
        return None
    if not isinstance(tools, list):
        raise ValueError("'tools' 必须是数组")
    if not tools:
        return None
    if len(tools) > _max_tools:
        raise ValueError(f"'tools' 数量 {len(tools)} 超过服务上限 {_max_tools}"
                         f"（启动参数 --max-tools）")
    from flashengine.structured.protocols import tool_pairs

    tool_pairs(tools)       # 只做形状/重名校验，返回的 pairs 在约束构建时再取
    return tools


def _parse_tool_choice(body, tools):
    """解析 ``tool_choice``；返回 ``(mode, choice_name)``。

    mode 只有 ``auto`` / ``none`` / ``required``；``{"type":"function",...}`` 等价于
    ``required`` + 指定函数名。未提供时按 OpenAI 语义：有 tools 则 auto，否则 none。
    """
    raw = body.get("tool_choice")
    names = {((tool or {}).get("function") or {}).get("name")
             for tool in (tools or []) if isinstance(tool, dict)}
    if raw is None:
        return ("auto" if tools else "none"), None
    if isinstance(raw, str):
        value = raw.strip().lower()
        if value == "none":
            return "none", None
        if value == "auto":
            return "auto", None
        if value == "required":
            if not tools:
                raise ValueError("tool_choice=\"required\" 需要同时提供非空 tools")
            return "required", None
        raise ValueError(f"不支持的 tool_choice：{raw!r}（可选 auto/none/required，"
                         f"或 {{\"type\":\"function\",\"function\":{{\"name\":...}}}}）")
    if isinstance(raw, dict):
        if raw.get("type") != "function":
            raise ValueError(f"不支持的 tool_choice.type：{raw.get('type')!r}"
                             f"（只支持 function）")
        function = raw.get("function")
        if not isinstance(function, dict):
            raise ValueError("tool_choice.function 必须是对象")
        name = function.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("tool_choice.function.name 必须是非空字符串")
        if not tools:
            raise ValueError(f"tool_choice 指定了函数 {name!r}，但请求没有 tools")
        if name not in names:
            raise ValueError(f"tool_choice 指定的函数 {name!r} 不在 tools 里"
                             f"（现有：{sorted(n for n in names if n)}）")
        return "required", name
    raise ValueError("'tool_choice' 必须是字符串或 {type:function,...} 对象")


def _parse_parallel_tool_calls(body):
    """校验 ``parallel_tool_calls``；它只是客户端意图，不改变约束语法。

    调用数量由语法决定（hermes 语法本身允许多个连续调用）。为 ``false`` 去改写语法会让
    「约束」与「--no-path-constraints 只解析」两条路径行为分叉，故这里只校验与记录。
    """
    raw = body.get("parallel_tool_calls")
    if raw is None:
        return True
    if not isinstance(raw, bool):
        raise ValueError("'parallel_tool_calls' 必须是布尔值")
    return raw


def _parse_response_format(body):
    """解析 ``response_format``；返回 ``{"name","schema"}`` 或 None。

    - ``{"type":"text"}``：普通文本，等价于不传；
    - ``{"type":"json_schema","json_schema":{"name","schema"}}``：整段输出约束为一个
      符合 schema 的 JSON 值；
    - ``json_object`` 暂不支持：没有 schema 就无法约束，只能算提示词约定，不属于
      "约束解码"语义，明确 400 让客户端改用 json_schema。
    """
    raw = body.get("response_format")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("'response_format' 必须是对象")
    kind = raw.get("type")
    if kind == "text":
        return None
    if kind == "json_object":
        raise ValueError(
            "暂不支持 response_format=json_object：请改用 "
            "{\"type\":\"json_schema\",\"json_schema\":{\"name\":...,\"schema\":{...}}}")
    if kind != "json_schema":
        raise ValueError(f"不支持的 response_format.type：{kind!r}"
                         f"（可选 text/json_schema）")
    definition = raw.get("json_schema")
    if not isinstance(definition, dict):
        raise ValueError("response_format.json_schema 必须是对象")
    schema = definition.get("schema")
    if not isinstance(schema, dict):
        raise ValueError("response_format.json_schema.schema 必须是 JSON 对象")
    name = definition.get("name") or "response"
    if not isinstance(name, str) or not name:
        raise ValueError("response_format.json_schema.name 必须是非空字符串")
    return {"name": name, "schema": schema}


def _reject_tool_fields(body, mode):
    """工具字段只属于 chat/completions；completions 端点明确 400 而不是静默忽略。"""
    if mode == "chat":
        return
    for field in ("tools", "tool_choice", "parallel_tool_calls"):
        if body.get(field) is not None:
            raise ValueError(f"'{field}' 只支持 /v1/chat/completions")


def _request_tool_fields(body, mode):
    """一次解析全部工具/结构化输出字段（非法组合抛 ValueError，由调用方转 400）。"""
    _reject_tool_fields(body, mode)
    tools = _parse_tools(body) if mode == "chat" else None
    tool_mode, choice_name = _parse_tool_choice(body, tools)
    parallel_calls = _parse_parallel_tool_calls(body)
    response_format = _parse_response_format(body)
    return tools, tool_mode, choice_name, response_format, parallel_calls


def _chat_template_kwargs(body):
    """``chat_template_kwargs`` 必须原样透传给模板；这里只做类型校验。"""
    kwargs = body.get("chat_template_kwargs")
    if kwargs is None:
        return {}
    if not isinstance(kwargs, dict):
        raise ValueError("'chat_template_kwargs' 必须是对象")
    return dict(kwargs)


def _constraint_kind(tools, tool_mode, response_format):
    """判定要挂哪种结构化约束：``"tool"`` / ``"json"`` / None。

    只在引擎开启 ``enable_path_constraints`` 时返回非 None；``--no-path-constraints``
    下工具/JSON 请求退化为「不约束、只解析」，但字段语义（400 校验）保持一致。
    """
    if not _enable_path_constraints:
        return None
    if response_format is not None:
        if tools and tool_mode == "required":
            raise ValueError("response_format=json_schema 与 tool_choice=required "
                             "不能同时使用（两者的约束语法互斥）")
        return "json"
    if tools and tool_mode == "required":
        return "tool"
    return None


def _resolve_enable_thinking(body, template_kwargs, constrained):
    """决定 ``enable_thinking``；受约束的请求必须关闭思考。

    约束语法从第一个 token 开始匹配，思考段会和它冲突，所以强制关闭。显式
    ``chat_template_kwargs.enable_thinking=true`` 是用户强意图：与约束冲突时报 400 而不是
    悄悄改写；默认值（模板默认 / ``--no-think`` / 请求体的 ``enable_thinking``）直接让位。
    """
    explicit = None
    if "enable_thinking" in template_kwargs:
        explicit = template_kwargs["enable_thinking"]
        if not isinstance(explicit, bool):
            raise ValueError("chat_template_kwargs.enable_thinking 必须是布尔值")
    elif body.get("enable_thinking") is not None:
        value = body["enable_thinking"]
        if not isinstance(value, bool):
            raise ValueError("'enable_thinking' 必须是布尔值")
        explicit = value
    if constrained:
        if explicit is True:
            raise ValueError(
                "受约束请求（tool_choice=required / response_format=json_schema）必须关闭"
                "思考：chat_template_kwargs.enable_thinking=true 与约束解码冲突")
        return False
    return _default_thinking if explicit is None else explicit


def _build_constraint(kind, tools, choice_name, response_format):
    """按请求构造约束解码对象；``ValueError`` 由调用方转 400（原因原样带出）。"""
    from flashengine.structured import json_constraint, tool_constraint

    cfg = engine.config
    eos_ids = getattr(cfg, "eos_ids", ()) or (cfg.eos,)
    vocab_size = cfg.model_config.vocab_size
    if kind == "json":
        return json_constraint(response_format["schema"], _tokenizer, eos_ids,
                               vocab_size=vocab_size, name=response_format["name"])
    return tool_constraint(tools, _resolved_protocol, _tokenizer, eos_ids,
                           choice=choice_name, vocab_size=vocab_size,
                           max_tools=_max_tools)


# ---------------------------------------------------------------------------
# 消息渲染与上下文裁剪
# ---------------------------------------------------------------------------

def _template_ids(messages, tools=None, template_kwargs=None, enable_thinking=None):
    """按 chat template 渲染 token id（与仓库既有口径一致）。"""
    return render_chat(_tokenizer, messages, tools=tools,
                       template_kwargs=template_kwargs,
                       enable_thinking=enable_thinking)


def _truncate_last(messages, enable_thinking, prompt_cap, tools=None,
                   template_kwargs=None):
    """只截最后一条消息「文本的 token 尾部」并重渲染，绝不切 id 流。"""
    fitted = list(messages)
    last = dict(fitted[-1])
    content_ids = _tokenizer.encode(last["content"] or "")
    allow = len(content_ids)
    while allow >= 0:
        content = _tokenizer.decode(content_ids[-allow:]) if allow else ""
        fitted[-1] = dict(last, content=content)
        ids = _template_ids(fitted, tools=tools, template_kwargs=template_kwargs,
                            enable_thinking=enable_thinking)
        if len(ids) <= prompt_cap:
            return fitted, ids
        allow -= max(1, len(ids) - prompt_cap)
        content_ids = _tokenizer.encode(fitted[-1]["content"])
    return fitted, ids


def _chat_prompt_ids_fit(messages, enable_thinking, prompt_cap, tools=None,
                         template_kwargs=None, full_ids=None):
    """把 chat 请求裁进 ``prompt_cap``：保 system + 首条提问 + 最近若干条消息。

    多轮 agent 会话超窗口时，两种朴素做法都会出事：只留尾部最新消息，模型看不到
    原始任务；只留任务，模型看不到工具结果——pi 这类客户端会因此无限重复同一个
    工具调用（实测每轮丢掉 22 条工具历史 → 模型反复输出同一 ``bash`` 调用）。所以
    这里保留「首条用户提问」和「最近的尾部消息」，中间较早的轮次丢掉。
    """
    msgs = normalize_messages(messages)
    n_sys = 0
    while n_sys < len(msgs) and msgs[n_sys].get("role") == "system":
        n_sys += 1
    system, convo = msgs[:n_sys], msgs[n_sys:]

    def render(keep):
        return _template_ids(system + keep, tools=tools,
                             template_kwargs=template_kwargs,
                             enable_thinking=enable_thinking)

    ids = render(convo) if full_ids is None else full_ids
    if len(ids) <= prompt_cap:
        return ids, 0

    def is_query(msg):
        text = (msg.get("content") or "").lstrip()
        return msg.get("role") == "user" and not text.startswith("<tool_response>")

    head = next((m for m in convo if is_query(m)), None)
    newest = convo[-1] if convo else None
    tail = []
    for msg in reversed(convo):
        if msg is head:
            continue
        trial = ([head] if head is not None else []) + [msg] + tail
        if len(render(trial)) > prompt_cap:
            break
        tail.insert(0, msg)
    keep = ([head] if head is not None else []) + tail
    if not tail and newest is not None and newest is not head:
        # 最新一条消息单独就装不下：保留它并交给 _truncate_last 截正文，
        # 不能只留 head 而静默丢掉最新提问/工具结果。
        keep = ([head] if head is not None else []) + [newest]
    if not keep:
        keep = convo[-1:]
    ids = render(keep)
    dropped = len(convo) - len(keep)
    if len(ids) > prompt_cap:
        # system 本身装不下时明确报错：悄悄丢掉 system 会让 agent 失去全部指令
        # （实测 pi 的 system 里带整份 AGENTS.md，34K token，丢完模型只会重复工具调用）。
        try:
            sys_only = render([])
        except Exception:                           # 只有 system 时模板会拒绝渲染
            sys_only = render([{"role": "user", "content": "."}])
        if len(sys_only) >= prompt_cap:
            raise ValueError(
                f"system 提示本身 {len(sys_only)} token，超出可用 {prompt_cap}："
                f"客户端自带的系统提示（pi 约 3.4 万 token）加上工具说明后装不进当前窗口，"
                f"请增大 --max-model-len，或换用更短的客户端系统提示")
        # 尾部最新消息本身过长：压它的正文尾部，system 必须保留。
        _, ids = _truncate_last(system + keep, enable_thinking, prompt_cap,
                                tools=tools, template_kwargs=template_kwargs)
        if (len(ids) > prompt_cap and head is not None and newest is not None
                and newest is not head and keep != [newest]):
            _, ids = _truncate_last(system + [newest], enable_thinking, prompt_cap,
                                    tools=tools, template_kwargs=template_kwargs)
    if len(ids) > prompt_cap:
        raise ValueError(
            f"上下文窗口不足：system + 最新提问裁剪后仍需 {len(ids)} token，可用 "
            f"{prompt_cap}（请增大 --max-model-len，或调小 --reserve-output / 请求的 "
            f"max_tokens）")
    return ids, dropped


def _completion_prompt_ids(body):
    prompt = body.get("prompt")
    if prompt is None:
        raise ValueError("'prompt' is required")
    if isinstance(prompt, str):
        return _tokenizer.encode(prompt)
    if isinstance(prompt, list) and prompt:
        if all(isinstance(x, int) for x in prompt):
            return list(prompt)
        if all(isinstance(x, str) for x in prompt):
            ids = []
            for s in prompt:
                ids.extend(_tokenizer.encode(s))
            return ids
    raise ValueError("invalid 'prompt'")


def _preview(body, mode, limit=40):
    if mode == "chat":
        content = next((m.get("content") for m in reversed(body.get("messages") or [])
                        if m.get("role") == "user"), "")
    else:
        content = body.get("prompt") or ""
    if isinstance(content, list):
        content = "".join(i.get("text", "") for i in content if isinstance(i, dict))
    if not isinstance(content, str):
        return ""
    flat = " ".join(content.split())
    return flat[:limit] + ("…" if len(flat) > limit else "")


def _openai_body(req_id, model, mode, content, finish_reason, usage, message=None):
    """非流式响应体；chat 的 message 由调用方按解析结果组装（含 tool_calls）。"""
    if mode == "chat":
        return {
            "id": req_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{
                "index": 0,
                "message": message or {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }],
            "usage": usage,
        }
    return {
        "id": req_id,
        "object": "text_completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "text": content,
            "finish_reason": finish_reason,
        }],
        "usage": usage,
    }


def _chunk(req_id, model, mode, delta_text="", finish_reason=None, role=False,
           delta=None, tool_calls=None):
    """SSE 数据块；chat 用 delta（角色/正文/工具调用），completion 用 text。"""
    choice = {"index": 0, "finish_reason": finish_reason}
    if mode == "completion":
        # Completions 的 SSE 文本直接位于 choice；delta 是 Chat 的字段。
        choice["text"] = delta_text
    elif delta is not None:
        choice["delta"] = delta
    elif role:
        choice["delta"] = {"role": "assistant"}
    elif tool_calls is not None:
        choice["delta"] = {"tool_calls": tool_calls}
    elif delta_text:
        choice["delta"] = {"content": delta_text}
    else:
        choice["delta"] = {}
    return {
        "id": req_id,
        "object": "chat.completion.chunk" if mode == "chat" else "text_completion",
        "created": int(time.time()),
        "model": model,
        "choices": [choice],
    }


def _parse_result(text, tools=None, response_format=None):
    """工具请求才解析协议；普通请求返回 None，response_format 保留原始 JSON 文本。"""
    if response_format is not None:
        return ParsedOutput(content=text)
    if tools is None:
        return None
    return parse_output(text, _resolved_protocol, tools=tools)


def _assistant_message(content, parsed):
    """组装 OpenAI 的 assistant message；值为 None 的字段按惯例省略。"""
    if parsed is None:
        return {"role": "assistant", "content": content}
    message = {"role": "assistant", "content": parsed.content}
    if parsed.reasoning_content:
        message["reasoning_content"] = parsed.reasoning_content
    if parsed.tool_calls:
        message["tool_calls"] = parsed.tool_calls
    return message


def _needs_buffered_stream(tools, response_format):
    """有 tools / response_format 的请求按「协议感知」解码（不是逐 token 明文流）。

    模型原生协议标记（``<tool_call>`` / ``<function ...>`` / DeepSeek 专用 token）绝不能
    当 content 流给客户端。具体分两条路：
    - **增量流式**（默认命中 hermes + think-off + 无自定义 stop + 无约束）：正文边生成边发，
      标记一出现就停发（``flashengine.streaming.HermesTextStream``）；
    - **整段缓冲**：其余协议/配置（xml_function、deepseek_v3、response_format、自定义 stop、
      禁词或路径约束）先跑完整段再按解析结果发，见 ``_generate`` 的 ``buffered`` 分支。
    """
    return bool(tools) or response_format is not None


def _tool_call_deltas(tool_calls):
    """每个 tool_call 两条 delta：①id/type/name（arguments 空串）②完整 arguments。"""
    deltas = []
    for index, call in enumerate(tool_calls):
        function = call.get("function") or {}
        deltas.append({"tool_calls": [{
            "index": index,
            "id": call.get("id"),
            "type": call.get("type") or "function",
            "function": {"name": function.get("name") or "", "arguments": ""},
        }]})
        # 第二条一次给完整字符串：客户端拼出的 arguments 与非流式逐字节一致，也不会
        # 出现「半截 JSON」被提前解析。
        deltas.append({"tool_calls": [{
            "index": index,
            "function": {"arguments": function.get("arguments") or "{}"},
        }]})
    return deltas


def _split_stream_content(text, min_piece=8):
    """把缓冲好的正文按句切成若干 delta；片段太碎就并回上一段。"""
    if not text:
        return []
    pieces = []
    start = 0
    for index, char in enumerate(text):
        if char in "。！？!?\n" and index + 1 - start >= min_piece:
            pieces.append(text[start:index + 1])
            start = index + 1
    if start < len(text):
        rest = text[start:]
        if pieces and len(rest) < min_piece:
            pieces[-1] += rest
        else:
            pieces.append(rest)
    return pieces or [text]


def _buffered_stream_chunks(req_id, model, mode, parsed, finish_reason):
    """缓冲后的流式序列：角色首块 → （思考段）→ 正文或 tool_calls → finish 块。"""
    chunks = []
    content = parsed.content if parsed is not None else None
    if mode == "chat":
        chunks.append(_chunk(req_id, model, mode, role=True))
        if parsed is not None and parsed.reasoning_content:
            chunks.append(_chunk(req_id, model, mode,
                                 delta={"reasoning_content": parsed.reasoning_content}))
        if parsed is not None and parsed.tool_calls:
            for delta in _tool_call_deltas(parsed.tool_calls):
                chunks.append(_chunk(req_id, model, mode, delta=delta))
        elif content:
            for piece in _split_stream_content(content):
                chunks.append(_chunk(req_id, model, mode, delta={"content": piece}))
    elif content:
        for piece in _split_stream_content(content):
            chunks.append(_chunk(req_id, model, mode, delta_text=piece))
    chunks.append(_chunk(req_id, model, mode, finish_reason=finish_reason))
    return chunks



def _parse_multipart_form(content_type, raw):
    """解析 multipart/form-data（只依赖标准库 email）。

    Python 3.12 已移除 ``cgi``，这里用 ``email.parser.BytesParser``：给原始 body
    补一个 Content-Type 头，解析成 MIME 多段，再逐段取字段名/文件名。文本字段按
    声明的 charset 解码（默认 utf-8），``file`` 字段（或带 filename 的段）一律
    按原始字节保存——音频必须交给 ``decode_audio_bytes`` 解码，不能当文本。

    返回 ``(fields: dict[str, str], files: dict[str, bytes])``；格式错误抛
    ``ValueError``（调用方转 400）。
    """
    if not content_type:
        raise ValueError("缺少 Content-Type（需要 multipart/form-data）")
    if not content_type.lower().startswith("multipart/form-data"):
        raise ValueError("Content-Type 必须是 multipart/form-data")
    if "boundary=" not in content_type:
        raise ValueError("multipart/form-data 缺少 boundary")
    preamble = (f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n").encode("utf-8")
    message = BytesParser(policy=_email_policy.default).parsebytes(preamble + raw)
    if not message.is_multipart():
        raise ValueError("multipart body 解析失败：不是多段内容")
    fields, files = {}, {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        payload = part.get_payload(decode=True) or b""
        filename = part.get_filename()
        if name == "file" or filename is not None:
            files[name] = payload
        else:
            charset = part.get_content_charset() or "utf-8"
            try:
                fields[name] = payload.decode(charset, "replace").strip()
            except LookupError:
                fields[name] = payload.decode("utf-8", "replace").strip()
    return fields, files


def _format_asr_transcription(text, language=None):
    """模型输出 `language <Chinese><asr_text>正文` → (language, transcription)。"""
    parsed = _asr_processor.parse(text, language)
    return parsed.get("language"), (parsed.get("transcription") or "").strip()


class Handler(BaseHTTPRequestHandler):

    server_version = "flashengine-openai/0.2"

    def setup(self):
        super().setup()
        self._box = {"n": 0}
        self.wfile = _CountingWriter(self.wfile, self._box)
        self._t0 = time.perf_counter()
        self._n0 = 0
        self._status = 200
        self._rid = None
        self._headers_sent = False
        self._sse_started = False
        try:
            self.connection.settimeout(_socket_timeout)
        except OSError:
            pass

    def log_message(self, fmt, *args):
        pass    # 默认访问日志由 [HTTP] 行取代

    def send_response(self, code, message=None):
        self._status = code
        super().send_response(code, message)

    def end_headers(self):
        super().end_headers()
        self._headers_sent = True

    def _http_begin(self):
        self._t0 = time.perf_counter()
        self._n0 = self._box["n"]
        self._status = 200
        self._rid = None

    def _http_end(self):
        global _ui_polls
        dur_ms = (time.perf_counter() - self._t0) * 1000
        nbytes = self._box["n"] - self._n0
        if self.command == "GET" and self.path.split("?", 1)[0] in _QUIET_HTTP_PATHS:
            with _gen_lock:
                _ui_polls += 1
            return
        _log("HTTP", f"{self._rid or '-'} {self.command} {self.path} {self._status} "
                     f"client={self.client_address[0]} {nbytes}B {dur_ms:.0f}ms")


    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def do_OPTIONS(self):
        self._http_begin()
        try:
            self.send_response(204)
            self._cors()
            self.end_headers()
        finally:
            self._http_end()


    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._bytes(body, "application/json", code)

    def _write_sse(self, obj):
        """写一个 SSE 数据块（``data: <json>\\n\\n``）。"""
        payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.wfile.write(b"data: " + payload + b"\n\n")
        self.wfile.flush()

    def _bytes(self, body, content_type, code=200, headers=()):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for key, value in headers:
            self.send_header(key, value)
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def _error(self, message, code=500):
        kind = ("rate_limit_error" if code == 429 else
                "server_error" if code >= 500 else "invalid_request_error")
        self._json(
            {"error": {"message": message, "type": kind}}, code)

    def _reply_error(self, message, code=500):
        """头已发出后绝不重发 HTTP 状态行；SSE 已开始时只写错误事件。"""
        if self._sse_started:
            try:
                self._write_sse({"error": {
                    "message": message,
                    "type": "server_error" if code >= 500 else "invalid_request_error",
                }})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (OSError, ValueError):
                pass
            return
        if not self._headers_sent:
            self._error(message, code)

    def _read_body(self):
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            raise ValueError("Content-Length is required")
        try:
            n = int(raw_len)
        except (TypeError, ValueError):
            raise ValueError("invalid Content-Length") from None
        if n < 0:
            raise ValueError("invalid Content-Length")
        if n > _max_body_bytes:
            raise OverflowError(
                f"request body too large: {n} bytes > {_max_body_bytes}")
        raw = self.rfile.read(n) if n else b""
        if len(raw) != n:
            raise ValueError("incomplete request body")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("request body must be valid UTF-8") from None
        self._raw_request_body = text
        return json.loads(text)

    def _check_auth(self):
        if not _api_key:
            return True
        auth = self.headers.get("Authorization", "")
        return hmac.compare_digest(
            auth.encode("utf-8", "surrogateescape"),
            f"Bearer {_api_key}".encode("utf-8"),
        )


    def do_GET(self):
        self._http_begin()
        try:
            path = urlsplit(self.path).path
            # 健康/就绪探针不鉴权：托管脚本与编排系统要先能问「能不能接流量」，
            # 而且它们不返回任何请求数据。其余 /v1/* 仍按 --api-key 校验。
            if path in ("/healthy", "/healthz", "/health", "/v1/health"):
                ready = _is_ready()
                self._bytes(b"OK" if ready else b"NOT_READY", "text/plain",
                            200 if ready else 503)
                return
            if path in ("/ready", "/readyz"):
                ready = _is_ready()
                self._json({"status": "ok" if ready else "not_ready", "pid": os.getpid(),
                            "service": SERVICE_NAME, "version": VERSION},
                           200 if ready else 503)
                return
            if ((path.startswith("/v1/") or path in ("/stats", "/models"))
                    and not self._check_auth()):
                self._error("invalid api key", 401)
                return
            if path == "/v1/runtime":
                if engine is None:
                    self._error("engine is not ready", 503)
                    return
                with engine_lock:
                    snapshot = engine.runtime_snapshot()
                self._json(snapshot)
                return
            if _ui_enabled and path in ("/", "/index.html", "/ui", "/webui"):
                body = _webui_html()
                if body is None:
                    self._error("webui.html is missing next to scripts/openai_server.py", 404)
                    return
                self._bytes(body, "text/html; charset=utf-8",
                            headers=(("Cache-Control", "no-store"),))
                return
            if _ui_enabled and path in ("/v1/stats", "/stats"):
                self._json(_stats_json())
                return
            if path in ("/v1/models", "/models"):
                # 基座 + 每个已注册适配器各自是一个可选 model id（LoRA 容器语义）。
                data = [{
                    "id": _model_name,
                    "object": "model",
                    "created": 0,
                    "owned_by": "flashengine",
                }]
                for name, _ in _lora_modules:
                    data.append({
                        "id": name,
                        "object": "model",
                        "created": 0,
                        "owned_by": "flashengine",
                        "parent": _model_name,
                    })
                self._json({"object": "list", "data": data})
                return
            if path in ("/metrics", "/v1/metrics"):
                self._bytes(_prometheus_metrics(),
                            "text/plain; version=0.0.4; charset=utf-8")
                return
            self._error(f"unknown path: {path}", 404)
        finally:
            self._http_end()

    def do_POST(self):
        self._http_begin()
        try:
            path = urlsplit(self.path).path
            if path not in ("/v1/chat/completions", "/v1/completions",
                            "/v1/audio/transcriptions"):
                self._error(f"unknown path: {path}", 404)
                return
            if not self._check_auth():
                self._error("invalid api key", 401)
                return
            if not _is_ready():
                self._error("engine is not ready", 503)
                return
            if path == "/v1/audio/transcriptions":
                # 音频端点吃 multipart/form-data，不能走 _read_body 的 JSON 解析。
                self._transcribe()
                return
            try:
                body = self._read_body()
            except OverflowError as exc:
                self._error(str(exc), 413)
                return
            except ValueError as exc:
                self._error(f"invalid json body: {exc}", 400)
                return
            self._raw_request_id = f"raw-{time.time_ns()}-{threading.get_ident()}"
            _log_raw_input(self._raw_request_id, path, self._raw_request_body)
            mode = "chat" if path == "/v1/chat/completions" else "completion"
            try:
                self._generate(body, mode)
            except Exception as exc:
                _log("ERROR", f"unhandled request error: {exc}")
                self._reply_error(f"request failed: {exc}", 500)
        finally:
            self._http_end()

    # ------------------------------------------------------------------
    # POST /v1/audio/transcriptions（Qwen3-ASR）
    # ------------------------------------------------------------------
    def _transcribe_error(self, message, code=400):
        with _gen_lock:
            _metrics_total["transcription_errors"] += 1
        self._reply_error(message, code)

    def _read_multipart(self):
        """读取 multipart 请求体并解析；超限/格式错误抛 ValueError。"""
        try:
            n = int(self.headers.get("Content-Length", 0))
        except (TypeError, ValueError):
            raise ValueError("Content-Length 无效")
        if n <= 0:
            raise ValueError("请求体为空")
        if n > _asr_max_upload_bytes:
            raise ValueError(f"上传过大: {n} 字节 > 上限 {_asr_max_upload_bytes} 字节")
        raw = self.rfile.read(n)
        if len(raw) != n:
            raise ValueError("请求体长度与 Content-Length 不一致")
        fields, files = _parse_multipart_form(self.headers.get("Content-Type", ""), raw)
        return fields, files

    def _transcribe(self):
        """OpenAI 兼容的语音转写：字段 file / model / language / response_format。

        ``response_format`` 支持 ``json``（默认，返回 ``{"text": ...}``）与
        ``text``（纯文本 body）。``model`` 只做展示/忽略——单模型服务不按请求
        切换权重；``language`` 传官方语言名（如 "Chinese"/"English"）可强制语言。
        """
        req_id = f"transcribe-{time.time_ns()}"
        rid = req_id[-6:]
        self._rid = rid
        if _asr_processor is None:
            self._transcribe_error(
                "current model does not support audio transcription "
                "(only Qwen3-ASR models expose /v1/audio/transcriptions)", 400)
            return
        try:
            fields, files = self._read_multipart()
        except ValueError as exc:
            self._transcribe_error(f"invalid multipart body: {exc}", 400)
            return

        audio_bytes = files.get("file")
        if not audio_bytes:
            self._transcribe_error("missing 'file' field (wav audio)", 400)
            return
        response_format = (fields.get("response_format") or "json").lower()
        if response_format not in ("json", "text"):
            self._transcribe_error(
                f"unsupported response_format: {response_format} (json|text)", 400)
            return
        language = fields.get("language") or None
        requested_model = fields.get("model") or ""

        from flashengine.asr_processor import audio_kwargs, decode_audio_bytes

        try:
            waveform = decode_audio_bytes(audio_bytes)
        except Exception as exc:
            self._transcribe_error(f"audio decode failed: {exc}", 400)
            return
        duration = len(waveform) / 16000.0

        # mel + prompt 构造是 CPU 侧（tokenizer 也在这里），串行化以免并发请求争用；
        # 计时统计只包住引擎推进（[DONE] 的 E2E 含 HTTP 与这一段）。
        try:
            with _asr_build_lock:
                built = _asr_processor.build(waveform, language=language)
            audio = audio_kwargs(built)
        except Exception as exc:
            self._transcribe_error(f"audio preprocessing failed: {exc}", 400)
            return
        prompt_ids = list(built["input_ids"])
        remaining = _max_model_len - len(prompt_ids)
        if remaining < 8:
            self._transcribe_error(
                f"prompt is {len(prompt_ids)} tokens and leaves <8 for output "
                f"(max_model_len={_max_model_len}); split audio into shorter chunks "
                f"(recommended <=30s)", 400)
            return
        max_tokens = min(_asr_max_tokens, remaining)

        sampling = SamplingParams(temperature=0.0, max_tokens=max_tokens)
        try:
            with engine_lock:
                seq = engine.add_request(prompt_ids, sampling, audio=audio)
                st = _Request(seq, max_tokens, rid, t_http=self._t0)
                st.connection = self.connection
                st.endpoint = self.path
                st.stream = False
                st.client = self.client_address[0]
                st.temperature = 0.0
                st.thinking = "off"
                st.preview = (f"audio={duration:.2f}s lang={language or 'auto'} "
                              f"model={requested_model or _model_name}")
                st.execution_path = _execution_path(0.0)
                st.preempt0 = engine.scheduler.stats["preemptions"]
                _active[seq.seq_id] = st
                _wakeup.set()
        except Exception as exc:
            self._transcribe_error(f"audio request rejected: {exc}", 400)
            return

        try:
            text, reason, ct = _run_llm(st, [], None)
            _log_done(st, ct, reason, text)
        except (BrokenPipeError, ConnectionResetError, OSError):
            _cancel_http(st)
            return
        except Exception as exc:
            _cancel_http(st)
            _log("ERROR", f"{rid} transcription failed: {exc}")
            self._transcribe_error(f"transcription failed: {exc}", 500)
            return

        predicted_language, transcription = _format_asr_transcription(text, language)
        with _gen_lock:
            _metrics_total["transcription_requests"] += 1
            _metrics_total["transcription_audio_seconds"] += duration
        _log("INFO", f"{rid} asr audio={duration:.2f}s lang={language or 'auto'} "
                     f"detected={predicted_language or 'n/a'} "
                     f"chars={len(transcription)}")
        if response_format == "text":
            self._bytes(transcription.encode("utf-8"), "text/plain; charset=utf-8")
        else:
            self._json({"text": transcription})


    def _generate(self, body, mode):
        if not isinstance(body, dict):
            self._error("JSON body must be an object", 400)
            return
        try:
            model = body.get("model", _model_name)
            if model is not None and not isinstance(model, str):
                raise ValueError("'model' must be a string")
            raw_stream = body.get("stream", False)
            if not isinstance(raw_stream, bool):
                raise ValueError("'stream' must be a boolean")
            stream = raw_stream
            raw_n = body.get("n", 1)
            if isinstance(raw_n, bool) or not isinstance(raw_n, int):
                raise ValueError("'n' must be an integer")
            n = raw_n
            raw_max_tokens = body.get(
                "max_tokens", body.get("max_completion_tokens"))
            auto_continue = raw_max_tokens is None
            if auto_continue:
                requested_max_tokens = None
            else:
                if isinstance(raw_max_tokens, bool) or not isinstance(raw_max_tokens, int):
                    raise ValueError("'max_tokens' must be a positive integer")
                requested_max_tokens = raw_max_tokens
        except (TypeError, ValueError) as exc:
            self._error(f"invalid request parameters: {exc}", 400)
            return
        # 多 LoRA 路由：model 缺省 = 基座；等于某个适配器名 = 走该适配器；
        # 其它未知名字直接 400（不静默回落到基座，避免用户以为生效了）。
        if model and model != _model_name and model not in _lora_slots:
            self._error(
                f"unknown model {model!r}; available: "
                f"{[_model_name] + [name for name, _ in _lora_modules]}", 400)
            return
        lora_request = (LoRARequest(lora_name=model)
                        if model and model != _model_name else None)
        if n != 1:
            self._error("'n' != 1 is not supported", 400)
            return
        if requested_max_tokens is not None and requested_max_tokens < 1:
            self._error("'max_tokens' must be a positive integer when supplied; "
                        "omit it for automatic EOS continuation", 400)
            return
        try:
            raw_temperature = body.get("temperature")
            temperature = (_default_temperature if raw_temperature is None
                           else raw_temperature)
            if isinstance(temperature, bool):
                raise ValueError("temperature 不允许布尔值")
            temperature = float(temperature)
            if not math.isfinite(temperature):
                raise ValueError("temperature 不允许 NaN 或无穷大")
            temperature = max(temperature, 0.0)    # 0 = greedy
            raw_top_p = body.get("top_p")
            top_p = _default_top_p if raw_top_p is None else raw_top_p
            if isinstance(top_p, bool):
                raise ValueError("top_p 不允许布尔值")
            top_p = float(top_p)
            if not math.isfinite(top_p):
                raise ValueError("top_p 不允许 NaN 或无穷大")
            top_p = min(max(top_p, 1e-6), 1.0)
            raw_top_k = body.get("top_k")
            if raw_top_k is None:
                top_k = _default_top_k
            else:
                if isinstance(raw_top_k, bool) or not isinstance(raw_top_k, int):
                    raise ValueError("top_k 必须是非负整数")
                top_k = max(raw_top_k, 0)
            # 速度口径：ignore_eos=true 时忽略 EOS、一直生成到 max_tokens，
            # 让不同模型/适配器的输出长度一致，TPS 不被「谁话多」污染。
            raw_ignore_eos = body.get("ignore_eos", False)
            if not isinstance(raw_ignore_eos, bool):
                raise ValueError("ignore_eos 必须是布尔值")
            ignore_eos = raw_ignore_eos
        except (TypeError, ValueError) as exc:
            self._error(f"invalid sampling parameters: {exc}", 400)
            return
        stop = body.get("stop")
        if stop is None:
            stop = []
        elif isinstance(stop, str):
            stop = [stop]
        elif isinstance(stop, list) and all(isinstance(s, str) for s in stop):
            stop = [s for s in stop if s]
        else:
            self._error("'stop' must be a string or an array of strings", 400)
            return
        stream_options = body.get("stream_options") or {}
        if not isinstance(stream_options, dict):
            self._error("'stream_options' must be an object", 400)
            return
        include_usage = stream_options.get("include_usage", False)
        if not isinstance(include_usage, bool):
            self._error("'stream_options.include_usage' must be a boolean", 400)
            return

        # ---- 工具调用 / 结构化输出字段（非法组合一律 400 + 中文可读信息）----
        try:
            (tools, tool_mode, choice_name, response_format,
             parallel_calls) = _request_tool_fields(body, mode)
            template_kwargs = _chat_template_kwargs(body) if mode == "chat" else {}
            constrained = _constraint_kind(tools, tool_mode, response_format)
            # tool_choice="none" = 客户端明确要求"不调用工具"：连工具定义都不放进 prompt，
            # 模型自然只答正文；响应也不解析工具调用（否则会把自发的调用当 tool_calls 返回）。
            template_tools = tools if tool_mode != "none" else None
            parse_tools = template_tools
            enable_thinking = _resolve_enable_thinking(
                body, template_kwargs, constrained is not None)
        except ValueError as exc:
            self._error(str(exc), 400)
            return

        reserve = requested_max_tokens if requested_max_tokens is not None else _default_reserve
        reserve = min(max(reserve, 1), _max_model_len - 1)
        prompt_cap = _max_model_len - reserve
        dropped = 0
        prompt_t0 = time.perf_counter()
        try:
            if mode == "chat":
                if not body.get("messages"):
                    raise ValueError("'messages' is required")
                # 「输出无上限」的客户端（pi 会传 max_completion_tokens=24576）把预留
                # 顶到 max_model_len 附近，prompt 预算会被压到几 K 而被迫裁历史。完整
                # prompt 装得下时优先压输出预留（保底 _min_reserve token），不裁历史。
                full_ids = _template_ids(
                    normalize_messages(body["messages"]), tools=template_tools,
                    template_kwargs=template_kwargs, enable_thinking=enable_thinking)
                _floor = min(_default_reserve, _max_model_len - 1)
                if len(full_ids) > prompt_cap and len(full_ids) <= _max_model_len - _floor:
                    reserve = _max_model_len - len(full_ids)
                    prompt_cap = _max_model_len - reserve
                if len(full_ids) <= prompt_cap:
                    prompt_ids, dropped = full_ids, 0
                else:
                    prompt_ids, dropped = _chat_prompt_ids_fit(
                        body["messages"], enable_thinking, prompt_cap,
                        tools=template_tools, template_kwargs=template_kwargs,
                        full_ids=full_ids)
                if dropped:
                    _log("WARN", f"context eviction: dropped {dropped} oldest message(s) "
                                 f"(prompt<={prompt_cap}tok reserve={reserve} "
                                 f"max_model_len={_max_model_len})")
            else:
                prompt_ids = _completion_prompt_ids(body)
                if len(prompt_ids) > prompt_cap:
                    dropped = len(prompt_ids) - prompt_cap
                    prompt_ids = prompt_ids[-prompt_cap:]    # 保尾部（最新内容）
                    _log("WARN", f"completion prompt truncated {dropped} oldest tokens "
                                 f"(prompt<={prompt_cap}tok)")
        except Exception as exc:
            try:
                _roles = [m.get("role") for m in (body.get("messages") or [])]
            except Exception:
                _roles = []
            import traceback as _tb
            _where = " | ".join(_tb.format_exc().strip().splitlines()[-3:])
            _log("WARN", f"prompt build failed: {exc} | msgs={len(_roles)} roles={_roles[:8]}")
            _log("WARN", f"  at {_where}")
            self._error(f"prompt build failed: {exc}", 400)
            return
        if not prompt_ids:
            self._error("prompt must contain at least one token", 400)
            return
        prompt_build_ms = (time.perf_counter() - prompt_t0) * 1000.0

        remaining = _max_model_len - len(prompt_ids)
        max_tokens = (min(requested_max_tokens, remaining)
                      if requested_max_tokens is not None else remaining)
        max_tokens = max(1, max_tokens)

        constraint = None
        if constrained is not None:
            try:
                constraint = _build_constraint(
                    constrained, tools, choice_name, response_format)
            except ValueError as exc:
                self._error(f"约束构建失败：{exc}", 400)
                return
            except Exception as exc:     # 约束层内部错误不当成客户端错误
                _log("ERROR", f"约束构建内部错误：{exc}")
                self._error(f"约束构建失败：{exc}", 500)
                return

        req_id = f"chatcmpl-{time.time_ns()}" if mode == "chat" else f"cmpl-{time.time_ns()}"
        rid = req_id[-6:]
        self._rid = rid    # [HTTP] 行关联

        sampling = SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            top_k=top_k,
            ignore_eos=ignore_eos)
        rejected = None
        # 约束对象随请求进引擎（引擎挂到内部 Sequence 上，采样前按状态落掩码）。登记
        # _active 必须与 add 在同一把锁内完成：否则驱动线程可能先把这条请求跑完，HTTP
        # 线程却还没登记，等待会永远落空。
        with engine_lock:
            try:
                seq = engine.add_request(prompt_ids, sampling, lora_request=lora_request,
                                          constraint=constraint)
            except ValueError as exc:
                seq = None
                rejected = (400, f"invalid request: {exc}")
            except Exception as exc:
                seq = None
                from flashengine.engine.requests import RequestCapacityError
                if isinstance(exc, RequestCapacityError):
                    rejected = (429, f"server overloaded: {exc}")
                else:
                    rejected = (500, f"request rejected: {exc}")
            if seq is not None:
                st = _Request(seq, None if auto_continue else max_tokens, rid,
                              t_http=self._t0, auto_continue=auto_continue)
                st.prompt_build_ms = prompt_build_ms
                st.connection = self.connection
                st.endpoint = self.path
                st.raw_request_id = self._raw_request_id
                st.stream = stream
                st.client = self.client_address[0]
                st.temperature = temperature
                st.top_p = top_p
                st.top_k = top_k
                st.thinking = "off" if enable_thinking is False else "on"
                st.evicted = dropped
                st.tools = len(tools or ())
                st.tool_mode = tool_mode
                st.constraint = getattr(constraint, "name", None)
                # 带 tools / response_format 的请求走"保留协议标记"的解码口径。
                st.protocol_aware = _needs_buffered_stream(parse_tools, response_format)
                st.preview = _preview(body, mode)
                st.execution_path = _execution_path(temperature)
                st.preempt0 = engine.scheduler.stats["preemptions"]
                _active[seq.seq_id] = st
                _wakeup.set()
                if st.execution_path == "eager_spec(sampling)" and st.execution_path not in _warned_execution_paths:
                    _warned_execution_paths.add(st.execution_path)
                    _log(
                        "WARN",
                        "Speculative Graph requires greedy sampling on this backend; "
                        "this request keeps its stochastic sampling semantics and falls back to eager spec. "
                        "Use temperature=0 for the benchmark-equivalent Graph path.",
                    )
        if rejected is not None:
            self._error(rejected[1], rejected[0])
            return

        usage = {
            "prompt_tokens": st.prompt_tokens,
            "completion_tokens": None,
            "total_tokens": None,
        }

        def emit(delta_text):
            payload = json.dumps(
                _chunk(req_id, model, mode, delta_text), ensure_ascii=False
            ).encode("utf-8")
            self.wfile.write(b"data: " + payload + b"\n\n")
            self.wfile.flush()

        buffered = _needs_buffered_stream(parse_tools, response_format)
        # 增量流式只在「解码口径确定不会改写正文」时才安全：hermes 协议的调用标记是
        # 固定字面量，可以边发边拦。挂约束（路径/禁词）时输出由语法机决定，必须整段
        # 缓冲后按解析结果发，否则客户会先收到模型正文再被告知这是 tool_calls。
        incremental_tools = (buffered and bool(parse_tools) and response_format is None
                             and _resolved_protocol == "hermes" and enable_thinking is False
                             and not stop and constrained is None
                             and not getattr(engine.config, "enable_constraints", False))
        st.incremental_protocol = incremental_tools
        try:
            if not stream:
                text, reason, ct = _run_llm(st, stop, None)
                parsed = _parse_result(text, parse_tools, response_format)
                finish = ("tool_calls"
                          if (parsed is not None and parsed.tool_calls) else reason)
                usage.update(completion_tokens=ct, total_tokens=st.prompt_tokens + ct)
                _log_done(st, ct, finish, text)
                message = _assistant_message(text, parsed) if mode == "chat" else None
                self._json(_openai_body(req_id, model, mode, text, finish, usage,
                                        message=message))
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self._cors()
            self.end_headers()
            self._sse_started = True

            if incremental_tools:
                from flashengine.streaming import HermesTextStream
                incremental = HermesTextStream()
                self._write_sse(_chunk(req_id, model, mode, role=True))

                def emit_safe(delta):
                    safe = incremental.feed(delta)
                    if safe:
                        self._write_sse(_chunk(req_id, model, mode, delta={"content": safe}))

                text, reason, ct = _run_llm(st, stop, emit_safe)
                parsed = _parse_result(text, parse_tools, response_format)
                finish = "tool_calls" if parsed and parsed.tool_calls else reason
                _log_done(st, ct, finish, text)
                content = (parsed.content or "") if parsed else ""
                if not content.startswith(incremental.sent):
                    raise RuntimeError("工具协议解析改写了已发送的正文")
                remaining = content[len(incremental.sent):]
                # An invalid or truncated tool candidate must never leak markup.
                if remaining and "<tool_call" not in remaining and "<function" not in remaining:
                    self._write_sse(_chunk(req_id, model, mode, delta={"content": remaining}))
                if parsed and parsed.reasoning_content:
                    self._write_sse(_chunk(req_id, model, mode,
                                           delta={"reasoning_content": parsed.reasoning_content}))
                if parsed and parsed.tool_calls:
                    for delta in _tool_call_deltas(parsed.tool_calls):
                        self._write_sse(_chunk(req_id, model, mode, delta=delta))
                self._write_sse(_chunk(req_id, model, mode, finish_reason=finish))
            elif buffered:
                # 工具/结构化请求：先整段缓冲再发。模型原生协议标记（<tool_call> /
                # <function ...> / DeepSeek 专用 token）绝不能当 content 流出去。
                text, reason, ct = _run_llm(st, stop, None)
                parsed = _parse_result(text, parse_tools, response_format)
                finish = ("tool_calls"
                          if (parsed is not None and parsed.tool_calls) else reason)
                _log_done(st, ct, finish, text)
                for chunk in _buffered_stream_chunks(req_id, model, mode, parsed,
                                                     finish):
                    self._write_sse(chunk)
            else:
                # 普通请求走原流式路径（逐 token 增量解码与推送，行为与性能口径不变）。
                if mode == "chat":
                    self._write_sse(_chunk(req_id, model, mode, role=True))
                text, reason, ct = _run_llm(st, stop, emit)
                _log_done(st, ct, reason, text)
                self._write_sse(_chunk(req_id, model, mode, finish_reason=reason))

            if include_usage:
                usage.update(completion_tokens=ct, total_tokens=st.prompt_tokens + ct)
                usage_chunk = {
                    "id": req_id,
                    "object": "chat.completion.chunk" if mode == "chat" else "text_completion",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [],
                    "usage": usage,
                }
                self._write_sse(usage_chunk)

            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            _cancel_http(st)  # 客户端断开：请求已在 _run_llm 内跑完/中止
        except Exception as exc:
            _cancel_http(st)
            _log("ERROR", f"{rid} generation failed: {exc}")
            self._reply_error(f"generation failed: {exc}", 500)


class _ServerObserver(EngineObserver):
    def on_schedule(self, seqs, is_prefill, timestamp):
        for seq in seqs:
            st = _active.get(seq.seq_id)
            if st is not None and st.t_started is None:
                st.t_started = timestamp
                st.cached_prompt_tokens = seq.num_cached_tokens
                _log_request(st)

    def on_commit(self, seqs, committed, timestamp):
        with _gen_lock:
            for seq, toks in zip(seqs, committed):
                st = _active.get(seq.seq_id)
                if seq.draft_page_limit_reached:
                    if st is not None:
                        st.execution_path = "spec_then_target" if st.spec_rounds else "target_only"
                    continue
                n = len(toks)
                if st is not None:
                    if seq.draft_graph_limit_fallback and st.execution_path == "spec_graph":
                        st.execution_path = "spec_graph_then_eager" if st.spec_rounds else "eager_spec"
                    st.spec_rounds += 1
                    st.spec_committed += n
                _window["spec_rounds"] += 1
                _window["spec_committed"] += n
                _metrics_total["spec_rounds"] += 1
                _metrics_total["spec_committed_tokens"] += n
                _metrics_total["spec_accepted_tokens"] += max(n - 1, 0)


def _terminate_gracefully(signum, frame):
    """把托管服务的 SIGTERM 转成可清理退出：走 KeyboardInterrupt 的 finally 路径释放引擎。

    直接 os._exit 会漏掉 NPU 上下文释放与子 rank 回收，长跑板上会留下占卡进程。
    """
    raise KeyboardInterrupt


def _build_parser():
    """HTTP 服务的命令行定义。

    独立成函数是为了让 host 侧契约测试能在没有 torch 的环境里校验参数面
    （``RuntimeSettings.server_arguments`` 生成的参数必须始终被这个 parser 接受）。
    """
    parser = argparse.ArgumentParser(description="FlashEngine OpenAI-compatible server (TP=1)")
    parser.add_argument("model", nargs="?")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--api-key-env", default="FLASHENGINE_API_KEY",
                        help="从该环境变量读取 API key（优先于 --api-key 之外的空值），"
                             "避免密钥出现在命令行与进程表里")
    parser.add_argument("--kv-blocks", type=int, default=None, help="固定可分配 KV 页数，默认按显存预算计算")
    parser.add_argument("--decode-linear-backend", choices=("selective", "functional"),
                        default=None,
                        help="单 token FP16 Linear 的候选与对照开关（仅 ascend310p 生效；"
                             "不指定则沿用 LITEQ_DECODE_LINEAR_BACKEND 或后端默认 functional）")
    parser.add_argument("--greedy-backend", choices=("npu", "cpu"), default=None,
                        help="greedy 归约位置（仅 ascend310p 生效；不指定则沿用 "
                             "LITEQ_GREEDY_BACKEND 或后端默认 npu）")
    parser.add_argument("--fp16-only", action="store_true",
                        help="FP16 专用守卫：拒绝量化检查点并把计算参数固定为 FP16")
    parser.add_argument("--recurrent-snapshot-stride", type=int, default=1,
                        help="每 stride 个 KV 块存一份 GDN 状态快照（默认 1=每个块边界）；"
                             "小页(16)建议 8，否则 256 MiB 只装 5 份、前缀复用基本失效")
    parser.add_argument(
        "--dflash-max-spec-context", type=int, default=0,
        help="块草稿（DFlash/DSpark）的启用上限：序列长度到此值后只跑主模型单 token 解码；"
             "0 = 不启用（默认）")
    # 多 LoRA：可重复传入；请求体的 model 字段填适配器名即可路由到对应适配器。
    parser.add_argument("--reserve-output", type=int, default=512)
    parser.add_argument("--tool-protocol", default="auto", choices=("auto",) + PROTOCOLS,
                        help="模型原生工具调用协议；auto = 按 chat template 探测（默认）")
    parser.add_argument("--no-path-constraints", action="store_true",
                        help="关闭约束解码（默认开启）：工具/JSON 请求退化为「不约束、只解析」")
    parser.add_argument("--max-tools", type=int, default=64,
                        help="单个请求的 tools 数量上限，默认 64")
    parser.add_argument("--asr-max-tokens", type=int, default=256,
                        help="音频转写默认输出上限，默认 256（Qwen3-ASR 官方推荐；长音频可调大）")
    parser.add_argument("--asr-max-upload-mb", type=int, default=32,
                        help="POST /v1/audio/transcriptions 的请求体上限（MB），默认 32")
    parser.add_argument("--stats-interval", type=float, default=10.0)
    parser.add_argument("--no-ui", action="store_true")
    parser.add_argument(
        "--raw-log", default=None, metavar="PATH",
        help="把每次请求的模型原始输出（完整生成文本 + 元信息）以 JSONL 追加写入该文件；"
             "默认关闭")
    parser.add_argument(
        "--webui", default=None, metavar="HTML",
        help="Web 控制台 HTML 文件路径（默认 scripts/webui.html；"
             "内置可选 scripts/webui-aero.html）")
    from scripts import add_engine_arguments
    add_engine_arguments(parser, server=True)
    return parser


def main(argv=None):
    global engine, _tokenizer, _eos, _eos_ids, _model_name, _api_key
    global SamplingParams, Sequence
    global _default_temperature, _default_top_p, _default_top_k
    global _max_model_len, _default_thinking, _default_reserve
    global TPS_INTERVAL, _ui_html_path, _engine_failure
    global _asr_processor, _asr_max_tokens, _asr_max_upload_bytes
    global _tool_protocol, _resolved_protocol, _enable_path_constraints, _max_tools

    parser = _build_parser()
    from scripts import parse_args
    args = parse_args(parser, argv)

    if args.max_tools < 1:
        parser.error("--max-tools 必须为正整数")
    enable_prefix_cache = not args.no_prefix_cache
    # 310P 算子选择开关必须在后端导入/初始化之前进环境变量。只有显式传参才写：
    # 未传时保留用户导出的 LITEQ_* （后端据此决定，默认 functional/npu）。
    if args.decode_linear_backend is not None:
        os.environ["LITEQ_DECODE_LINEAR_BACKEND"] = args.decode_linear_backend
    if args.greedy_backend is not None:
        os.environ["LITEQ_GREEDY_BACKEND"] = args.greedy_backend
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, _terminate_gracefully)

    # 先给一行反馈：torch/torch_npu 导入在板卡上需 ~20s，期间没有任何输出。
    print("[FlashEngine] Importing runtime (torch / torch_npu / transformers, "
          "may take ~20s on Ascend boards) ...", flush=True)

    from flashengine import LLM, SamplingParams
    from flashengine.engine.sequence import Sequence

    global _ui_enabled
    # API key 优先取显式参数，其次取环境变量：托管服务不把密钥写进 argv/状态文件。
    _api_key = args.api_key or (os.getenv(args.api_key_env) if args.api_key_env else None) or None
    _default_temperature = args.temperature
    _default_top_p = args.top_p
    _default_top_k = args.top_k
    _default_thinking = False if args.no_think else None
    _default_reserve = max(1, args.reserve_output)
    TPS_INTERVAL = max(0.0, args.stats_interval)
    _tool_protocol = args.tool_protocol
    _enable_path_constraints = not args.no_path_constraints
    _max_tools = max(1, args.max_tools)
    _ui_enabled = not args.no_ui
    _ui_html_path = args.webui or None
    _open_raw_log(args.raw_log)

    from scripts import engine_kwargs
    kwargs, lora_modules = engine_kwargs(args)
    kwargs.update(model=args.model, enable_prefix_cache=enable_prefix_cache,
                  dflash_max_spec_context=args.dflash_max_spec_context,
                  enable_path_constraints=_enable_path_constraints,
                  recurrent_snapshot_stride=args.recurrent_snapshot_stride,
                  fp16_only=args.fp16_only)
    if args.kv_blocks is not None:
        kwargs["num_kvcache_blocks"] = args.kv_blocks
    engine = LLM(**kwargs)
    if os.environ.get("FE_DIAG_REQUIRE_PREFIX_CACHE") == "1":
        assert engine.config.enable_prefix_cache and engine.scheduler.block_manager.enable_prefix_cache, "prefix cache not active"
        print("[FE_ENGINE_DIAG] prefix_cache_active=True", flush=True)
    _tokenizer = engine.tokenizer
    _eos = engine.scheduler.eos
    eos_ids = getattr(engine.config, "eos_ids", None) or (
        [_eos] if _eos is not None else [])
    _eos_ids = frozenset(eos_ids)
    _max_model_len = engine.config.max_model_len
    _model_name = args.model.rstrip("/").rsplit("/", 1)[-1]
    global _lora_modules, _lora_slots
    _lora_modules = lora_modules
    if lora_modules:
        manager = engine.model_runner.lora
        _lora_slots = {name: manager.slot_of(name) for name, _ in lora_modules}
    _asr_max_tokens = max(1, args.asr_max_tokens)
    _asr_max_upload_bytes = max(1, args.asr_max_upload_mb) * 1024 * 1024
    # 工具协议在拿到 tokenizer 之后解析一次（auto 按 chat template 特征探测）；
    # 请求路径只读结果，不重复探测。显式取值由 argparse choices 保证合法，这里只是兜底。
    try:
        _resolved_protocol = resolve_protocol(_tool_protocol, _tokenizer)
    except ValueError as exc:
        _log("WARN", f"工具协议解析失败（{exc}），回退 hermes")
        _resolved_protocol = "hermes"
    _configure_special_stripping(_tokenizer, _resolved_protocol)
    # 预热 chat template 编译，避免首个请求承担模板首次渲染的约百毫秒开销。
    try:
        _template_ids([{"role": "user", "content": "warmup"}],
                      enable_thinking=False)
    except Exception:
        pass
    # 只有音频目标模型才初始化 AsrProcessor；其它模型保持端点存在但返回 400，
    # 这样客户端探测 /v1/audio/transcriptions 时拿到明确错误而不是 404。
    if getattr(engine.config.target_adapter, "audio_input", False):
        from flashengine.asr_processor import AsrProcessor
        _asr_processor = AsrProcessor.from_pretrained(args.model)
    else:
        _asr_processor = None
    engine.observer = _ServerObserver()
    engine.reset_measurement_stats()
    engine_thread = threading.Thread(
        target=_engine_loop, name="flashengine-engine", daemon=True)
    engine_thread.start()
    stats_thread = None
    if TPS_INTERVAL > 0:
        stats_thread = threading.Thread(
            target=_tps_loop, name="flashengine-stats", daemon=True)
        stats_thread.start()

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = False
    httpd.block_on_close = True
    _log("INFO", f"Starting OpenAI-compatible API server on http://{args.host}:{args.port}/v1")
    _log("INFO", f"Served model: {_model_name} (source={args.model})")
    if _lora_modules:
        _log("INFO",
             f"LoRA adapters: {len(_lora_modules)} -> "
             f"{ {name: slot for name, slot in _lora_slots.items()} } "
             f"(max_loras={args.max_loras}, rank<={args.max_lora_rank}); "
             f"请求体 model 填适配器名即可路由")
    _log("INFO", f"Tool calls: protocol={_resolved_protocol} (requested={_tool_protocol}), "
                 f"path_constraints={'on' if _enable_path_constraints else 'off'}, "
                 f"max_tools={_max_tools}")
    if _asr_processor is not None:
        _log("INFO",
             f"ASR transcription enabled: POST /v1/audio/transcriptions "
             f"(max_tokens={_asr_max_tokens}, upload<="
             f"{_asr_max_upload_bytes // (1024 * 1024)}MB, response_format=json|text)")
    else:
        _log("INFO", "ASR transcription unavailable: target model has no audio input; "
                     "POST /v1/audio/transcriptions returns 400")
    if _ui_enabled:
        view_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
        _log("INFO",
             f"Web console (chat + live metrics): http://{view_host}:{args.port}/"
             f"{'  [api-key required by the page prompt]' if _api_key else ''}")
    else:
        _log("INFO", "Web console disabled (--no-ui); /metrics still available.")
    _log(
        "INFO",
        f"Request defaults: temperature={_default_temperature:g}, "
        f"top_p={_default_top_p:g}, top_k={_default_top_k}, thinking="
        f"{'off' if _default_thinking is False else 'on(template default)'}, "
        f"reserve_output={_default_reserve}tok, max_num_seqs="
        f"{engine.config.max_num_seqs}, chunked_prefill="
        f"{'on' if engine.config.enable_chunked_prefill else 'off'}"
        f"(budget={engine.config.max_num_batched_tokens}, partial="
        f"{engine.config.max_num_partial_prefills}), stats_interval="
        f"{TPS_INTERVAL:g}s",
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        _shutdown.set()
        _wakeup.set()
        with engine_lock:
            for st in list(_active.values()):
                _abort(st.seq)
                st.error = "server is shutting down"
                st.finished = True
                st.event.set()
            _active.clear()
        httpd.server_close()
        engine_thread.join()
        if stats_thread is not None:
            stats_thread.join()
        _close_raw_log()
        if engine is not None:
            engine.close()
            engine = None


if __name__ == "__main__":
    main()
