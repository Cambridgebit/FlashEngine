"""请求级指标计算：服务端日志、raw.jsonl 与最近请求表共用同一口径。"""

import time


def request_metrics(st, ct, *, now=None):
    """按实际调度区间计算 TTFT/TPOT/TPS/E2E；不修改请求对象。"""
    if now is None:
        now = st.t_done if st.t_done is not None else time.perf_counter()
    started = st.t_started
    prefill_ms = (st.t_first - started) * 1000 if (st.t_first and started) else 0.0
    queue_ms = (started - st.t_add) * 1000 if started else 0.0
    model_wall = now - started if started else now - st.t_add
    e2e_s = now - st.t_http
    tpot_ms = ((now - st.t_first) / (ct - 1) * 1000
               if st.t_first is not None and ct > 1 else 0.0)
    rounds = getattr(st, "spec_rounds", 0)
    committed = getattr(st, "spec_committed", 0)
    return {
        "now": now,
        "prefill_ms": prefill_ms,
        "queue_ms": queue_ms,
        "model_wall": model_wall,
        "e2e_s": e2e_s,
        "e2e_ms": e2e_s * 1000,
        "tpot_ms": tpot_ms,
        "tps": ct / model_wall if model_wall > 0 else 0.0,
        "e": committed / rounds if rounds else None,
    }
