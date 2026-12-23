#!/usr/bin/env python3
"""汇总 raw-io 回放日志：请求级指标 + agent 任务级（plan/param/final）完成时间。

用法: python3 scripts/report_rawio_tasks.py RAW.jsonl [--json SUMMARY.json] [--title TITLE]

任务划分：每个以 final（输出含 Final Answer）结尾的请求序列为一个 agent 任务；
任务完成时间 = 任务首个请求（plan）开始 -> 最后请求（final）结束（含阶段间间隔）。
"""
import argparse
import collections
import json
import statistics as st
import sys


def percentile(sorted_vals, q):
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    return sorted_vals[min(n - 1, int(round((n - 1) * q)))]


def classify(output_text, prompt_text=""):
    text = output_text or ""
    if "Final Answer" in text:
        return "final"
    if text.lstrip().startswith("{"):
        return "param"
    if "Action:" in text or "Action Input:" in text:
        return "plan"
    if "Observation:" in prompt_text:
        return "final"
    return "plan"


def load_raw(path):
    inputs = {}
    outputs = []
    for line in open(path, encoding="utf-8", errors="replace"):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if obj.get("event") == "input":
            inputs[obj["request_id"]] = obj
        elif obj.get("event") == "output":
            outputs.append(obj)
    rows = []
    for out in outputs:
        inp = inputs.get(out["request_id"])
        if inp is None:
            continue
        body = json.loads(inp["input_raw"])
        prompt = body["messages"][0]["content"] if body.get("messages") else ""
        row = dict(out)
        row["in_t"] = inp["t"]
        row["out_t"] = out["t"]
        row["kind"] = classify(out.get("output"), prompt)
        rows.append(row)
    return rows, len(inputs), len(outputs)


def split_tasks(rows):
    tasks, cur = [], []
    for i, row in enumerate(rows):
        cur.append(i)
        if row["kind"] == "final":
            tasks.append(cur)
            cur = []
    return tasks, cur


def summarize(rows):
    tasks, leftover = split_tasks(rows)
    n = len(rows)
    finishes = collections.Counter(r.get("finish") for r in rows)
    paths = collections.Counter(r.get("execution_path") for r in rows)
    span = (max(r["out_t"] for r in rows) - min(r["in_t"] for r in rows)) if rows else 0.0
    tin = sum(r.get("prompt_tokens", 0) for r in rows)
    tout = sum(r.get("completion_tokens", 0) for r in rows)

    def vals(key):
        return [r[key] for r in rows if isinstance(r.get(key), (int, float))]

    e2e = sorted(vals("e2e_ms"))
    ttft = sorted(vals("ttft_ms"))
    tpot = sorted(vals("tpot_ms"))
    tps = sorted(vals("tps"))
    e = sorted(vals("e"))
    queue = vals("queue_ms")
    prefix_hits = vals("prefix_hit_blocks")

    report = {
        "requests": n,
        "inputs": None,
        "outputs": len(rows),
        "tasks": len(tasks),
        "leftover_requests": [i + 1 for i in leftover],
        "finish": dict(finishes),
        "execution_paths": dict(paths),
        "tokens": {"input": tin, "output": tout},
        "wall_s": span,
        "agg_output_tps": tout / span if span else 0.0,
        "agg_input_tps": tin / span if span else 0.0,
        "request": {
            "e2e_ms": {"mean": sum(e2e) / len(e2e) if e2e else 0, "median": st.median(e2e) if e2e else 0,
                       "p90": percentile(e2e, 0.9)},
            "ttft_ms": {"mean": sum(ttft) / len(ttft) if ttft else 0, "median": st.median(ttft) if ttft else 0,
                        "p90": percentile(ttft, 0.9), "max": max(ttft) if ttft else 0},
            "tpot_ms": {"mean": sum(tpot) / len(tpot) if tpot else 0, "median": st.median(tpot) if tpot else 0},
            "tps": {"mean": sum(tps) / len(tps) if tps else 0, "median": st.median(tps) if tps else 0},
            "e": {"mean": sum(e) / len(e) if e else None, "median": st.median(e) if e else None},
            "queue_ms_mean": sum(queue) / len(queue) if queue else 0,
        },
        "prefix_cache": {"hit_blocks_sum": sum(prefix_hits), "requests_with_hit": sum(1 for x in prefix_hits if x > 0)},
    }
    task_wall = []
    task_sum_e2e = []
    stage = {"plan": [], "param": [], "final": []}
    patterns = collections.Counter()
    for t in tasks:
        wall = rows[t[-1]]["out_t"] - rows[t[0]]["in_t"]
        task_wall.append(wall)
        task_sum_e2e.append(sum(rows[i]["e2e_ms"] for i in t) / 1000.0)
        patterns["".join({"plan": "P", "param": "A", "final": "F"}[rows[i]["kind"]] for i in t)] += 1
        for i in t:
            stage[rows[i]["kind"]].append(rows[i]["e2e_ms"] / 1000.0)
    tw_sorted = sorted(task_wall)
    total_stage = sum(sum(v) for v in stage.values()) or 1.0
    report["task"] = {
        "count": len(tasks),
        "patterns": dict(patterns),
        "wall_s": {"mean": sum(task_wall) / len(task_wall) if task_wall else 0,
                   "median": st.median(task_wall) if task_wall else 0,
                   "p90": percentile(tw_sorted, 0.9),
                   "min": min(task_wall) if task_wall else 0,
                   "max": max(task_wall) if task_wall else 0,
                   "sum": sum(task_wall)},
        "sum_e2e_mean_s": sum(task_sum_e2e) / len(task_sum_e2e) if task_sum_e2e else 0,
        "cold_first_task_s": task_wall[0] if task_wall else 0,
        "stages": {
            k: {"count": len(v), "mean_s": sum(v) / len(v) if v else 0,
                "sum_s": sum(v), "share_pct": 100.0 * sum(v) / total_stage}
            for k, v in stage.items()
        },
    }
    return report


def render(rep, title="", raw_path=""):
    lines = []
    add = lines.append
    add("=" * 72)
    add(f" 评测报告{(' · ' + title) if title else ''}")
    if raw_path:
        add(f" raw: {raw_path}")
    add("=" * 72)
    add(f" 请求: {rep['requests']} 条 | 任务: {rep['tasks']} 个 | finish: {rep['finish']} | 路径: {rep['execution_paths']}")
    if rep["leftover_requests"]:
        add(f" 未收尾请求(无 final): {rep['leftover_requests']}")
    add("-" * 72)
    rq = rep["request"]
    add(" [请求级]")
    add(f" 总输入 tokens: {rep['tokens']['input']}   总输出 tokens: {rep['tokens']['output']}")
    add(f" 回放墙钟: {rep['wall_s']:.1f} s   聚合输出: {rep['agg_output_tps']:.2f} tok/s   聚合输入: {rep['agg_input_tps']:.0f} tok/s")
    add(f" 单请求 E2E: mean {rq['e2e_ms']['mean']:.0f} ms | median {rq['e2e_ms']['median']:.0f} ms | p90 {rq['e2e_ms']['p90']:.0f} ms")
    add(f" TTFT: mean {rq['ttft_ms']['mean']:.1f} ms | median {rq['ttft_ms']['median']:.1f} ms | p90 {rq['ttft_ms']['p90']:.1f} ms | max {rq['ttft_ms']['max']:.1f} ms")
    add(f" TPOT: mean {rq['tpot_ms']['mean']:.1f} ms | median {rq['tpot_ms']['median']:.1f} ms | 单请求 TPS mean {rq['tps']['mean']:.2f}")
    if rq["e"]["mean"] is not None:
        add(f" 投机接受长度 E: mean {rq['e']['mean']:.2f} | median {rq['e']['median']:.2f}")
    pc = rep["prefix_cache"]
    add(f" Prefix 命中块: {pc['hit_blocks_sum']}（{pc['requests_with_hit']}/{rep['requests']} 条请求有命中）")
    add("-" * 72)
    tk = rep["task"]
    add(f" [任务级] {tk['count']} 个完整任务（plan→param→final，形态 {tk['patterns']}）")
    w = tk["wall_s"]
    add(f" 任务完成时间: mean {w['mean']:.2f} s | median {w['median']:.2f} s | p90 {w['p90']:.2f} s | min {w['min']:.2f} s | max {w['max']:.2f} s")
    add(f" {tk['count']} 任务合计: {w['sum']:.1f} s | 冷启动首任务: {tk['cold_first_task_s']:.2f} s")
    sg = tk["stages"]
    add(" 阶段均值: " + " | ".join(
        f"{k} {sg[k]['mean_s']:.2f} s ({sg[k]['share_pct']:.1f}%)" for k in ("plan", "param", "final")))
    add("=" * 72)
    return "\n".join(lines)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw")
    ap.add_argument("--json", dest="json_out", default=None)
    ap.add_argument("--title", default="")
    args = ap.parse_args()
    rows, n_in, n_out = load_raw(args.raw)
    rep = summarize(rows)
    rep["inputs"] = n_in
    rep["outputs"] = n_out
    print(render(rep, args.title, args.raw))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
