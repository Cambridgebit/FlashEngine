#!/usr/bin/env python3
"""把 raw-io 输入记录（{"request_id","input_raw"}）流式回放到 OpenAI 兼容服务。

用法: python3 scripts/replay_rawio.py INPUT.jsonl OUTPUT.jsonl [--host 127.0.0.1] [--port 8000]
输出 OUTPUT.jsonl 每条记录包含 status / ttft_ms / e2e_ms / chunks / chars / text。
"""
import argparse
import http.client
import json
import sys
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--progress-every", type=int, default=10)
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.input, encoding="utf-8") if line.strip()]
    t_start = time.perf_counter()
    n_ok = n_err = 0
    out_f = open(args.output, "w", encoding="utf-8")
    print(f"requests={len(rows)}", flush=True)
    for idx, r in enumerate(rows, 1):
        body = r["input_raw"].encode("utf-8")
        t0 = time.perf_counter()
        rec = {"idx": idx, "request_id": r["request_id"]}
        try:
            conn = http.client.HTTPConnection(args.host, args.port, timeout=args.timeout)
            conn.request("POST", "/v1/chat/completions", body=body,
                         headers={"Content-Type": "application/json", "Content-Length": str(len(body))})
            resp = conn.getresponse()
            rec["status"] = resp.status
            if resp.status == 200:
                content = []
                first_t = first_content_t = None
                chunks = 0
                usage = None
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    s = line.decode("utf-8", "replace").strip()
                    if not s.startswith("data:"):
                        continue
                    payload = s[5:].strip()
                    if payload == "[DONE]":
                        break
                    if not payload:
                        continue
                    try:
                        obj = json.loads(payload)
                    except Exception:
                        continue
                    if first_t is None:
                        first_t = time.perf_counter()
                    chunks += 1
                    if obj.get("usage"):
                        usage = obj["usage"]
                    for ch in obj.get("choices") or []:
                        delta = ch.get("delta") or {}
                        c = delta.get("content")
                        if c:
                            if first_content_t is None:
                                first_content_t = time.perf_counter()
                            content.append(c)
                        if ch.get("finish_reason") and obj.get("usage"):
                            usage = obj.get("usage")
                t1 = time.perf_counter()
                text = "".join(content)
                rec.update(
                    e2e_ms=round((t1 - t0) * 1000, 1),
                    ttft_ms=round(((first_content_t or first_t or t1) - t0) * 1000, 1),
                    chunks=chunks, chars=len(text), usage=usage, text=text,
                )
                n_ok += 1
            else:
                rec.update(error=resp.read()[:500].decode("utf-8", "replace"),
                           e2e_ms=round((time.perf_counter() - t0) * 1000, 1))
                n_err += 1
            conn.close()
        except Exception as exc:  # noqa: BLE001
            rec.update(error=f"{type(exc).__name__}: {exc}",
                       e2e_ms=round((time.perf_counter() - t0) * 1000, 1))
            n_err += 1
        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out_f.flush()
        if idx % args.progress_every == 0 or idx == len(rows):
            print(f"progress {idx}/{len(rows)} ok={n_ok} err={n_err} "
                  f"elapsed={time.perf_counter() - t_start:.1f}s "
                  f"last_e2e={rec.get('e2e_ms')} last_ttft={rec.get('ttft_ms')}", flush=True)
    out_f.close()
    wall = time.perf_counter() - t_start
    print(f"REPLAY_DONE ok={n_ok} err={n_err} wall={wall:.1f}s", flush=True)
    return 0 if n_err == 0 and n_ok == len(rows) and rows else 1


if __name__ == "__main__":
    sys.exit(main())
