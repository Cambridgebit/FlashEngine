#!/usr/bin/env bash
# ============================================================================
# FlashEngine 板端一键评测脚本（参考 start_service.sh 风格）
#
# 流程：在容器内启动 FlashEngine 服务 -> 回放测试数据(默认 17 个 agent 任务 /
#       51 条请求) -> 输出请求级性能 + 任务级(plan/param/final)完成时间 ->
#       默认停止服务（--keep 可保留服务运行）。
#
# 用法：
#   ./test_board.sh                 # 一键评测（结束后停止服务）
#   ./test_board.sh --keep          # 评测结束保留服务运行
#   ./test_board.sh --dry-run       # 只打印解析后的配置和命令，不启动
#   ./test_board.sh status          # 查看引擎/健康状态
#   ./test_board.sh stop            # 停止引擎进程
#
# 常用环境变量（均可用前缀覆盖）：
#   TP=2                        # 1 或 2（默认 2）
#   SPEC_ON=1                   # 1=DFlash 投机，0=无投机
#   VERIFY_ATTENTION=auto       # auto|splitfuse|pa|splitkv|legacy_grouped
#   PREFIX_CACHE=1              # 0/1
#   SPEC_TOKENS=15
#   CTX_LADDER=                 # 例 "4096,8192" -> FLASHENGINE_DFLASH_CTX_LADDER
#   SPEC_GRAPH_MAX_CONTEXT=     # 例 8192 -> FLASHENGINE_310P_SPEC_GRAPH_MAX_CONTEXT
#   BLOCK_SIZE=                 # 可选 --block-size（Qwen3.5 常用 16）
#   RECURRENT_CACHE_MB=         # 可选 --recurrent-prefix-cache-mb（Qwen3.5 常用 1024）
#   RECURRENT_STRIDE=           # 可选 --recurrent-snapshot-stride（Qwen3.5 常用 8）
#   GDN_MM=                     # 可选 fp16（Qwen3.5 设 FLASHENGINE_GDN_MM=fp16；默认 fp32）
#   GDN_SOLVE_BLOCK=            # 可选 GDN 三角求解分块（默认 16；0 回退逐行）
#   MAX_MODEL_LEN=40960 MAX_NUM_SEQS=1 GPU_MEM_UTIL=0.70
#   PORT=8000 CONTAINER=vllm018
#   INPUT=<jsonl 路径>          # 默认 $APPDIR/bench_data/rawio_20261217_17tasks.inputs.jsonl
#   KEEP=1                      # 等价 --keep
#   RUNDIR=<目录>               # 默认 /data/lora/board_eval/<时间戳>
#
# 示例：
#   ./test_board.sh                         # TP=2 + DFlash（auto -> 多 query SplitFuse）
#   TP=1 SPEC_ON=0 ./test_board.sh          # TP=1 无投机对照
#   ./test_board.sh status && ./test_board.sh stop
# ============================================================================
set -uo pipefail

APPDIR="${APPDIR:-/data2/flashengine_proj/FlashEngine}"
CONTAINER="${CONTAINER:-vllm018}"
PY="${PY:-/data2/fe-t5-venv/bin/python3}"
MODEL="${MODEL:-/data/Qwen3-8B}"
SPEC="${SPEC:-/data/Qwen3-8B-Dflash}"
SPEC_ON="${SPEC_ON:-1}"
SPEC_TOKENS="${SPEC_TOKENS:-15}"
DFLASH_MAX_CTX="${DFLASH_MAX_CTX:-40960}"
CTX_LADDER="${CTX_LADDER:-}"
SPEC_GRAPH_MAX_CONTEXT="${SPEC_GRAPH_MAX_CONTEXT:-}"
BLOCK_SIZE="${BLOCK_SIZE:-}"
RECURRENT_CACHE_MB="${RECURRENT_CACHE_MB:-}"
RECURRENT_STRIDE="${RECURRENT_STRIDE:-}"
GDN_MM="${GDN_MM:-}"
GDN_SOLVE_BLOCK="${GDN_SOLVE_BLOCK:-}"
GDN_SOLVE_MODE="${GDN_SOLVE_MODE:-}"
STARTUP_PROFILE="${STARTUP_PROFILE:-}"
SPEC_PROFILE="${SPEC_PROFILE:-}"
WARMUP_TOKENS="${WARMUP_TOKENS:-}"
GDN_PROFILE="${GDN_PROFILE:-}"
TP="${TP:-2}"
DEVICE_IDS="${DEVICE_IDS:-}"
VERIFY_ATTENTION="${VERIFY_ATTENTION:-auto}"
PREFIX_CACHE="${PREFIX_CACHE:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-40960}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.70}"
PORT="${PORT:-8000}"
GEMM="${GEMM:-1}"
OMP_THREADS="${OMP_THREADS:-6}"
STATS_INTERVAL="${STATS_INTERVAL:-0}"
INPUT="${INPUT:-$APPDIR/bench_data/rawio_20261217_17tasks.inputs.jsonl}"
CLIENT="${CLIENT:-$APPDIR/scripts/replay_rawio.py}"
REPORT="${REPORT:-$APPDIR/scripts/report_rawio_tasks.py}"
READY_TIMEOUT="${READY_TIMEOUT:-360}"
REPLAY_TIMEOUT="${REPLAY_TIMEOUT:-600}"
KEEP="${KEEP:-0}"
DRY_RUN=0
ACTION="run"

usage() { sed -n '2,39p' "$0" | sed 's/^# \{0,1\}//'; }

for arg in "$@"; do
  case "$arg" in
    --keep) KEEP=1 ;;
    --dry-run) DRY_RUN=1 ;;
    stop|status|run) ACTION="$arg" ;;
    -h|--help) usage; exit 0 ;;
    *) echo "未知参数: $arg（见 --help）" >&2; exit 2 ;;
  esac
done

if [ "$SPEC_ON" = "1" ]; then
  [ -f "$SPEC/config.json" ] || { echo "草稿模型不存在: $SPEC/config.json" >&2; exit 2; }
fi

engine_pids() { pgrep -f "scripts[.]openai_server|flashengine[.]engine[.]tp_worker" 2>/dev/null | tr '\n' ' '; }
stop_engine() {
  pkill -TERM -f "scripts[.]openai_server" 2>/dev/null || true
  for _ in $(seq 1 30); do
    [ -z "$(engine_pids)" ] && break
    sleep 0.5
  done
  pkill -9 -f "scripts[.]openai_server" 2>/dev/null || true
  pkill -9 -f "flashengine[.]engine[.]tp_worker" 2>/dev/null || true
  sleep 2
}
do_stop() {
  local n_before; n_before=$(engine_pids)
  if [ -z "$n_before" ]; then echo "[eval] 当前没有引擎在运行"; return 0; fi
  stop_engine
  echo "[eval] 引擎已停止（procs=$(engine_pids) health=$(curl -s -m 3 "http://127.0.0.1:${PORT}/health" || echo 无响应)）"
}
do_status() {
  echo "[eval] 引擎进程: $(engine_pids)"
  echo "[eval] /health: $(curl -s -m 5 "http://127.0.0.1:${PORT}/health" || echo 无响应)"
  docker ps --filter "name=^/${CONTAINER}$" --format 'container: {{.Names}} | {{.Status}} | {{.Image}}' 2>/dev/null || true
  if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info 2>/dev/null | grep -E "310P3|No running|python" | head -6 || true
  fi
}

[ "$ACTION" = "stop" ] && { do_stop; exit 0; }
[ "$ACTION" = "status" ] && { do_status; exit 0; }

# ---- 配置解析 ----
if [ -z "$DEVICE_IDS" ]; then
  if [ "$TP" = "1" ]; then DEVICE_IDS="0"; else DEVICE_IDS="0,1"; fi
fi
ENVX="HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FLASHENGINE_VLLM_GEMM=$GEMM FLASHENGINE_PIN_MEMORY=0 OMP_NUM_THREADS=$OMP_THREADS FLASHENGINE_310P_VERIFY_ATTENTION=$VERIFY_ATTENTION"
if [ -n "$CTX_LADDER" ]; then ENVX="$ENVX FLASHENGINE_DFLASH_CTX_LADDER=$CTX_LADDER"; fi
if [ -n "$SPEC_GRAPH_MAX_CONTEXT" ]; then ENVX="$ENVX FLASHENGINE_310P_SPEC_GRAPH_MAX_CONTEXT=$SPEC_GRAPH_MAX_CONTEXT"; fi
if [ -n "$GDN_MM" ]; then ENVX="$ENVX FLASHENGINE_GDN_MM=$GDN_MM"; fi
if [ -n "$GDN_SOLVE_BLOCK" ]; then ENVX="$ENVX FLASHENGINE_GDN_SOLVE_BLOCK=$GDN_SOLVE_BLOCK"; fi
if [ -n "$GDN_SOLVE_MODE" ]; then ENVX="$ENVX FLASHENGINE_GDN_SOLVE_MODE=$GDN_SOLVE_MODE"; fi
if [ "$STARTUP_PROFILE" = "1" ]; then ENVX="$ENVX FLASHENGINE_STARTUP_PROFILE=1"; fi
if [ "$SPEC_PROFILE" = "1" ]; then ENVX="$ENVX FLASHENGINE_SPEC_PROFILE=1"; fi
if [ -n "$WARMUP_TOKENS" ]; then ENVX="$ENVX FLASHENGINE_WARMUP_TOKENS=$WARMUP_TOKENS"; fi
if [ "$GDN_PROFILE" = "1" ]; then ENVX="$ENVX FLASHENGINE_GDN_PROFILE=1"; fi
PREFIX_ARG=""
if [ "$PREFIX_CACHE" = "1" ]; then
  ENVX="$ENVX FE_DIAG_REQUIRE_PREFIX_CACHE=1"
else
  PREFIX_ARG="--no-prefix-cache"
fi
EXTRA_ARGS=""
if [ -n "$BLOCK_SIZE" ]; then EXTRA_ARGS="$EXTRA_ARGS --block-size $BLOCK_SIZE"; fi
if [ -n "$RECURRENT_CACHE_MB" ]; then EXTRA_ARGS="$EXTRA_ARGS --recurrent-prefix-cache-mb $RECURRENT_CACHE_MB"; fi
if [ -n "$RECURRENT_STRIDE" ]; then EXTRA_ARGS="$EXTRA_ARGS --recurrent-snapshot-stride $RECURRENT_STRIDE"; fi
if [ "$TP" != "1" ]; then
  if [ "$SPEC_ON" = "1" ]; then ENVX="$ENVX FLASHENGINE_EXPERIMENTAL_TP_SPEC=1"; fi
  if [ "$SPEC_ON" = "1" ] && [ "$PREFIX_CACHE" = "1" ]; then ENVX="$ENVX FLASHENGINE_EXPERIMENTAL_TP_PREFIX=1"; fi
fi
SPEC_ARGS=""
if [ "$SPEC_ON" = "1" ]; then
  SPEC_ARGS="--spec-model $SPEC --spec-num-tokens $SPEC_TOKENS --dflash-max-spec-context $DFLASH_MAX_CTX"
fi
STAMP="$(date +%Y%m%d_%H%M%S)"
RUNDIR="${RUNDIR:-/data/lora/board_eval/${STAMP}}"
SERVER_LOG="$RUNDIR/server.log"
RAW_LOG="$RUNDIR/raw.jsonl"
CLIENT_LOG="$RUNDIR/client.log"
CLIENT_RESULT="$RUNDIR/client_result.jsonl"
RUNTIME_BEFORE="$RUNDIR/runtime_before.json"
RUNTIME_AFTER="$RUNDIR/runtime_after.json"
SUMMARY_JSON="$RUNDIR/summary.json"
REPORT_TXT="$RUNDIR/report.txt"
TITLE="TP=$TP SPEC=$SPEC_ON verify=$VERIFY_ATTENTION prefix=$PREFIX_CACHE"
if [ -n "$CTX_LADDER" ] || [ -n "$SPEC_GRAPH_MAX_CONTEXT" ]; then
  TITLE="$TITLE ctx_ladder=${CTX_LADDER:-default} graph_max_ctx=${SPEC_GRAPH_MAX_CONTEXT:-default}"
fi
if [ -n "$BLOCK_SIZE" ] || [ -n "$RECURRENT_CACHE_MB" ] || [ -n "$RECURRENT_STRIDE" ]; then
  TITLE="$TITLE block=${BLOCK_SIZE:-default} rec_mb=${RECURRENT_CACHE_MB:-default} rec_stride=${RECURRENT_STRIDE:-default}"
fi
if [ -n "$GDN_MM" ]; then TITLE="$TITLE gdn_mm=$GDN_MM"; fi
if [ -n "$GDN_SOLVE_BLOCK" ]; then TITLE="$TITLE gdn_solve_block=$GDN_SOLVE_BLOCK"; fi
if [ -n "$GDN_SOLVE_MODE" ]; then TITLE="$TITLE gdn_solve_mode=$GDN_SOLVE_MODE"; fi
if [ "$STARTUP_PROFILE" = "1" ]; then TITLE="$TITLE startup_profile=1"; fi
if [ "$SPEC_PROFILE" = "1" ]; then TITLE="$TITLE spec_profile=1"; fi
if [ -n "$WARMUP_TOKENS" ]; then TITLE="$TITLE warmup_tokens=$WARMUP_TOKENS"; fi
if [ "$GDN_PROFILE" = "1" ]; then TITLE="$TITLE gdn_profile=1"; fi
LAUNCH="cd $APPDIR && umask 077 && { source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1 || :; unset FLASHENGINE_REQUIRE_DECODE_GRAPH; nohup env $ENVX $PY -Bu -m scripts.openai_server $MODEL $SPEC_ARGS --backend ascend310p --dtype float16 --tp $TP --device-ids $DEVICE_IDS --host 0.0.0.0 --port $PORT --max-model-len $MAX_MODEL_LEN --max-num-seqs $MAX_NUM_SEQS --gpu-mem-util $GPU_MEM_UTIL --no-think --stats-interval $STATS_INTERVAL --no-path-constraints --no-enable-constraints $EXTRA_ARGS $PREFIX_ARG --raw-log $RAW_LOG > $SERVER_LOG 2>&1 & }"
REPLAY="cd $APPDIR && $PY $CLIENT $INPUT $CLIENT_RESULT > $CLIENT_LOG 2>&1"

echo "[eval] 配置: $TITLE | model=$MODEL spec=$([ "$SPEC_ON" = 1 ] && echo "$SPEC (k=$SPEC_TOKENS)" || echo off) | len=$MAX_MODEL_LEN seqs=$MAX_NUM_SEQS util=$GPU_MEM_UTIL | devices=$DEVICE_IDS | port=$PORT"
echo "[eval] 输入数据: $INPUT  ($(wc -l < "$INPUT" 2>/dev/null || echo 0) 条请求)"
echo "[eval] 结果目录: $RUNDIR"

if [ "$DRY_RUN" = "1" ]; then
  echo "[eval] dry-run，服务启动命令:"
  echo "docker exec -d $CONTAINER bash -c \"$LAUNCH\""
  echo "[eval] dry-run，回放命令:"
  echo "docker exec -d $CONTAINER bash -c \"$REPLAY\""
  exit 0
fi

for f in "$INPUT" "$CLIENT" "$REPORT"; do
  [ -f "$f" ] || { echo "[eval] 缺少文件: $f" >&2; exit 2; }
done
[ -f "$MODEL/config.json" ] || { echo "[eval] 模型不存在: $MODEL/config.json" >&2; exit 2; }
docker ps --format '{{.Names}}' | grep -qx "$CONTAINER" || { echo "[eval] 容器 $CONTAINER 未运行（docker start $CONTAINER）" >&2; exit 1; }
command -v docker >/dev/null 2>&1 || { echo "[eval] 找不到 docker" >&2; exit 1; }

mkdir -p "$RUNDIR"
ln -sfn "$RUNDIR" "$(dirname "$RUNDIR")/latest" 2>/dev/null || true

ENGINE_STARTED=0
cleanup() {
  if [ "${ENGINE_STARTED:-0}" = "1" ] && [ "$KEEP" != "1" ]; then
    stop_engine >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

show_server_error() {
  echo "[eval] 服务启动失败，日志尾部（$SERVER_LOG）：" >&2
  grep -v "scipy\|import scipy.sparse" "$SERVER_LOG" 2>/dev/null | tail -15 | cut -c1-220 >&2
}

echo "[eval] 清理旧引擎进程..."
stop_engine
rm -f "$SERVER_LOG" "$RAW_LOG" "$CLIENT_LOG" "$CLIENT_RESULT" "$RUNTIME_BEFORE" "$RUNTIME_AFTER" "$SUMMARY_JSON" "$REPORT_TXT"

echo "[eval] 启动服务（$TITLE）..."
docker exec -d "$CONTAINER" bash -c "$LAUNCH"
ENGINE_STARTED=1
ready=0
for _ in $(seq 1 $((READY_TIMEOUT / 2))); do
  if grep -q "Engine ready" "$SERVER_LOG" 2>/dev/null; then ready=1; break; fi
  if grep -q "Traceback (most recent call last)\|UNKNOWN applicaiton exception" "$SERVER_LOG" 2>/dev/null; then break; fi
  sleep 2
done
if [ "$ready" != "1" ]; then
  show_server_error
  exit 1
fi
READY_LINE="$(grep -o 'Engine ready in [0-9.]* s' "$SERVER_LOG" | tail -1)"
echo "[eval] 服务就绪: $READY_LINE"
grep -E "Limits:|KV cache:|Prefix cache:|Speculative:|Graph:|Block-draft|Model loading:|Model warmup:|Graph capture:" "$SERVER_LOG" 2>/dev/null | grep -v "scipy" | sed 's/^/[eval]   /' | cut -c1-180
health_ok=0
for _ in $(seq 1 15); do
  if curl -s -m 5 "http://127.0.0.1:${PORT}/health" 2>/dev/null | grep -q OK; then health_ok=1; break; fi
  if grep -q "Traceback (most recent call last)\|UNKNOWN applicaiton exception" "$SERVER_LOG" 2>/dev/null; then break; fi
  sleep 1
done
if [ "$health_ok" != "1" ]; then
  echo "[eval] /health 检查失败" >&2; exit 1
fi
curl -s -m 5 "http://127.0.0.1:${PORT}/v1/runtime" > "$RUNTIME_BEFORE" 2>/dev/null || true
docker exec "$CONTAINER" "$PY" -c "
import json
d=json.load(open('$RUNTIME_BEFORE'))
s=d.get('spec',{}); e=d.get('engine',{})
print('[eval] runtime: graph_mode=%s tp=%s | spec enabled=%s method=%s k=%s verify_kernel=%s multiquery=%s' % (
    e.get('graph_mode'), d.get('tensor_parallel_size', e.get('tensor_parallel_size', '?')), s.get('enabled'), s.get('method'),
    s.get('num_tokens'), s.get('target_verify_kernel'), s.get('target_verify_multiquery')))
" 2>/dev/null || true

echo "[eval] 开始回放（$INPUT -> $PORT）..."
docker exec -d "$CONTAINER" bash -c "$REPLAY"
ok=0
for _ in $(seq 1 $((REPLAY_TIMEOUT / 2))); do
  if grep -q "REPLAY_DONE" "$CLIENT_LOG" 2>/dev/null; then ok=1; break; fi
  if grep -q "Traceback" "$CLIENT_LOG" 2>/dev/null; then break; fi
  sleep 2
done
LAST="$(tail -1 "$CLIENT_LOG" 2>/dev/null || true)"
if [ "$ok" != "1" ]; then
  echo "[eval] 回放失败，日志尾部：" >&2
  tail -15 "$CLIENT_LOG" 2>/dev/null | cut -c1-220 >&2
fi
echo "[eval] 回放完成: ${LAST:-无输出}"

curl -s -m 5 "http://127.0.0.1:${PORT}/v1/runtime" > "$RUNTIME_AFTER" 2>/dev/null || true
if [ "$KEEP" = "1" ]; then
  echo "[eval] 保留服务运行（--keep）：http://0.0.0.0:${PORT}  （停止：$0 stop）"
  ENGINE_STARTED=0
else
  echo "[eval] 停止引擎..."
  stop_engine
  ENGINE_STARTED=0
fi

echo "[eval] 生成报告..."
docker exec -e PYTHONUTF8=1 -e PYTHONIOENCODING=utf-8 "$CONTAINER" "$PY" "$REPORT" "$RAW_LOG" --json "$SUMMARY_JSON" --title "$TITLE" | tee "$REPORT_TXT"
echo "[eval] 结果文件: $RUNDIR/ (report.txt, summary.json, server.log, raw.jsonl, client.log, client_result.jsonl)"
echo "$RUNDIR" > /data/lora/board_eval/latest_path 2>/dev/null || true

if [ "$ok" != "1" ] || ! grep -q "REPLAY_DONE ok=[0-9]* err=0" "$CLIENT_LOG" 2>/dev/null; then
  echo "[eval] 警告：回放未全部成功，详见 $CLIENT_LOG" >&2
  exit 1
fi
exit 0
