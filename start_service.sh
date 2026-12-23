#!/bin/bash
# 一键启动 / 停止 FlashEngine 生产服务（310P · Qwen3-8B + DFlash k15）
#
#   ./start_service.sh                 启动（标准档：40,960 窗口 / 1 并发）
#   ./start_service.sh long            启动长窗口档（102,400 窗口 / 1 并发）
#   ./start_service.sh stop            停止
#   ./start_service.sh status          看状态
#   ./start_service.sh --dry-run       只打印将要执行的命令
#
# 与「长上下文表现最好」相关的默认值（2026-11 实测）：
#   * 页大小不写死：交给引擎按 head_dim 推导（8B head_dim=128 → 128 页，9B → 64 页）。
#     实测 8B 32K 解码：16 页 3.85 tok/s → 128 页 7.08 tok/s；TPOT 260 → 141 ms。
#   * 块草稿上下文阈值：8B(k15) 交叉点约 10–12K，超了草稿反而更慢，此前默认 12288，
#     超过后只跑主模型单 token 解码（32K：2.67 → 6.67 tok/s）。
#   * GDN 快照 stride=8 + 1GiB 预算，长前缀热请求可复用（Qwen3.5 系才用得上）。
#   * util 0.70（长窗口档 0.90）——共享宿主机还跑着 RAGFlow，贴地会 OOM。
#
# 可用环境变量覆盖：PORT MML MS UTIL GEMM LOG RAW CONTAINER MODEL SPEC SPEC_TOKENS
#                   SPEC_CTX GDN_MM
#
# ============================================================================
# 迁移到其他开发板的说明（本项目文件夹不包含容器、虚拟环境、CANN、模型等依赖）
# ----------------------------------------------------------------------------
# 前提：目标板已有可用的 Docker 容器（含 Ascend 310P 运行时/CANN 与 Python 环境），
# 且容器已挂载项目目录、模型目录并可使用 NPU。本脚本只负责 docker exec 启动服务，
# 不会创建容器、安装依赖或下载模型。
#
# 若目标板的容器名/挂载路径/虚拟环境/模型路径与本板完全一致，直接迁移整个
# /data2/FlashEngine（含 scripts/、flashengine/ 等）并运行本脚本即可。
# 若任一路径不同，只迁移项目文件夹不够，需要按下面覆盖参数（环境变量或改对应默认值）。
#
# 必须确认/可能需要修改的参数（均在脚本前部赋值）：
#   CONTAINER  容器名，默认 vllm018；目标容器名不同则改（环境变量 CONTAINER=...）。
#   APPDIR     项目目录在“容器内”的路径，默认 /data2/FlashEngine；项目移动位置或
#              容器挂载路径不同必须改（脚本不是按自身所在目录推导 APPDIR）。
#   PY         容器内 Python 解释器，默认 /data2/fe-t5-venv/bin/python3；虚拟环境
#              路径不同必须改（须在容器内可执行；脚本也会在宿主机检查该路径）。
#   MODEL      基座模型目录，默认 /data/Qwen3-8B；路径不同改 MODEL（需含 config.json）。
#   SPEC       草稿模型目录，默认 /data/Qwen3-8B-Dflash；路径不同改 SPEC（需含 config.json）。
#   LOG / RAW  日志/原始输出路径，默认 /data/lora/fe_service_*.log 与
#              /data/lora/flashengine_raw_io_*.jsonl；必须确保容器内可写
#              （脚本在宿主机 mkdir -p，但重定向发生在容器内）。
#   PORT       服务端口，默认 8000；端口冲突时改 PORT。
#
# 其他注意事项：
#   * CANN 环境变量脚本路径硬编码为容器内 /usr/local/Ascend/ascend-toolkit/set_env.sh；
#     新容器 CANN 安装位置不同时需修改脚本中的 source 路径（不是环境变量参数）。
#   * 启动参数按 Ascend 310P + Qwen3-8B + DFlash(k15) 配置：--backend ascend310p、
#     --dtype float16、FLASHENGINE_310P_VERIFY_ATTENTION=legacy_grouped、
#     SPEC_TOKENS=15（8B 默认）、SPEC_CTX=40960（8B 默认）等；换硬件或换模型时需调整。
#   * SPEC_TOKENS / SPEC_CTX 的默认值按 MODEL 路径是否包含 "Qwen3-8B" 自动选择
#     （匹配 8B：15/40960；否则退回 7/0）。若目标机模型目录改名不含该子串，必须显式
#     设置 SPEC_TOKENS=15 SPEC_CTX=40960。
#   * 换板子但仍是同一套 310P/模型时通常只需核对路径/容器名；若换成不同硬件架构或
#     不同模型，除硬件/模型路径外，上述 --backend、dtype、k、上下文阈值等也需重调。
#   * 可选 RUNNER：目标容器若使用自定义启动脚本，设 RUNNER=/path/to/runner.sh；
#     默认空，走内置 `python -m scripts.openai_server` 启动。
#   * 目标板需有 docker 命令且容器正在运行；health 检查会优先 docker exec 进容器
#     调用 curl，失败时回退宿主机 curl。
#
# 示例（仅覆盖路径类参数；如目标板完全同构可不传）：
#   CONTAINER=vllm019 APPDIR=/data2/FlashEngine PY=/data2/fe-t5-venv/bin/python3 \
#   MODEL=/data/Qwen3-8B SPEC=/data/Qwen3-8B-Dflash \
#   LOG=/data/lora/fe_service.log RAW=/data/lora/raw_io.jsonl \
#   bash start_service.sh start standard
# ============================================================================
set -uo pipefail

CONTAINER="${CONTAINER:-vllm018}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APPDIR="${APPDIR:-/data2/FlashEngine}"          # 引擎代码目录
RUNNER="${RUNNER:-}"          # 容器内实际执行的启动脚本
PY="${PY:-/data2/fe-t5-venv/bin/python3}"
MODEL="${MODEL:-/data/Qwen3-8B}"
SPEC="${SPEC:-/data/Qwen3-8B-Dflash}"
PORT="${PORT:-8000}"
GEMM="${GEMM:-1}"
GDN_MM="${GDN_MM:-fp16}"

ACTION="${1:-start}"
PROFILE="${2:-standard}"
case "$PROFILE" in
  long)     MML="${MML:-102400}"; MS="${MS:-1}"; UTIL="${UTIL:-0.90}" ;;
  standard|"") MML="${MML:-40960}"; MS="${MS:-1}"; UTIL="${UTIL:-0.70}" ;;
  *) echo "未知档位：$PROFILE（可用 standard / long）" >&2; exit 2 ;;
esac

# 草稿 token 数：8B 的草稿 block_size=16 → k=15；9B 的 → k=7。显式给了就用。
if [ -z "${SPEC_TOKENS:-}" ]; then
  case "$MODEL" in
    *Qwen3-8B*) SPEC_TOKENS=15 ;;
    *)          SPEC_TOKENS=7 ;;
  esac
fi
# 块草稿阈值：8B 交叉点约 10–12K，当前默认 40960；其它模型默认不启用。
if [ -z "${SPEC_CTX:-}" ]; then
  case "$MODEL" in
    *Qwen3-8B*) SPEC_CTX=40960 ;;
    *)          SPEC_CTX=0 ;;
  esac
fi

STAMP="$(date +%Y%m%d_%H%M)"
LOG="${LOG:-/data/lora/fe_service_${STAMP}.log}"
RAW="${RAW:-/data/lora/flashengine_raw_io_${STAMP}.jsonl}"
PATTERN="[s]cripts.openai_server"

say()  { printf '[service] %s\n' "$*"; }
fail() { printf '[service] 错误：%s\n' "$*" >&2; exit 1; }

running_pid() { pgrep -f "$PATTERN" | head -1; }

# 容器内 curl：服务只监听容器网络，宿主机 curl 可能不通
probe() {
  docker exec "$CONTAINER" curl -s -m 5 "http://127.0.0.1:${PORT}/$1" 2>/dev/null \
    || curl -s -m 5 "http://127.0.0.1:${PORT}/$1" 2>/dev/null
}

do_status() {
  local pid; pid="$(running_pid)"
  if [ -z "$pid" ]; then
    say "未运行"
  else
    say "运行中 pid=$pid"
    probe health && echo
  fi
}

do_stop() {
  local pid; pid="$(running_pid)"
  if [ -z "$pid" ]; then say "本来就没在跑"; return 0; fi
  say "停止 pid=$pid"
  pkill -f "$PATTERN"
  for _ in $(seq 1 30); do
    [ -z "$(running_pid)" ] && break
    sleep 1
  done
  if [ -n "$(running_pid)" ]; then
    say "30 秒没退，强制杀"
    pkill -9 -f "$PATTERN"
    sleep 2
  fi
  say "已停止"
}

do_start() {
  # ---- 前置检查 ----
  [ -d "$APPDIR" ]              || fail "引擎目录不存在：$APPDIR"
  [ -z "$RUNNER" ] || [ -f "$RUNNER" ] || fail "缺少启动脚本：$RUNNER"
  [ -x "$PY" ] || docker exec "$CONTAINER" test -x "$PY" \
    || fail "Python 环境不可用（容器内也找不到）：$PY"
  [ -f "$MODEL/config.json" ]    || fail "基座模型不存在：$MODEL"
  [ -f "$SPEC/config.json" ]     || fail "草稿模型不存在：$SPEC"
  command -v docker >/dev/null   || fail "找不到 docker"
  docker ps --format '{{.Names}}' | grep -qx "$CONTAINER" \
    || fail "容器 $CONTAINER 没在运行（docker start $CONTAINER）"
  mkdir -p "$(dirname "$LOG")" "$(dirname "$RAW")"

  # 已有实例先停掉，避免抢端口
  [ -n "$(running_pid)" ] && { say "检测到已在运行，先停"; do_stop; }

  local cmd
  if [ -n "$RUNNER" ]; then
  # 注意：不传 --block-size，交给引擎按 head_dim 选（8B→128，9B→64）
  local extra="--spec-num-tokens ${SPEC_TOKENS} --dflash-max-spec-context ${SPEC_CTX} \
--recurrent-snapshot-stride 8 --recurrent-prefix-cache-mb 1024 --raw-log ${RAW}"

  cmd="cd ${APPDIR} && umask 077 && MODEL='${MODEL}' SPEC='${SPEC}' \
MML='${MML}' MS='${MS}' UTIL='${UTIL}' GEMM='${GEMM}' PORT='${PORT}' \
FLASHENGINE_GDN_MM='${GDN_MM}' FLASHENGINE_GDN_SCAN='1' \
EXTRA=\"${extra}\" \
nohup bash ${RUNNER} > ${LOG} 2>&1 &"

  else
    local app_q log_q args_q
    printf -v app_q '%q' "$APPDIR"
    printf -v log_q '%q' "$LOG"
    printf -v args_q '%q ' \
      FE_DIAG_REQUIRE_PREFIX_CACHE=1 FLASHENGINE_310P_VERIFY_ATTENTION=legacy_grouped \
      HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "FLASHENGINE_VLLM_GEMM=$GEMM" \
      FLASHENGINE_PIN_MEMORY=0 OMP_NUM_THREADS=6 "FLASHENGINE_GDN_MM=$GDN_MM" FLASHENGINE_GDN_SCAN=1 \
      "$PY" -Bu -m scripts.openai_server "$MODEL" --spec-model "$SPEC" \
      --backend ascend310p --dtype float16 --tp 1 --host 0.0.0.0 --port "$PORT" \
      --max-model-len "$MML" --max-num-seqs "$MS" --gpu-mem-util "$UTIL" --no-think --stats-interval 5 \
      --spec-num-tokens "$SPEC_TOKENS" --dflash-max-spec-context "$SPEC_CTX" \
      --no-path-constraints --no-enable-constraints --raw-log "$RAW"
    cmd="cd $app_q && umask 077 && { source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1 || :; unset FLASHENGINE_REQUIRE_DECODE_GRAPH; nohup env $args_q > $log_q 2>&1 & }"
  fi

  say "日志：$LOG"
  say "原始日志：$RAW"
  say "档位：$PROFILE   端口：$PORT   窗口：$MML   并发：$MS   显存：$UTIL   GEMM：$GEMM"
  say "草稿：k=${SPEC_TOKENS}   上下文阈值：${SPEC_CTX}（0 = 一直用草稿）"
  say "页大小：交给引擎按 head_dim 自动选（不传 --block-size）"

  if [ "${DRY_RUN:-0}" = "1" ]; then
    say "dry-run，将执行："
    printf '%s\n' "$cmd"
    return 0
  fi

  docker exec -d "$CONTAINER" bash -c "$cmd" || fail "docker exec 失败"

  say "等待模型加载（通常 60-90 秒，长窗口约 90-200 秒）..."
  local ready=0
  for i in $(seq 1 150); do
    if grep -q "Engine ready" "$LOG" 2>/dev/null; then ready=1; break; fi
    if [ "$i" -ge 15 ] && ! pgrep -f "$PATTERN" >/dev/null; then
      say "进程已退出，日志尾部："
      tail -20 "$LOG" >&2
      exit 1
    fi
    sleep 2
  done
  [ "$ready" = "1" ] || { say "等待超时，日志尾部："; tail -20 "$LOG" >&2; exit 1; }

  grep -E "block size adjusted|KV cache|Speculative|LoRA|Engine ready" "$LOG" \
    | sed 's/^/[service]   /'

  local health=""
  for _ in $(seq 1 30); do
    health="$(probe health || true)"
    [ -n "$health" ] && break
    sleep 1
  done
  [ -n "$health" ] || fail "端口 $PORT 没有响应 /health"
  say "健康检查：$health"
  say "启动完成，日志 tail -f $LOG   （停止：$0 stop）"
}

case "$ACTION" in
  start)     do_start ;;
  stop)      do_stop ;;
  status)    do_status ;;
  --dry-run) DRY_RUN=1; do_start ;;
  *) echo "用法：$0 [start|stop|status|--dry-run] [standard|long]" >&2; exit 2 ;;
esac
