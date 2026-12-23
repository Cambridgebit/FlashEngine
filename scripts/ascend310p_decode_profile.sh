#!/usr/bin/env bash
# Run inside the board container. Print only unless explicitly requested.
set -euo pipefail
[[ ${1:-} == long && $# -le 2 ]] || { echo "Usage: $0 long [--print|--execute]" >&2; exit 2; }
action=${2:---print}
[[ $action == --print || $action == --execute ]] || exit 2
: "${FE_PORT:=18086}" "${FE_PY:=/data2/fe-t5-venv/bin/python3}" "${FE_MODEL:=/data/Qwen3-8B}" "${FE_CODE:=/data2/FlashEngine}"
[[ $FE_PORT =~ ^[0-9]{1,5}$ ]] && (( 10#$FE_PORT > 0 && 10#$FE_PORT <= 65535 && 10#$FE_PORT != 8000 )) || { echo "Use a valid isolated port other than 8000." >&2; exit 2; }
args=("$FE_PY" -B -u -m scripts.openai_server "$FE_MODEL" --backend ascend310p
  --host 127.0.0.1 --port "$FE_PORT" --max-model-len 40960 --max-num-seqs 1
  --tp 1 --dtype float16 --temperature 0 --gpu-mem-util 0.70 --no-think
  --stats-interval 5 --no-path-constraints --no-enable-constraints)
if [[ $action == --print ]]; then
  printf 'cd %q; FLASHENGINE_REQUIRE_DECODE_GRAPH=1 ' "$FE_CODE"
  printf '%q ' "${args[@]}"; printf '\n'; exit 0
fi
[[ ${FE_ACK_BOARD_IDLE:-} == yes ]] || { echo "Verify the board is idle, then set FE_ACK_BOARD_IDLE=yes." >&2; exit 2; }
command -v flock >/dev/null
exec 9>/tmp/flashengine_310p_decode_profiles.lock
flock -n 9 || { echo "Another selector-launched profile is active." >&2; exit 2; }
cd "$FE_CODE"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export FLASHENGINE_REQUIRE_DECODE_GRAPH=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "${args[@]}"
