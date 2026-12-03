#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
action="${1:-status}";shift || true
case "$action" in start|status|logs|attach|stop) ;; *) echo 'Usage: ./run_r4_masks_tmux.sh {start [all|prepare|train|evaluate]|status|logs|attach|stop}' >&2;exit 2;; esac
task=all
if [[ "$action" == start && $# -gt 0 ]];then
  case "$1" in all|prepare|index|train|evaluate) task="$1";shift;; esac
fi
python_bin="${RIND_PYTHON:-}"
if [[ -z "$python_bin" ]];then
  for candidate in "$ROOT/Phase1_Single_Source_Single_Intensity/.venv/bin/python" "$ROOT/.venv/bin/python";do
    if [[ -x "$candidate" ]];then python_bin="$candidate";break;fi
  done
fi
[[ -n "$python_bin" ]] || { echo 'Python environment missing; set RIND_PYTHON' >&2;exit 1; }
run_name=masks_implicit_v6_r4_incremental
source_root=outputs/masks_implicit_v6_best16
additional=all;workers=16;protocol_root=outputs/masks_only_100k;source_set=0
training_data=new-only;prepared_root=""
arguments=()
while [[ $# -gt 0 ]];do
  case "$1" in
    --run-name|--source-root|--additional-r4|--workers|--label-protocol-root|--training-data|--prepared-root)
      [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2;exit 2; }
      case "$1" in
        --run-name) run_name="$2";;
        --source-root) source_root="$2";;
        --additional-r4) additional="$2";;
        --workers) workers="$2";;
        --label-protocol-root) protocol_root="$2";;
        --training-data) training_data="$2";;
        --prepared-root) prepared_root="$2";;
      esac
      if [[ "$1" != --run-name ]];then source_set=1;fi
      shift 2;;
    *) arguments+=("$1");shift;;
  esac
done
[[ "$run_name" != . && "$run_name" != .. && "$run_name" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo 'Invalid run name' >&2;exit 2; }
export RIND_PYTHON="$python_bin"
export RIND_MASKS_CONFIG="$ROOT/Phase2_Multi_Source/outputs/launch_configs/$run_name.json"
if [[ -f "$RIND_MASKS_CONFIG" ]];then
  "$python_bin" -c 'import json,sys; c=json.load(open(sys.argv[1]));
if c.get("name")!=sys.argv[2] or not c.get("r4_focus"):
    raise SystemExit("Existing run name belongs to another experiment; choose a new --run-name")
if sys.argv[3]=="start" and c["r4_focus"].get("training_data","full-replay")!=sys.argv[4]:
    raise SystemExit("Existing training-data mode differs; choose a new --run-name")' "$RIND_MASKS_CONFIG" "$run_name" "$action" "$training_data"
fi
if [[ "$action" == start && ( ! -f "$RIND_MASKS_CONFIG" || "$source_set" == 1 ) ]];then
  options=(--source-root "$source_root" --run-name "$run_name" --additional-r4 "$additional"
           --workers "$workers" --label-protocol-root "$protocol_root" --training-data "$training_data")
  if [[ -n "$prepared_root" ]];then options+=(--prepared-root "$prepared_root");fi
  generated="$("$python_bin" "$ROOT/Phase2_Multi_Source/research/implicit_slots/r4_focus.py" \
    "${options[@]}")"
  export RIND_MASKS_CONFIG="$generated"
fi
[[ -f "$RIND_MASKS_CONFIG" ]] || { echo "R4 config missing: $RIND_MASKS_CONFIG; first use start all" >&2;exit 2; }
export RIND_TMUX_SESSION="${RIND_R4_SESSION:-rind_$run_name}"
export RIND_TMUX_FRONTEND=./run_r4_masks_tmux.sh
if [[ "$action" == start ]];then
  exec "$ROOT/run_masks_tmux.sh" "$action" "$task" "${arguments[@]}"
fi
exec "$ROOT/run_masks_tmux.sh" "$action" "${arguments[@]}"
