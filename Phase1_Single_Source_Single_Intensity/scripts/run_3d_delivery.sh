#!/usr/bin/env bash
set -euo pipefail
server=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
work=${R3D_WORK_ROOT:-$(dirname "$server")}
runs="$server/delivery_runs"
session=rind3d_all_sources
action=${1:-help}
if [[ $# -gt 0 ]]; then shift; fi
case "$action" in
  archive-2d)
    exec python3 "$server/rind_storage_handoff.py" "$work" --archive-2d "$@" ;;
  status|logs)
    if tmux has-session -t "=$session" 2>/dev/null; then echo "RUNNING | $session"; else echo "NOT RUNNING | $session"; fi
    if [[ ! -f "$runs/latest" ]]; then echo "No background delivery run recorded."; exit 0; fi
    run=$(cat "$runs/latest"); echo "$run"
    if [[ -f "$run/exit_code" ]]; then echo "exit_code=$(cat "$run/exit_code")"; fi
    if [[ $action == logs ]]; then exec tail -n 30 -f "$run/run.log"; fi
    tail -n 20 "$run/run.log"; exit 0 ;;
  attach) exec tmux attach -t "=$session" ;;
  full)
    mkdir -p "$runs"
    if tmux has-session -t "=$session" 2>/dev/null; then echo "Session already active: $session"; exit 1; fi
    run=$(mktemp -d "$runs/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
    touch "$run/run.log"
    printf -v command '%q ' bash "$server/run_3d_delivery.sh" _background "$run" "$@"
    tmux new-session -d -s "$session" "$command"
    printf '%s\n' "$run" > "$run/latest"
    mv "$run/latest" "$runs/latest"
    echo "Started $session | $run/run.log"; exit 0 ;;
  _background)
    run=$1; shift
    rc=0
    bash "$server/run_3d_delivery.sh" _full "$@" > "$run/run.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$run/exit_code"
    exit "$rc" ;;
  probe|pilot) root="$work/rind3d_v3_benchmark_256"; mode=$action ;;
  _full) root="$work/rind3d_100k_v3"; mode=full ;;
  *) echo "Usage: bash run_3d_delivery.sh {probe|pilot|full|status|logs|attach|archive-2d} [options]"; exit 2 ;;
esac
cd "$server"
source "$server/r3d_env.sh"
export NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL,AVX512_SPR
export OPENBLAS_CORETYPE=Haswell
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
if [[ $mode == probe ]]; then
  exec python -u "$server/all_sources/extreme_probe.py" --server "$server" --root "$root" \
    --output "$work/rind3d_extreme_probe" "$@"
fi
exec python -u "$server/all_sources/generate.py" "$mode" --server "$server" --root "$root" \
  "$@"
