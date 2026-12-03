#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
if [[ -f "$here/locator/train.py" ]]; then
    trainer="$here/locator/train.py"
    server=$here
else
    trainer="$here/../tools/rind3d_locator/train.py"
    server=$(cd "$here/../../Phase4_Multi_Source_3D" && pwd -P)
fi
experiment=${R3D_LOCATOR_EXPERIMENT:-single}
case "$experiment" in
    budget) trainer="${trainer%/*}/budget/experiment.py"; prefix=rind3d_budget15 ;;
    rl) trainer="${trainer%/*}/budget/experiment.py"; prefix=rind3d_learned_rl_multibudget ;;
    decomposition) trainer="${trainer%/*}/decomposition/train_decomposition.py"; prefix=rind3d_decomposition ;;
    paired) trainer="${trainer%/*}/window_ablation.py"; prefix=rind3d_ablation ;;
    single) prefix=rind3d_locator ;;
    *) echo "Unknown experiment: $experiment"; exit 2 ;;
esac
export R3D_SERVER_DIR="$server"
work=${R3D_WORK_ROOT:-$(dirname "$server")}
action=${1:-help}
shift || true
case "$action" in
    start|status|attach|logs|_worker|audit) mode=${1:-full}; if [[ $# -gt 0 ]]; then shift; fi ;;
    pilot) mode=pilot ;;
    prepare|train|evaluate|all|benchmark) mode=full ;;
    *) echo "Usage: $0 {pilot|prepare|train|evaluate|all|benchmark} [--gpus auto|0-7|1,3|cpu] [trainer options]"
       echo "       $0 {start|status|logs|attach} {pilot|full} [options]"
       if [[ $experiment == budget ]]; then echo "       $0 audit {pilot|full} [--scenes N] [--minimum-strength F]"; fi
       exit 2 ;;
esac
case "$mode" in
    pilot) dataset="$work/rind3d_v3_benchmark_256"; stage=all; defaults=(--epochs 2) ;;
    full) dataset="$work/rind3d_100k_v3"; stage=all; defaults=(--epochs 20) ;;
    *) echo "Expected pilot or full"; exit 2 ;;
esac
if [[ $experiment == rl ]]; then
    defaults=(--phase learned-rl --with-c --locator-run "$work/rind3d_budget15_$mode" --decomposition-run "$work/rind3d_decomposition_$mode")
    if [[ $mode == pilot ]]; then
        defaults+=(--ppo-updates 2 --episodes-per-rank 1 --scene-limit 4 --ppo-val-scenes 2)
    fi
fi
out=${R3D_LOCATOR_OUT:-"$work/${prefix}_$mode"}
session=${R3D_LOCATOR_SESSION:-${prefix}_$mode}
case "$action" in
    status|logs|attach)
        if [[ $action == attach ]]; then exec tmux attach -t "=$session"; fi
        if tmux has-session -t "=$session" 2>/dev/null; then echo "RUNNING | $session"; else echo "NOT RUNNING | $session"; fi
        if [[ -f "$out/tmux/latest" ]]; then
            logdir=$(cat "$out/tmux/latest")
            if [[ -f "$logdir/exit_code" ]]; then echo "exit_code=$(cat "$logdir/exit_code")"; fi
            if [[ $action == logs ]]; then exec tail -n 30 -f "$logdir/run.log"; fi
            tail -n 15 "$logdir/run.log"
        fi
        exit 0 ;;
    start)
        mkdir -p "$out/tmux"
        logdir=$(mktemp -d "$out/tmux/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
        touch "$logdir/run.log"
        printf -v launch '%q ' env "R3D_LOCATOR_EXPERIMENT=$experiment" "R3D_LOCATOR_OUT=$out" "R3D_WORK_ROOT=$work" "R3D_DATA_ROOT=${R3D_DATA_ROOT:-$dataset}" "R3D_LOCATOR_PYTHON=${R3D_LOCATOR_PYTHON:-}" "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-__inherit_all__}" bash "$here/run_3d_locator.sh" _worker "$mode" "$logdir" "$@"
        tmux new-session -d -s "$session" "$launch"
        printf '%s\n' "$logdir" > "$logdir/latest"
        mv "$logdir/latest" "$out/tmux/latest"
        echo "Started $session | $logdir/run.log"; exit 0 ;;
    _worker)
        logdir=$1; shift
        if [[ ${CUDA_VISIBLE_DEVICES-} == __inherit_all__ ]]; then unset CUDA_VISIBLE_DEVICES; fi
        cmd=all; if [[ $mode == pilot ]]; then cmd=pilot; fi
        rc=0
        bash "$here/run_3d_locator.sh" "$cmd" "$@" 2>&1 | tee "$logdir/run.log" || rc=$?
        echo "$rc" > "$logdir/exit_code"; exit "$rc" ;;
    train|prepare|evaluate) stage=$action ;;
    audit)
        if [[ $experiment != budget ]]; then echo "Use run_3d_budget.sh audit {pilot|full}"; exit 2; fi
        trainer="${trainer%/*}/audit_rds.py"
        stage=audit ;;
    benchmark)
        if [[ $experiment != single ]]; then echo "Benchmark measures the independent archive locator"; exit 2; fi
        stage=benchmark ;;
esac

gpu=auto; reserve=20; args=()
while (($#)); do
    case "$1" in
        --gpus) gpu=$2; shift 2 ;;
        --gpu-min-free-gib) reserve=$2; shift 2 ;;
        --output|--root) echo "Use R3D_LOCATOR_OUT or R3D_DATA_ROOT for consistent snapshot and tmux paths"; exit 2 ;;
        *) args+=("$1"); shift ;;
    esac
done
pys=("$work/RIND_Phase2_Training_Minimal/Phase1_Single_Source_Single_Intensity/.venv/bin/python"
     "$work/RIND_Phase2_Training_Minimal/.venv/bin/python" "$server/.runtime_reuse/bin/python" "$(command -v python3)")
if [[ -n ${R3D_LOCATOR_PYTHON:-} ]]; then pys=("$R3D_LOCATOR_PYTHON"); fi
py=
for candidate in "${pys[@]}"; do
    if [[ ! -x "$candidate" ]]; then continue; fi
    if "$candidate" "$trainer" --help >/dev/null 2>&1; then
        py=$candidate; break
    fi
done
if [[ -z $py ]]; then echo "Set R3D_LOCATOR_PYTHON to the training interpreter with the experiment dependencies (budget requires torch, numpy, numba, zstandard)"; exit 2; fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
if [[ $stage == audit ]]; then
    mkdir -p "$out/rds_audits"
    auditdir=$(mktemp -d "$out/rds_audits/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
    echo "RDS audit | $auditdir" >&2
    "$py" "$trainer" --root "${R3D_DATA_ROOT:-$dataset}" --output "$auditdir/windows.jsonl" "${args[@]}" | tee "$auditdir/summary.json"
    exit 0
fi
common=(--root "${R3D_DATA_ROOT:-$dataset}" --output "$out" "${defaults[@]}" "${args[@]}")
if [[ $stage == prepare || $stage == all ]]; then
    "$py" "$trainer" prepare --device cpu "${common[@]}"
    if [[ $stage == prepare ]]; then exit 0; fi
fi
if [[ $gpu == cpu ]]; then
    if [[ $stage == benchmark ]]; then
        exec "$py" "${trainer%/*}/benchmark.py" --root "${R3D_DATA_ROOT:-$dataset}" --output "$out" --device cpu "${args[@]}"
    fi
    exec "$py" "$trainer" "$stage" --device cpu "${common[@]}"
fi
# Honor scheduler visibility. An explicit list refers to physical IDs or visible UUIDs.
selected=$("$py" - "$gpu" "$reserve" <<'PY'
import os, sys, torch
spec, threshold = sys.argv[1], float(sys.argv[2])
count = torch.cuda.device_count()
mask = os.environ.get("CUDA_VISIBLE_DEVICES")
ids = mask.split(",")[:count] if mask is not None else list(map(str, range(count)))
if spec == "auto":
    chosen = [identifier for i, identifier in enumerate(ids) if torch.cuda.mem_get_info(i)[0] >= threshold * 2**30]
else:
    chosen = []
    for token in spec.split(","):
        if token in ids:
            chosen.append(token)
        else:
            edges = token.split("-")
            if len(edges) != 2 or not all(x.isdigit() for x in edges) or int(edges[0])>int(edges[1]):
                raise SystemExit("Invalid or invisible GPU: "+token)
            chosen.extend(str(x) for x in range(int(edges[0]),int(edges[1])+1))
if not chosen or len(set(chosen))!=len(chosen) or not set(chosen)<=set(ids):
    raise SystemExit(f"No eligible GPU or invalid selection (visible={ids}, requested={spec}, reserve={threshold} GiB)")
print(",".join(chosen))
PY
)
export CUDA_VISIBLE_DEVICES="$selected"
IFS=, read -ra ids <<<"$selected"
echo "Python=$py | GPUs=$selected | data=${R3D_DATA_ROOT:-$dataset} | output=$out"
if [[ $stage == benchmark ]]; then
    exec "$py" "${trainer%/*}/benchmark.py" --root "${R3D_DATA_ROOT:-$dataset}" --output "$out" --ranks "${#ids[@]}" "${args[@]}"
fi
if ((${#ids[@]} == 1)); then exec "$py" "$trainer" "$stage" "${common[@]}"; fi
exec "$py" -m torch.distributed.run --standalone --nproc-per-node="${#ids[@]}" "$trainer" "$stage" "${common[@]}"
