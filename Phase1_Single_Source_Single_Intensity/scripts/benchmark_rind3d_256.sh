#!/usr/bin/env bash
# Foreground benchmark. Run after sourcing Phase4/r3d_env.sh.
set -euo pipefail
export NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL,AVX512_SPR OPENBLAS_CORETYPE=Haswell

DATA_ROOT="${R3D_WORK_ROOT:-/home/qq/yiyu}/rind3d_v3_benchmark_256"
GPU_IDS=0-7
PHASE4_DIR="${R3D_REPO:-$PWD}"
PHYS_WORKERS=1
LABEL_WORKERS=2
LABEL_CPU=auto
RSS_GB=3
RESERVE_CPUS=2
PROGRESS_S=30
while (($#)); do
  case "$1" in
    --root|--gpus|--project|--phys-per-gpu|--label-gpu-per-gpu|--label-cpu|--rss-gb|--reserve-cpus|--progress-s)
      if (($# < 2)); then echo "Missing value for $1" >&2; exit 2; fi
      case "$1" in
        --root) DATA_ROOT=$2 ;;
        --gpus) GPU_IDS=$2 ;;
        --project) PHASE4_DIR=$2 ;;
        --phys-per-gpu) PHYS_WORKERS=$2 ;;
        --label-gpu-per-gpu) LABEL_WORKERS=$2 ;;
        --label-cpu) LABEL_CPU=$2 ;;
        --rss-gb) RSS_GB=$2 ;;
        --reserve-cpus) RESERVE_CPUS=$2 ;;
        --progress-s) PROGRESS_S=$2 ;;
      esac
      shift 2 ;;
    -h|--help)
      echo 'Usage: bash benchmark_rind3d_256.sh [--root NEW_DATA_ROOT] [--gpus 0-7] [--project PHASE4_DIR]'
      echo '  [--phys-per-gpu 1] [--label-gpu-per-gpu 2] [--label-cpu auto] [--rss-gb 3] [--reserve-cpus 2] [--progress-s 30]'
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

cd "$PHASE4_DIR"
if [[ ! -f RIND3D_Dataset100K/scripts/run_node.py ]]; then
  echo 'Run from Phase4_Multi_Source_3D after: source r3d_env.sh' >&2
  exit 2
fi
# A fresh root prevents cached tasks from inflating measured throughput.
mkdir -p "$(dirname "$DATA_ROOT")"
if ! mkdir "$DATA_ROOT"; then
  echo 'Benchmark root already exists. Use --root with a new path; existing data are preserved.' >&2
  exit 2
fi
DATA_ROOT=$(cd "$DATA_ROOT" && pwd -P)
export PYTHONUNBUFFERED=1
python -c 'import json, sys, time; from pathlib import Path; Path(sys.argv[1], "BENCHMARK_RUN.json").write_text(json.dumps(dict(started_unix=time.time(), requested_scenes=256, slots=[0,256], gpus=sys.argv[2], runtime=dict(zip(["phys_per_gpu","label_gpu_per_gpu","label_cpu","rss_gb","reserve_cpus","progress_s"],sys.argv[3:]))), indent=2))' "$DATA_ROOT" "$GPU_IDS" "$PHYS_WORKERS" "$LABEL_WORKERS" "$LABEL_CPU" "$RSS_GB" "$RESERVE_CPUS" "$PROGRESS_S"

python RIND3D_Dataset100K/scripts/run_node.py \
  --root "$DATA_ROOT" --slots 0:256 --gpus "$GPU_IDS" \
  --phys-per-gpu "$PHYS_WORKERS" --label-gpu-per-gpu "$LABEL_WORKERS" \
  --label-cpu "$LABEL_CPU" --rss-gb "$RSS_GB" --reserve-cpus "$RESERVE_CPUS" --progress-s "$PROGRESS_S" \
  2>&1 | tee "$DATA_ROOT/generation.log"

# End-to-end wall time excludes reporting and optional integrity verification.
python -c 'import json, sys, time; from pathlib import Path; p=Path(sys.argv[1], "BENCHMARK_RUN.json"); d=json.loads(p.read_text()); d.update(finished_unix=time.time()); d["elapsed_s"]=d["finished_unix"]-d["started_unix"]; p.write_text(json.dumps(d, indent=2))' "$DATA_ROOT"
python RIND3D_Dataset100K/scripts/report.py "$DATA_ROOT" \
  --out "$DATA_ROOT/REPORT.json" --costs "$DATA_ROOT/label_costs.jsonl" \
  > "$DATA_ROOT/report.log"

python - "$DATA_ROOT" <<'PY'
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1])
report = json.loads((root / 'REPORT.json').read_text())
run = json.loads((root / 'BENCHMARK_RUN.json').read_text())
costs = [json.loads(line) for line in (root / 'label_costs.jsonl').read_text().splitlines() if line.strip()]
walls = [float(row['wall']) for row in costs]
certified = [row for row in costs if row['status'] in ('certified', 'certified_stat')]
elapsed = run['elapsed_s']
accepted = report['accepted']
failures = report['labels']['failures']
rejected = sum(report['rejected'].values())
failed_physical = sum(report['failed'].values())
informative = report['informative_channels']
summary = dict(
    root=str(root), requested_scenes=256, accepted_scenes=accepted,
    windows=report['windows'], informative_channels=informative,
    completed_label_tasks=len(costs), certified_label_tasks=len(certified),
    label_status=dict(Counter(row['status'] for row in costs)),
    rejected_physical_attempts=rejected, failed_physical_attempts=failed_physical,
    label_failures=failures, all_256_scenes_accepted=(accepted == 256),
    all_informative_labels_certified=(len(certified) == informative),
    physical_wall_s=report['physical_wall_s'],
    mean_label_wall_s=statistics.mean(walls) if walls else None,
    mean_certified_label_wall_s=statistics.mean(float(row['wall']) for row in certified) if certified else None,
    label_wall_s_by_side=report['labels']['wall_s_by_side'],
    elapsed_s=elapsed, scenes_per_hour=3600 * accepted / elapsed,
    completed_labels_per_s=len(costs) / elapsed,
    amortized_elapsed_s_per_scene=elapsed / accepted if accepted else None,
    timing_scope={
        'scene': 'Accepted task: geometry, sources, crop selection/rendering, compression and atomic write; excludes queue and worker initialization.',
        'label': 'Labeller call wall time including input preparation inside that call; excludes queue, journal write and later consolidation.',
        'elapsed': 'One fresh node invocation including warmup, retries and pipeline drain; excludes environment setup, smoke, reporting and verification.',
        'parallelism': 'Scene/label task times overlap. Their means must not be added to estimate total wall time.',
    },
)
(root / 'TIMING_SUMMARY.json').write_text(json.dumps(summary, indent=2) + '\n')
lines = [f"Scenes accepted: {accepted}/256; windows: {report['windows']}",
         f"Label tasks: {len(costs)} completed; {len(certified)} certified / {informative} informative channels"]
physical = report['physical_wall_s']
if physical:
    lines.append(f"Scene generation: mean {physical['mean']:.3f} s/scene; P50 {physical['p50']:.3f}; P95 {physical['p95']:.3f}")
if walls:
    lines.append(f"Teacher labelling: mean {summary['mean_label_wall_s']:.3f} s/label")
for side, stats in sorted(summary['label_wall_s_by_side'].items(), key=lambda item: int(item[0])):
    lines.append(f"  Side {side}: n={stats['n']}; mean {stats['mean']:.3f}; P95 {stats['p95']:.3f} s/label")
lines += [f"End-to-end: {elapsed:.1f} s; {summary['scenes_per_hour']:.2f} scenes/hour; {summary['completed_labels_per_s']:.3f} labels/s",
          f"Rejected/failed physical attempts: {rejected}/{failed_physical}; label failures: {failures}",
          f"Saved: {root / 'TIMING_SUMMARY.json'}"]
if not summary['all_256_scenes_accepted'] or not summary['all_informative_labels_certified']:
    lines.append('INCOMPLETE: scene or certified-label coverage is below target; do not treat this as a completed 256-scene benchmark.')
text = '\n'.join(lines) + '\n'
(root / 'TIMING_SUMMARY.txt').write_text(text)
print(text, end='')
PY
