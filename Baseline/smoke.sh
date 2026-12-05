#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 || ($# -eq 3 && "$3" != --physical-budgets) ]]; then
  echo "Usage from G2-02: bash Baseline/smoke.sh DATA_ROOT NEW_OUTPUT_DIRECTORY [--physical-budgets]" >&2
  exit 2
fi
data=$1
out=$2
py=${PYTHON:-python}
mkdir -- "$out"

cfgdir=Baseline
device=cpu
render=(--renderer rows)
if [[ ${3:-} == --physical-budgets ]]; then
  device=cuda
  cfgdir="$out/config"
  render=(--renderer cuda)
  if [[ -n ${R3D_RENDER_PYTHON:-} ]]; then render+=(--renderer-python "$R3D_RENDER_PYTHON"); fi
  if [[ -n ${R3D_RENDER_ENV:-} ]]; then render+=(--renderer-env "$R3D_RENDER_ENV"); fi
  "$py" - "$cfgdir" <<'PY'
import json
import sys
from pathlib import Path

for arch in ("PerceiverIO", "TFNO"):
    src = Path("Baseline") / arch / "smoke.json"
    cfg = json.loads(src.read_text())
    del cfg["active"]["smoke_extra_tiles"]
    target = Path(sys.argv[1]) / arch / "smoke.json"
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(cfg, indent=2) + "\n")
PY
fi

"$py" -m Baseline.prepare --root "$data" --snapshot "$out/snapshot.npz" \
  --active-scenes "$out/scenes.json" --scene-limit 1 --config "$cfgdir/PerceiverIO/smoke.json"
dataset=(--root "$data" --snapshot "$out/snapshot.npz" --device "$device")
render+=(--scenes "$out/scenes.json")

for arch in PerceiverIO TFNO; do
  cfg="$cfgdir/$arch/smoke.json"
  dir="$out/$arch"
  "$py" -m "Baseline.$arch.train" archive "${dataset[@]}" --config "$cfg" --output "$dir/archive" --limit 4
  "$py" -m "Baseline.$arch.train" archive "${dataset[@]}" --config "$cfg" --output "$dir/archive" \
    --limit 4 --epochs 2 --resume
  "$py" -m "Baseline.$arch.infer" "${dataset[@]}" --checkpoint "$dir/archive/best.pt" \
    --output "$dir/static-test" --limit 2
  "$py" -m "Baseline.$arch.train" history "${dataset[@]}" "${render[@]}" --config "$cfg" \
    --output "$dir/history" --initialize "$dir/archive/best.pt" --epochs 3
  dynamic=("${dataset[@]}" "${render[@]}" --config "$cfg" --checkpoint "$dir/history/best.pt")
  "$py" -m "Baseline.$arch.dynamic" train-ppo "${dynamic[@]}" --output "$dir/ppo"
  "$py" -m "Baseline.$arch.dynamic" train-ppo "${dynamic[@]}" --output "$dir/ppo" --updates 2 --resume
  "$py" -m "Baseline.$arch.dynamic" evaluate "${dynamic[@]}" --output "$dir/active" \
    --mode active --policy "$dir/ppo/best.pt" --random-control --save-fields 1
done

"$py" -m Baseline.TFNO.dynamic evaluate "${dynamic[@]}" --mode shared \
  --replay "$out/PerceiverIO/active" --path-key random_path --output "$out/TFNO/shared"
if [[ ${3:-} == --physical-budgets ]]; then
  "$py" -m Baseline.compare_paths "$out/PerceiverIO/active" "$out/TFNO/shared" \
    --left-arm random --left-path random_path --all-budgets --output "$out/paired-shared.json"
  "$py" -m Baseline.compare_paths "$out/PerceiverIO/active" "$out/TFNO/active" \
    --independent-policies --all-budgets --output "$out/paired-active.json"
else
  for budget in budget_05 budget_10 budget_15; do
    "$py" -m Baseline.compare_paths "$out/PerceiverIO/active/$budget" "$out/TFNO/shared/$budget" \
      --left-arm random --left-path random_path --output "$out/paired-$budget.json"
  done
fi
