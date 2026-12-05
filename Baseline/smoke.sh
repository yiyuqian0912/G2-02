#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage from G2-02: bash Baseline/smoke.sh DATA_ROOT NEW_OUTPUT_DIRECTORY" >&2
  exit 2
fi
data=$1
out=$2
py=${PYTHON:-python}
mkdir -- "$out"

"$py" -m Baseline.prepare --root "$data" --snapshot "$out/snapshot.npz" \
  --active-scenes "$out/scenes.json" --scene-limit 1 --config Baseline/PerceiverIO/smoke.json
dataset=(--root "$data" --snapshot "$out/snapshot.npz" --device cpu)
render=(--scenes "$out/scenes.json" --renderer rows)

for arch in PerceiverIO TFNO; do
  cfg="Baseline/$arch/smoke.json"
  dir="$out/$arch"
  "$py" -m "Baseline.$arch.train" archive "${dataset[@]}" --config "$cfg" --output "$dir/archive" --limit 4
  "$py" -m "Baseline.$arch.train" archive "${dataset[@]}" --config "$cfg" --output "$dir/archive" \
    --limit 4 --epochs 2 --resume
  "$py" -m "Baseline.$arch.infer" "${dataset[@]}" --checkpoint "$dir/archive/best.pt" \
    --output "$dir/static-test" --limit 2
  "$py" -m "Baseline.$arch.train" history "${dataset[@]}" "${render[@]}" --config "$cfg" \
    --output "$dir/history" --initialize "$dir/archive/best.pt"
  dynamic=("${dataset[@]}" "${render[@]}" --config "$cfg" --checkpoint "$dir/history/best.pt")
  "$py" -m "Baseline.$arch.dynamic" train-ppo "${dynamic[@]}" --output "$dir/ppo"
  "$py" -m "Baseline.$arch.dynamic" train-ppo "${dynamic[@]}" --output "$dir/ppo" --updates 2 --resume
  "$py" -m "Baseline.$arch.dynamic" evaluate "${dynamic[@]}" --output "$dir/active" \
    --mode active --policy "$dir/ppo/best.pt" --random-control --save-fields 1
done

"$py" -m Baseline.TFNO.dynamic evaluate "${dynamic[@]}" --mode shared \
  --replay "$out/PerceiverIO/active" --path-key random_path --output "$out/TFNO/shared"
for budget in budget_05 budget_10; do
  "$py" -m Baseline.compare_paths "$out/PerceiverIO/active/$budget" "$out/TFNO/shared/$budget" \
    --left-arm random --left-path random_path --output "$out/paired-$budget.json"
done
