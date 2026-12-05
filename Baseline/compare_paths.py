"""Compare predictions on the very same scene, acquisitions and voxel budget."""
import argparse
import json
from pathlib import Path

from Baseline import repository
from experiment import comparison
from train import save_json


def records(folder):
    return {int(p.stem): json.loads(p.read_text()) for p in folder.glob("[0-9][0-9][0-9][0-9][0-9][0-9].json")}


def compare(left, right, left_arm, right_arm, left_path, right_path, seed):
    lrows, rrows = records(left), records(right)
    if not lrows or lrows.keys() != rrows.keys():
        raise ValueError("recorded scene cohorts differ")
    pairs, checked = [], 0
    for slot, a in sorted(lrows.items()):
        b = rrows[slot]
        if any(a[k] != b[k] for k in ("slot", "id", "k", "voxels_per_arm")):
            raise ValueError(f"scene or budget differs at {slot}")
        if "scene_sha" in a and "scene_sha" in b and a["scene_sha"] != b["scene_sha"]:
            raise ValueError(f"scene file differs at {slot}")
        for x, y in zip(a[left_path], b[right_path], strict=True):
            if any(x[k] != y[k] for k in ("origin", "side", "used")):
                raise ValueError(f"observations use different acquisition paths at {slot}")
            if "measurement_sha256" in x and "measurement_sha256" in y:
                if x["measurement_sha256"] != y["measurement_sha256"]:
                    raise ValueError(f"measured scalar or SOLID differs at {slot}")
                checked += 1
        pairs.append(dict(k=a["k"], scores={"A": a["scores"][left_arm], "B": b["scores"][right_arm]}))
    return dict(**comparison(pairs, seed), measurement_hashes_compared=checked, left_arm=left_arm,
                right_arm=right_arm, left_path=left_path, right_path=right_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--left-arm", default="C")
    parser.add_argument("--right-arm", default="C")
    parser.add_argument("--left-path", default="path", choices=("path", "random_path"))
    parser.add_argument("--right-path", default="path", choices=("path", "random_path"))
    parser.add_argument("--seed", type=int, default=17)
    a = parser.parse_args()
    result = compare(a.left, a.right, a.left_arm, a.right_arm, a.left_path, a.right_path, a.seed)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(a.output, result)


if __name__ == "__main__":
    main()
