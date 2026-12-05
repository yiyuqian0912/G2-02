"""Pair scene outcomes on shared measurements or independently acquired, equally charged routes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from Baseline.acquisition import record_directory
from active import DEFAULT_BUDGETS, Frontier, voxel_budget
from experiment import comparison
from scene import setup_box
from train import save_json


def records(folder):
    directory = record_directory(folder)
    rows = {int(p.stem): json.loads(p.read_text()) for p in directory.glob("[0-9][0-9][0-9][0-9][0-9][0-9].json")}
    summary = folder / "summary.json"
    if summary.is_file() and json.loads(summary.read_text())["test_scenes"] != len(rows):
        raise ValueError(f"scene files disagree with the final summary in {folder}")
    return rows


def endpoint(row, arm, path, protocol=None):
    expected = {"path": "C", "random_path": "random"}[path]
    if arm != expected:
        raise ValueError(f"{path} corresponds to scores[{expected}], requested scores[{arm}]")
    route = row[path]
    if not route or route[0]["side"] != 64:
        raise ValueError("missing the initial 64-cube")
    budget = row["voxels_per_arm"]
    # Short diagnostic budgets use a smaller max tile. Real reference budgets always use 256.
    if protocol:
        start, _ = setup_box(row["slot"], protocol["seed"], protocol["side"], protocol["initial"])
        if list(start) != route[0]["origin"]:
            raise ValueError("path starts at the wrong registered location")
        max_tile = protocol["max_tile"]
    else:
        max_tile = 256 if budget in {voxel_budget(p) for p in DEFAULT_BUDGETS} else max(s["side"] for s in route)
    frontier = Frontier(budget, max_tile)
    for i, step in enumerate(route):
        side, origin = step["side"], step["origin"]
        if i:
            choices, allowed, _, _ = frontier.candidates()
            if side != allowed or not np.any(np.all(choices == origin, axis=1)):
                raise ValueError("illegal acquisition in recorded path")
        frontier.add(origin, side, 0)
        if step["used"] != frontier.used:
            raise ValueError("incorrect cumulative charge in path")
    if frontier.used != budget:
        raise ValueError("path did not spend its complete declared budget")
    scores = row["scores"][arm]
    final = route[-1].get("scores")
    if final is not None and (scores.keys() != final.keys() or any(
            not np.isclose(scores[k], final[k], rtol=1e-10, atol=1e-12) for k in scores)):
        raise ValueError("reported score differs from the selected path endpoint")
    return route, scores


def compare(left, right, left_arm, right_arm, left_path, right_path, seed, *, independent=False, percent=None,
            protocols=(None, None)):
    lrows, rrows = records(left), records(right)
    if not lrows or lrows.keys() != rrows.keys():
        raise ValueError("recorded scene cohorts differ")
    pairs, identities, checked, paired_steps = [], [], 0, 0
    for slot, a in sorted(lrows.items()):
        b = rrows[slot]
        if a["slot"] != slot or any(a[k] != b[k] for k in ("slot", "id", "k", "voxels_per_arm")):
            raise ValueError(f"scene or budget differs at {slot}")
        if percent is not None and any(r["voxels_per_arm"] != voxel_budget(percent)
                                       or r.get("budget_percent", percent) != percent for r in (a, b)):
            raise ValueError(f"expected the registered {percent}% budget at {slot}")
        if "scene_sha" in a and "scene_sha" in b and a["scene_sha"] != b["scene_sha"]:
            raise ValueError(f"scene file differs at {slot}")
        a_path, a_scores = endpoint(a, left_arm, left_path, protocols[0])
        b_path, b_scores = endpoint(b, right_arm, right_path, protocols[1])
        if independent:
            if (left_path != "path" or right_path != "path"
                    or any(r.get("mode", "active") != "active" for r in (a, b))):
                raise ValueError("independent comparison requires two active policy endpoints")
            # Only the starting observation must coincide for separately chosen actions.
            a_path, b_path = a_path[:1], b_path[:1]
        for x, y in zip(a_path, b_path, strict=True):
            if any(x[k] != y[k] for k in ("origin", "side", "used")):
                raise ValueError(f"observations use different acquisition paths at {slot}")
            paired_steps += 1
            if "measurement_sha256" in x and "measurement_sha256" in y:
                if x["measurement_sha256"] != y["measurement_sha256"]:
                    raise ValueError(f"measured scalar or SOLID differs at {slot}")
                checked += 1
            elif "mode" in a and "mode" in b:
                raise ValueError(f"missing promised measurement hash at {slot}")
        identities.append((slot, a["id"], a["k"], a.get("scene_sha"), b.get("scene_sha")))
        pairs.append(dict(k=a["k"], scores={"A": a_scores, "B": b_scores}))
    return dict(**comparison(pairs, seed), measurement_hashes_compared=checked, left_arm=left_arm,
                right_arm=right_arm, left_path=left_path, right_path=right_path, paired_steps=paired_steps,
                pairing="independent_policies" if independent else "shared_path",
                cohort_sha256=hashlib.sha256(json.dumps(identities).encode()).hexdigest())


def compare_budgets(left, right, *args, independent=False):
    reports = {}
    signatures = {}
    models = {}
    for pct in DEFAULT_BUDGETS:
        folders = [root / f"budget_{pct:02d}" for root in (left, right)]
        protocols, recipes = [], []
        for arm, folder in zip(("left", "right"), folders, strict=True):
            summary = json.loads((folder / "summary.json").read_text())
            if summary["budget_percent"] != pct or summary["voxels_per_arm"] != voxel_budget(pct):
                raise ValueError(f"summary does not match the registered {pct}% budget")
            recipe = summary.get("recipe", {})
            protocol = recipe.get("protocol", summary.get("protocol"))
            protocols.append(protocol)
            # Main hashes the SCENE table; Baseline's 'snapshot' pins an NPZ file.
            identity_fields = (recipe if recipe else {"renderer": (protocol or {}).get("renderer"),
                               "snapshot_table_sha256": (protocol or {}).get("snapshot")})
            recipes.append(identity_fields)
            models[arm] = {k: identity_fields[k] for k in ("architecture", "model_profile", "prediction_grid",
                           "locator_stage", "locator", "snapshot", "snapshot_table_sha256") if k in identity_fields}
            if not recipe:
                models[arm].update(architecture="RIND3D", weights=summary.get("weights"))
            models[arm]["policy_sha256"] = summary.get("policy_sha256")
            identity = (recipe.get("snapshot"), recipe.get("locator"), recipe.get("renderer"),
                        summary.get("policy_sha256"), summary.get("weights"), protocol)
            if signatures.setdefault(arm, identity) != identity:
                raise ValueError("protocol, renderer, snapshot or frozen model changed across budgets")
        for key in ("snapshot", "snapshot_table_sha256", "renderer"):
            if all(r.get(key) is not None for r in recipes) and recipes[0][key] != recipes[1][key]:
                raise ValueError(f"comparison inputs differ: {key}")
        if all(protocols) and any(protocols[0][k] != protocols[1][k]
                                  for k in ("seed", "side", "initial", "max_tile", "zone")):
            raise ValueError("different acquisition protocols")
        reports[str(pct)] = compare(*folders, *args, independent=independent, percent=pct, protocols=protocols)
    if len({r["cohort_sha256"] for r in reports.values()}) != 1:
        raise ValueError("scene cohort changed across budgets")
    return dict(budget_percents=list(DEFAULT_BUDGETS), models=models,
                voxels={str(p): voxel_budget(p) for p in DEFAULT_BUDGETS}, by_budget=reports)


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
    parser.add_argument("--all-budgets", action="store_true", help="require all three registered physical budgets")
    parser.add_argument("--independent-policies", action="store_true",
                        help="pair active systems by scene, initial observation and cost; allow different actions")
    a = parser.parse_args()
    fn = compare_budgets if a.all_budgets else compare
    result = fn(a.left, a.right, a.left_arm, a.right_arm, a.left_path, a.right_path, a.seed,
                independent=a.independent_policies)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(a.output, result)


if __name__ == "__main__":
    main()
