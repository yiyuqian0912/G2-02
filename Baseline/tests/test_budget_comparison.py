"""Synthetic score fixtures on the real reference frontier. No simulated physics."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from Baseline.acquisition import protocol_for, random_path
from Baseline.compare_paths import compare_budgets, endpoint
from Baseline.data import frozen_snapshot, read_cohorts
from Baseline.dynamic_loop import replay_actions
from Baseline.runtime import config
from active import voxel_budget
from locator_data import SCENE, SPLITS

BASE = Path(__file__).resolve().parents[1]
PROTOCOL = protocol_for(config(BASE/"PerceiverIO"/"voxel-input.json", "PerceiverIO"))
ARGS = ("C", "C", "path", "path", 17)


def write_set(root, offset=311, *, main=False):
    for pct in (5, 10, 15):
        path = random_path(29, PROTOCOL, pct, seed_offset=offset)
        scores = {"mass128": 0.007}
        for i, step in enumerate(path):
            step.update(scores=scores, measurement_sha256=f"{i:064x}")
        row = dict(id="scene", slot=29, k=1, voxels_per_arm=voxel_budget(pct), budget_percent=pct,
                   scores={"C": scores}, path=path)
        folder = root / f"budget_{pct:02d}"
        record_folder = folder
        report = dict(test_scenes=1, budget_percent=pct, voxels_per_arm=voxel_budget(pct))
        if main:
            tag = "1234567890abcdef"
            record_folder = folder/tag
            report.update(records=f"/previous/machine/{tag}", protocol=PROTOCOL, weights={"single": "s"})
            for step in path:
                del step["measurement_sha256"]
        else:
            row.update(mode="active", scene_sha="sha")
            report.update(recipe=dict(protocol=PROTOCOL, locator="l", snapshot="f", renderer="cuda"))
        record_folder.mkdir(parents=True)
        (record_folder/"000029.json").write_text(json.dumps(row))
        (folder/"summary.json").write_text(json.dumps(report))


def test_comparison_covers_all_physical_budgets_and_uses_the_endpoint(tmp_path):
    write_set(tmp_path)
    results = compare_budgets(tmp_path, tmp_path, *ARGS)["by_budget"]
    for pct in (5, 10, 15):
        r = results[str(pct)]
        assert r["test_scenes"] == 1 and r["measurement_hashes_compared"] == r["paired_steps"]
    file = tmp_path/"budget_15"/"000029.json"
    row = json.loads(file.read_text())
    with pytest.raises(ValueError, match="corresponds"):
        endpoint(row, "random", "path")
    row["path"][-1]["scores"] = {"mass128": 0.9}
    with pytest.raises(ValueError, match="endpoint"):
        endpoint(row, "C", "path")
    row["path"].pop()
    file.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="complete declared budget"):
        compare_budgets(tmp_path, tmp_path, *ARGS)


def test_independent_policies_can_diverge_after_the_same_start(tmp_path):
    left, right = tmp_path/"a", tmp_path/"b"
    write_set(left)
    write_set(right, offset=123)
    with pytest.raises(ValueError, match="different acquisition"):
        compare_budgets(left, right, *ARGS)
    result = compare_budgets(left, right, *ARGS, independent=True)
    assert all(v["paired_steps"] == v["measurement_hashes_compared"] == 1 for v in result["by_budget"].values())
    f = right/"budget_15"/"000029.json"
    row = json.loads(f.read_text())
    row["path"][0]["measurement_sha256"] = "f"*64
    f.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="measured scalar"):
        compare_budgets(left, right, *ARGS, independent=True)
    del row["path"][0]["measurement_sha256"]
    f.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="missing promised"):
        compare_budgets(left, right, *ARGS, independent=True)


def test_main_tagged_output_remains_portable_and_reports_hash_coverage(tmp_path):
    left, right = tmp_path/"baseline", tmp_path/"main"
    write_set(left)
    write_set(right, main=True)
    result = compare_budgets(left, right, *ARGS)
    assert result["by_budget"]["15"]["paired_steps"] > 1
    assert result["by_budget"]["15"]["measurement_hashes_compared"] == 0
    row = dict(slot=29, id="scene", sha="sha")
    assert replay_actions(right, 10, row, "path", voxel_budget(10))[-1]["used"] == voxel_budget(10)
    (right/"budget_15"/"summary.json").unlink()
    with pytest.raises(FileNotFoundError):
        compare_budgets(left, right, *ARGS)


def test_reject_scaled_budget_or_changed_snapshot(tmp_path):
    write_set(tmp_path)
    p = tmp_path/"budget_15"/"summary.json"
    report = json.loads(p.read_text())
    report["recipe"]["snapshot"] = "different"
    p.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="across budgets"):
        compare_budgets(tmp_path, tmp_path, *ARGS)
    report["voxels_per_arm"] = 64**3 + 4*32**3
    p.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="registered 15%"):
        compare_budgets(tmp_path, tmp_path, *ARGS)


def test_teacher_and_cohort_provenance(tmp_path):
    table = np.zeros(0, dtype=SCENE)
    snap = tmp_path/"snapshot.npz"
    np.savez(snap, scenes=table, report=json.dumps({}))
    with pytest.raises(ValueError, match="complete-window"):
        frozen_snapshot(snap)
    path = tmp_path/"scenes.json"
    for protocol in (dict(PROTOCOL, snapshot="other"), dict(PROTOCOL, budget_voxels={"15": 0})):
        path.write_text(json.dumps({"protocol": protocol}))
        with pytest.raises(ValueError, match="snapshot|budget"):
            read_cohorts(path, table, PROTOCOL, "frozen")


def test_main_and_baseline_snapshot_hashes_have_distinct_scopes(tmp_path):
    table = np.zeros(3, dtype=SCENE)
    table["slot"] = table["split"] = np.arange(3)
    table["id"] = [b"a", b"b", b"c"]
    table["physical"] = b"sha"
    table["k"] = 1
    folds = {split: [dict(slot=i, id=r["id"].decode(), sha="sha", k=1)]
             for i, (split, r) in enumerate(zip(SPLITS, table, strict=True))}
    f = tmp_path/"scenes.json"
    table_sha = hashlib.sha256(table.tobytes()).hexdigest()
    f.write_text(json.dumps(dict(protocol=dict(PROTOCOL, snapshot=table_sha), folds=folds)))
    assert read_cohorts(f, table, PROTOCOL, "file-digest") == folds
    f.write_text(json.dumps(dict(protocol=PROTOCOL, snapshot_sha256="file-digest", folds=folds)))
    assert read_cohorts(f, table, PROTOCOL, "file-digest") == folds
    with pytest.raises(ValueError, match="snapshot"):
        read_cohorts(f, table, PROTOCOL, table_sha)
