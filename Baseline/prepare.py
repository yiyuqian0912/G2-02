"""Prepare the common frozen mixed-locator snapshot and optional active cohort."""
import argparse
from pathlib import Path

from Baseline.acquisition import protocol_for
from Baseline.data import cohorts, frozen_snapshot, make_snapshot
from Baseline.runtime import MODELS, config
from train import save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--active-scenes", type=Path)
    parser.add_argument("--config", type=Path, help="model configuration for active acquisition")
    parser.add_argument("--architecture", choices=MODELS, default="PerceiverIO")
    parser.add_argument("--scene-limit", type=int, default=0)
    parser.add_argument("--require-scenes", type=int, default=0)
    args = parser.parse_args()
    if min(args.scene_limit, args.require_scenes) < 0:
        parser.error("negative scene limits")
    if not args.snapshot.exists():
        args.snapshot.parent.mkdir(parents=True, exist_ok=True)
        make_snapshot(args.root, args.snapshot, args.require_scenes, complete_windows_only=True)
    table, signature = frozen_snapshot(args.snapshot)
    if args.active_scenes is not None:
        if args.config is None:
            parser.error("--active-scenes requires --config")
        if args.active_scenes.exists():
            raise FileExistsError(args.active_scenes)
        protocol = protocol_for(config(args.config, args.architecture))
        folds = cohorts(args.root, table, seed=protocol["seed"], limit=args.scene_limit)
        if any(not rows for rows in folds.values()):
            raise ValueError("one or more acquisition splits are empty")
        args.active_scenes.parent.mkdir(parents=True, exist_ok=True)
        save_json(args.active_scenes, dict(protocol=protocol, snapshot_sha256=signature, folds=folds))


if __name__ == "__main__":
    main()
