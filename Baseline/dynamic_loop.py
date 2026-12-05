"""Run paired paths or train/evaluate an independent RIND3D policy."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from Baseline.acquisition import Renderer, episode, protocol_for, record_directory
from Baseline.data import frozen_snapshot, read_cohorts
from Baseline.policy_train import train_policy
from Baseline.runtime import config, load_predictor, runtime
from Baseline.train_loop import add_devices, add_rendering
from active import Policy, prior, score
from experiment import comparison
from train import atomic, exclusive, save_json


def arguments(architecture):
    p = argparse.ArgumentParser(description=f"Dynamic acquisition with {architecture}")
    p.add_argument("action", choices=("train-ppo", "evaluate"))
    for field in ("config", "checkpoint", "root", "snapshot", "scenes", "output"):
        p.add_argument(f"--{field}", type=Path, required=True)
    p.add_argument("--mode", choices=("random", "shared", "active"), default="random")
    p.add_argument("--replay", type=Path, help="reference 000000.json directory, or parent of budget_XX directories")
    p.add_argument("--path-key", choices=("path", "random_path"), default="path")
    p.add_argument("--policy", type=Path)
    p.add_argument("--random-control", action="store_true")
    p.add_argument("--save-fields", type=int, default=0)
    p.add_argument("--updates", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--budgets", nargs="+", type=int)
    add_devices(p)
    add_rendering(p)
    return p.parse_args()


def check_args(args, cfg, protocol):
    budgets = args.budgets or protocol["budget_percents"]
    if (len(set(budgets)) != len(budgets) or any(b not in protocol["budget_percents"] for b in budgets)
            or args.threads < 1 or args.save_fields < 0):
        raise ValueError("invalid budgets, saved field count or thread count")
    if args.renderer == "rows" and cfg["profile"] != "smoke":
        raise ValueError("CPU rows is a diagnostic renderer reserved for smoke tests")
    if args.root.resolve() in (args.output.resolve(), *args.output.resolve().parents):
        raise ValueError("keep results outside the scientific archive")
    if args.action == "evaluate":
        if ((args.mode == "shared") != bool(args.replay) or (args.mode == "active") != bool(args.policy)
                or args.resume or args.updates is not None or args.mode == "random" and args.random_control):
            raise ValueError("shared evaluation needs --replay, active evaluation needs --policy")
    elif args.policy or args.replay or args.mode != "random":
        raise ValueError("train-ppo trains its own policy")
    return sorted(budgets)


def dynamic(architecture):
    args = arguments(architecture)
    cfg = config(args.config, architecture)
    protocol = protocol_for(cfg)
    budgets = check_args(args, cfg, protocol)
    table, signature = frozen_snapshot(args.snapshot)
    folds = read_cohorts(args.scenes, table, protocol, signature)
    with runtime(args) as ctx, exclusive(args.output, ctx.rank):
        model, saved, locator_hash = load_predictor(args.checkpoint, architecture, ctx.device)
        if saved["snapshot"] != signature or saved["model"] != cfg["model"] or saved["profile"] != cfg["profile"]:
            raise ValueError("predictor, model configuration and frozen archive differ")
        if saved["stage"] == "history" and saved["protocol"] != protocol:
            raise ValueError("history checkpoint was trained with a different acquisition protocol")
        recipe = dict(architecture=architecture, locator=locator_hash,
                      snapshot=signature, scenes=hashlib.sha256(args.scenes.read_bytes()).hexdigest(),
                      amp=saved["amp"], protocol=protocol, renderer=args.renderer, budgets=budgets)
        renderer = Renderer(args.root, args.renderer, ctx.device, args.renderer_python, args.renderer_env)
        try:
            if args.action == "train-ppo":
                opt = cfg["ppo"]
                args.updates = args.updates if args.updates is not None else opt["updates"]
                if min(args.updates, opt["episodes_per_rank"], opt["epochs"], opt["validation_scenes"],
                       opt["validate_every"]) < 1 or not 0 < opt["lr"] < 1:
                    raise ValueError("invalid PPO settings")
                settings = {k: v for k, v in opt.items() if k != "updates"}
                train_policy(model, renderer, folds, dict(**recipe, optimization=settings, world=ctx.world),
                             args, ctx)
            else:
                recipe.update(model_profile=saved["profile"], prediction_grid=model.grid, locator_stage=saved["stage"],
                              snapshot_table_sha256=hashlib.sha256(table.tobytes()).hexdigest())
                evaluate(model, renderer, folds["test"], recipe, args, ctx)
        finally:
            renderer.close()


def replay_actions(path, pct, row, key, budget):
    folder = path / f"budget_{pct:02d}"
    file = record_directory(folder if folder.is_dir() else path) / f"{row['slot']:06d}.json"
    record = json.loads(file.read_text())
    if (record["slot"] != row["slot"] or record["id"] != row["id"] or record["voxels_per_arm"] != budget
            or record.get("budget_percent", pct) != pct or record.get("scene_sha", row["sha"]) != row["sha"]):
        raise ValueError(f"wrong scene identity or budget in {file}")
    return record[key]


def evaluate(model, renderer, rows, recipe, args, ctx):
    protocol = recipe["protocol"]
    actor = None
    policy_sha = None
    if args.policy:
        data = args.policy.read_bytes()
        policy_sha = hashlib.sha256(data).hexdigest()
        state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        saved = state["recipe"]
        if any(saved[k] != recipe[k] for k in ("architecture", "locator", "protocol", "snapshot", "scenes", "renderer")):
            raise ValueError("policy and frozen observation experiment differ")
        if not set(recipe["budgets"]).issubset(saved["budgets"]):
            raise ValueError("requested evaluation budget is absent from PPO training")
        actor = Policy(budget_conditioned=True).to(ctx.device).eval()
        actor.load_state_dict(state["policy"])
    for pct in recipe["budgets"]:
        folder = args.output / f"budget_{pct:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        budget = protocol["budget_voxels"][str(pct)]
        for index in range(ctx.rank, len(rows), ctx.world):
            row = rows[index]
            renderer.load(row)
            path = replay_actions(args.replay, pct, row, args.path_key, budget) if args.replay else None
            p, steps, _ = episode(renderer, model, row, protocol, ctx.device, pct, amp=recipe["amp"],
                                  policy=actor, replay=path, scores=True)
            result = dict(slot=row["slot"], id=row["id"], k=row["k"], scene_sha=row["sha"],
                          voxels_per_arm=budget, budget_percent=pct, mode=args.mode, path=steps,
                          scores={"C": steps[-1]["scores"], "initial": steps[0]["scores"],
                                  "uniform": score(prior(ctx.device), renderer.xyz)})
            if args.random_control:
                _, random_steps, _ = episode(renderer, model, row, protocol, ctx.device, pct, amp=recipe["amp"],
                                              scores=True)
                result["random_path"] = random_steps
                result["scores"]["random"] = random_steps[-1]["scores"]
            dest = folder / f"{row['slot']:06d}.json"
            if index < args.save_fields:
                atomic(dest.with_suffix(".npz"), lambda f: np.savez_compressed(
                    f, probability_xyz=p.cpu().numpy().reshape((128,)*3)))
            save_json(dest, result)
        ctx.barrier()
        if ctx.rank == 0:
            records = [json.loads((folder / f"{r['slot']:06d}.json").read_text()) for r in rows]
            report = dict(**comparison(records, protocol["seed"]), mode=args.mode, recipe=recipe,
                          budget_percent=pct, voxels_per_arm=budget, actual_volume_fraction=budget/1024**3,
                          policy_sha256=policy_sha)
            save_json(folder / "summary.json", report)
            print(f"{folder / 'summary.json'}", flush=True)
