"""Independent PPO with the reference masked policy, rewards and budget weighting."""
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from Baseline.acquisition import episode
from Baseline.runtime import checkpoint, performance
from active import Policy, policy_batches, score
from train import save_json


def returns(rollout, budget):
    total = 0.
    for step in reversed(rollout):
        total = total + step["reward"]
        step["ret"] = total.to(step["value"].dtype)
        step["budget_index"] = budget
    return rollout


def ppo_update(policy, optimizer, steps, groups, epochs, ctx):
    device = ctx.device
    group = torch.tensor([s["budget_index"] for s in steps], device=device, dtype=torch.long)
    adv = (torch.stack([s["ret"]-s["value"] for s in steps]) if steps else torch.empty(0, device=device))
    moments = torch.zeros((groups, 3), device=device, dtype=torch.float64)
    moments.index_add_(0, group, torch.stack((adv, adv.square(), torch.ones_like(adv)), 1).double())
    counts = ctx.sum(moments)[:, 2]
    if (counts == 0).any():
        raise ValueError("a PPO budget has no actions")
    mean, second = (moments[:, :2] / counts[:, None]).unbind(1)
    z = ((adv - mean[group]) / (second-mean.square()).clamp_min(1e-8).sqrt()[group]).float()
    terms = torch.stack((z, (1 / (counts[group] * groups)).float()), dim=1)
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        for features, legal, action, old_lp, target, a in policy_batches(steps, terms):
            advantage, weight = a.unbind(1)
            distribution, value = policy(features, legal)
            ratio = (distribution.log_prob(action)-old_lp).exp()
            actor = -torch.minimum(ratio*advantage, ratio.clamp(.8, 1.2)*advantage)
            loss = actor + .5*(value-target).square() - .01*distribution.entropy()
            (loss*weight).sum().backward()
        # Each term already has its GLOBAL weight. Sum gradients once per PPO epoch.
        if ctx.world > 1:
            params = list(policy.parameters())
            flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in params])
            for p, gradient in zip(params, ctx.sum(flat).split([p.numel() for p in params]), strict=True):
                p.grad = gradient.view_as(p).clone()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    return counts.to(torch.int64).tolist()


def train_policy(model, renderer, folds, recipe, args, ctx):
    protocol = recipe["protocol"]
    budgets, opt = recipe["budgets"], recipe["optimization"]
    output = Path(args.output)
    last = output / "latest.pt"
    torch.manual_seed(protocol["seed"])
    policy = Policy(budget_conditioned=True).to(ctx.device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=opt["lr"])
    begin, best = 0, -1.
    if args.resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["recipe"] != recipe:
            raise ValueError("PPO checkpoint and experiment recipe differ")
        policy.load_state_dict(state["policy"])
        optimizer.load_state_dict(state["optimizer"])
        begin, best = state["update"], state["best"]
    elif last.exists():
        raise FileExistsError("use --resume or a new PPO directory")
    for update in range(begin+1, args.updates+1):
        t0 = perf_counter()
        if ctx.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(ctx.device)
        torch.manual_seed(protocol["seed"]+update*ctx.world+ctx.rank)
        rng = np.random.default_rng([protocol["seed"], update, ctx.rank, 918])
        steps = []
        for i in rng.integers(len(folds["train"]), size=opt["episodes_per_rank"]):
            row = folds["train"][i]
            renderer.load(row)
            for j, budget in enumerate(budgets):
                _, _, rollout = episode(renderer, model, row, protocol, ctx.device, budget,
                                       amp=recipe["amp"], policy=policy, learn=True)
                steps.extend(returns(rollout, j))
        counts = ppo_update(policy, optimizer, steps, len(budgets), opt["epochs"], ctx)
        report = dict(update=update, actions_by_budget=dict(zip(budgets, counts, strict=True)),
                      **performance(t0, ctx.device))
        if update == 1 or update == args.updates or update % opt["validate_every"] == 0:
            totals = torch.zeros(len(budgets)+1, device=ctx.device, dtype=torch.float64)
            for row in folds["val"][:opt["validation_scenes"]][ctx.rank::ctx.world]:
                renderer.load(row)
                for j, budget in enumerate(budgets):
                    p, _, _ = episode(renderer, model, row, protocol, ctx.device, budget,
                                      amp=recipe["amp"], policy=policy)
                    totals[j] += score(p, renderer.xyz)["mass128"]
                totals[-1] += 1
            ctx.sum(totals)
            if totals[-1] <= 0:
                raise ValueError("empty policy validation")
            metrics = totals[:-1] / totals[-1]
            report.update(val_mass128=float(metrics.mean()), by_budget=dict(zip(budgets, metrics.tolist(), strict=True)))
        if ctx.rank == 0:
            new_best = report.get("val_mass128", -1) > best
            if new_best:
                best = report["val_mass128"]
            state = dict(recipe=recipe, policy=policy.state_dict(), optimizer=optimizer.state_dict(),
                         update=update, best=best)
            if new_best:
                checkpoint(output / "best.pt", state)
            checkpoint(last, state)
            save_json(output / "epochs" / f"ppo-{update:05d}.json", report)
            print(report, flush=True)
        ctx.barrier()
