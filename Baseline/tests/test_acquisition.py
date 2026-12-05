from pathlib import Path

import numpy as np
import pytest
import torch

from Baseline.acquisition import Histories, episode, protocol_for, random_path
from Baseline.data import Reading
from Baseline.policy_train import ppo_update, returns
from Baseline.runtime import Runtime, config, model_from
from active import Policy, edge_fraction, voxel_budget
from Baseline.predict import ObservationMemory

HERE = Path(__file__).resolve().parents[1]


class Sensor:
    # Represent the scene only in the teacher / evaluation side of the boundary.
    xyz = np.array([[816.0, 512.0, 770.0], [625.0, 750., 475.]])

    def load(self, row):
        pass

    def measurement(self, origin, side):
        x = np.arange(side)[None, None, :]
        a = (x + origin[0] + origin[2]) % 12 >= 2
        return Reading(origin, np.broadcast_to(a, (side,)*3).astype(np.uint8), np.array([0., .24]))


def test_registered_budgets_remain_reference_budgets():
    cfg = config(HERE/"PerceiverIO"/"config.json", "PerceiverIO")
    protocol = protocol_for(cfg)
    assert protocol["budget_voxels"] == {str(p): voxel_budget(p) for p in (5, 10, 15)}
    assert protocol["initial"] == 64 and protocol["max_tile"] == 256
    for p in (5, 10, 15):
        path = random_path(29, protocol, p)
        assert path[-1]["used"] == voxel_budget(p)
        assert sum(w["side"]**3 for w in path) == voxel_budget(p)


def test_history_balances_training_cycles_and_validates_every_scene_at_every_budget():
    protocol = protocol_for(config(HERE/"PerceiverIO"/"smoke.json", "PerceiverIO"))
    rows = [{"slot": 738}, {"slot": 29}]
    train = Histories(rows, protocol, Sensor(), train=True)
    val = Histories(rows, protocol, Sensor(), train=False)
    assert len(train) == 2 and len(val) == 6
    for cycle in (0, 1):
        draws = {row["slot"]: [] for row in rows}
        for epoch in range(cycle*3+1, cycle*3+4):
            train.epoch = epoch
            for i in range(len(train)):
                slot, budget, _ = train[i].key
                draws[slot].append(budget)
        assert all(sorted(x) == [5, 10, 15] for x in draws.values())
    keys = [val[i].key for i in range(len(val))]
    assert [k[:2] for k in keys] == [(r["slot"], b) for r in rows for b in (5, 10, 15)]
    val.epoch = 99
    assert [val[i].key for i in range(len(val))] == keys
    assert not train[-1].valid and not val[-1].valid


def test_common_paths_active_update_and_invalid_replay():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    cfg = config(HERE/"PerceiverIO"/"smoke.json", "PerceiverIO")
    device = torch.device("cpu")
    model = model_from("PerceiverIO", cfg["model"], device).requires_grad_(False).eval()
    protocol = protocol_for(cfg)
    row = {"slot": 738}
    sensor = Sensor()
    p, path, _ = episode(sensor, model, row, protocol, device, 5)
    reference = random_path(row["slot"], protocol, 5)
    assert path == reference and len(path) == 3
    q, _, _ = episode(sensor, model, row, protocol, device, 5, replay=reference)
    assert torch.equal(p, q)
    _, measured, _ = episode(sensor, model, row, protocol, device, 5, scores=True)
    altered = [dict(measured[0], measurement_sha256="0"*64), *measured[1:]]
    with pytest.raises(ValueError, match="measured response"):
        episode(sensor, model, row, protocol, device, 5, replay=altered)
    r = sensor.measurement(tuple(path[0]["origin"]), path[0]["side"])
    assert ObservationMemory(model, device).add(r) == edge_fraction(r.levels, r.values, device)
    with pytest.raises(ValueError, match="budget"):
        episode(sensor, model, row, protocol, device, 5, replay=reference[:-1])
    illegal = [reference[0], dict(reference[1], origin=reference[0]["origin"]), reference[2]]
    with pytest.raises(ValueError, match="frontier"):
        episode(sensor, model, row, protocol, device, 5, replay=illegal)
    actor = Policy(budget_conditioned=True)
    opt = torch.optim.Adam(actor.parameters(), lr=.0003)
    before = actor.actor.weight.detach().clone()
    _, _, steps = episode(sensor, model, row, protocol, device, 5, policy=actor, learn=True)
    stats = ppo_update(actor, opt, returns(steps, 0), 1, 2, Runtime(device, 0, 1))
    assert stats == [2]
    assert not torch.equal(before, actor.actor.weight)
