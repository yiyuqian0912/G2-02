from pathlib import Path

import numpy as np
import pytest
import torch

from Baseline.acquisition import episode, protocol_for, random_path
from Baseline.data import Reading
from Baseline.policy_train import ppo_update, returns
from Baseline.runtime import Runtime, config, model_from
from active import Policy, edge_fraction, voxel_budget
from Baseline.predict import ObservationMemory

HERE = Path(__file__).resolve().parents[1]


class Sensor:
    # Represent the scene only in the teacher / evaluation side of the boundary.
    xyz = np.array([[816.0, 512.0, 770.0], [625.0, 750., 475.]])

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
