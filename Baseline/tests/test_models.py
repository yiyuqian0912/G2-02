"""Axis, input privacy, probability and gradient regressions for both architectures."""
from pathlib import Path

import numpy as np
import pytest
import torch

from Baseline.data import Example, archived_measurement, coordinate_target, rebin
from Baseline.evaluation import archive_scores
from Baseline.observation import Reading, add_box, available, bounds, logmass, patch_grid
from Baseline.predict import ObservationMemory
from Baseline.runtime import config, model_from
from window_data import acquire

HERE = Path(__file__).resolve().parents[1]
DEVICE = torch.device("cpu")


def reading(origin, side, seed):
    rng = np.random.default_rng(seed)
    levels = rng.integers(3, size=(side, side, side), dtype=np.uint8)
    return Reading(origin, levels, np.array([0., .3125]))


def test_world_placement_and_measured_zero_at_unaligned_origin():
    # Voxel (x,y,z) maps to an asymmetric XYZ bin, including at the slab seam.
    xyz = np.array([7, 19, 14])
    levels = np.zeros((20,)*3, dtype=np.uint8)
    levels[11, 6, 4] = 1
    levels[13, 8, 4] = 2
    r = Reading(tuple(xyz), levels, np.array([0., 1.]))
    p = patch_grid(r, 8, 2, DEVICE)
    assert p.origin == (0, 16, 8)
    lit = (xyz + [4, 6, 11] - p.origin)//2
    solid = (xyz + [4, 8, 13] - p.origin)//2
    assert p.channels[(0, *lit)] == 1/32
    assert p.channels[(2, *solid)] == 1/8
    assert p.channels[4].sum() == 20**3/8
    assert p.channels[3].sum() == 7/8  # lit voxel and its six dark, FREE neighbors
    assert not p.channels[:, 0, 0, 0].any()
    assert (p.channels[0] == 0).logical_and(p.channels[4] > 0).any()


def test_archive_input_is_the_reference_scalar_measurement():
    rng = np.random.default_rng(7)
    raw = rng.integers(2, size=(4, 8**3), dtype=np.uint8)
    row = dict(side=8, bits=torch.tensor(np.packbits(raw, axis=1)), origin=(19, 9, 12),
               amplitudes=np.array([.75, .25, .50]))
    r = archived_measurement(row)
    value, solid, _ = acquire(row, DEVICE)
    np.testing.assert_array_equal(r.levels == len(r.values), solid.numpy())
    np.testing.assert_array_equal(np.r_[r.values, 0.][r.levels], value.numpy())
    assert set(vars(r)) == {"origin", "levels", "values"}


def test_exact_partial_support_and_overlapping_window_rejection():
    r = Reading((3, 17, 20), np.zeros((16,)*3, np.uint8), np.array([0.]))
    legal = available(128, [bounds(r)], DEVICE).reshape((128,)*3)
    assert legal[0, 2, 2] == 1 - (5*7*4)/512
    assert legal[1, 3, 3] == 0
    assert torch.sum(1 - legal).item() == 16**3/8**3
    lp = logmass(torch.zeros(128**3), 128, [bounds(r)], DEVICE).exp().reshape(legal.shape)
    assert lp[1, 3, 3] == 0
    assert lp.double().sum().item() == pytest.approx(1, abs=3e-6)
    with pytest.raises(ValueError, match="overlapping"):
        add_box([bounds(r)], r)


def test_native_grid_metrics_match_the_reference_locator():
    from ablation_metrics import scores

    r = reading((3, 17, 20), 16, 42)
    source = np.array([[880., 650., 491.]])
    target = coordinate_target(source)
    lp = logmass(torch.zeros(128**3), 128, [bounds(r)], DEVICE)
    sample = Example((r,), target, (0, 0), True, source)
    actual = archive_scores(lp, sample, 128)
    expected = scores({"direct": lp, "decomposed": lp}, {"target": target, "xyz": source},
                      torch.tensor(r.origin), torch.tensor(r.side))
    for here, there in (("ce", "direct_ce"), ("ce_gain", "direct_ce_gain"),
                        ("kl", "direct_kl"), ("dice90", "direct_dice90"),
                        ("student_mass128", "direct_mass_r128"), ("teacher_mass32", "teacher_mass_r32")):
        assert actual[here] == pytest.approx(expected[there], abs=3e-7)


def test_nearly_uniform_native_probability_is_stable():
    i = torch.arange(128**3, dtype=torch.float32)
    p = logmass(1e-4 * (i % 91), 128, [], DEVICE).exp()
    assert p.double().sum() == pytest.approx(1, abs=2e-6)


def test_tfno_formal_voxel_input_preserves_subcell_placement_before_projection():
    pytest.importorskip("neuralop")
    source = config(HERE/"TFNO"/"config.json", "TFNO")["model"]
    raw = config(HERE/"TFNO"/"voxel-input.json", "TFNO")["model"]
    assert raw == dict(source, bin_side=1)
    stripes = np.broadcast_to(np.arange(8, dtype=np.uint8) % 2, (8, 8, 8))
    readings = [Reading((0, 0, 0), np.array(x), np.array([0., 1.]))
                for x in (stripes, stripes.transpose(0, 2, 1))]
    p, q = (patch_grid(r, 8, 2, DEVICE) for r in readings)
    assert torch.equal(p.channels, q.channels)
    # Select voxel (x=1,y=0,z=0) of the raw scalar channel with the actual TFNO projector.
    model = model_from("TFNO", raw, DEVICE).eval()
    with torch.no_grad():
        model.measure.weight.zero_()
        model.measure.weight[0, 0, 1, 0, 0] = 1
        x, y = (model.encode_window(patch_grid(r, 8, 1, DEVICE))[1] for r in readings)
    assert x[2, 0] == 0.25 and y[2, 0] == 0


@pytest.mark.parametrize("architecture", ["PerceiverIO", "TFNO"])
def test_trainable_full_history_and_exact_checkpoint(architecture, tmp_path):
    if architecture == "TFNO":
        pytest.importorskip("neuralop")
    torch.set_num_threads(2)
    torch.manual_seed(61)
    cfg = config(HERE/architecture/"smoke.json", architecture)
    model = model_from(architecture, cfg["model"], DEVICE)
    assert all(not p.is_complex() for p in model.parameters())
    # Different window sizes and partially shared coarse cells without shared voxels.
    a, b = reading((3, 15, 38), 32, 42), reading((35, 15, 38), 64, 19)
    patches = [patch_grid(r, model.patch_side, model.bin_side, DEVICE) for r in (a, b)]
    logits = model([patches, patches[:1]])
    assert logits.shape == (2, model.grid**3)
    assert not torch.allclose(logits[0], logits[1])
    c, q = rebin(coordinate_target([[815.0, 706., 521.], [816., 706.1, 521.1]]), model.grid)
    lp = logmass(logits[0], model.grid, [bounds(a), bounds(b)], DEVICE)
    loss = -(lp[c] * torch.as_tensor(q)).sum()
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert any(p.grad.count_nonzero() for p in model.parameters())
    path = tmp_path/"weights.pt"
    torch.save(model.state_dict(), path)
    reloaded = model_from(architecture, cfg["model"], DEVICE).eval()
    reloaded.load_state_dict(torch.load(path, weights_only=True))
    memory = ObservationMemory(reloaded, DEVICE)
    memory.add(a)
    early = memory.log_probability()
    memory.add(b)
    later = memory.log_probability()
    assert not torch.allclose(early, later)
    torch.testing.assert_close(later, lp, atol=2e-6, rtol=2e-6)
    if architecture == "TFNO":
        volume = reloaded.assemble(memory.encoded)
        assert float(volume[0].sum()) == (32**3 + 64**3)/reloaded.patch_side**3
        assert volume[2+reloaded.memory_channels].unique().tolist() == [0., 1.]
