"""Render the image panels of the RIND architecture figure from authentic arrays.

Every panel is drawn from the exported .npy arrays of frozen validation
scene 3017 / view 12 (see ../architecture_sample_scene3017_view12/README.md).
No values are edited: arrays are only colour-mapped and enlarged by integer
nearest-pixel replication. Display conventions follow that export's metadata:

* responses  : magma, vmin=0, vmax=max response; obstacles blue-gray
* masks      : black (0) / white (1); obstacles blue-gray
* probability: viridis on log1p(999 p / vmax) / log(1000), with one shared
               vmax across every probability panel (teacher and student);
               unqueried candidate cells (inside the observed window) gray

Usage:  python3 render_panels.py            (writes ./panels/*.png)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.image
import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "architecture_sample_scene3017_view12"
OUT = HERE / "panels"
OUT.mkdir(exist_ok=True)

meta = json.loads((SRC / "metadata.json").read_text())
vis = meta["visualization"]

OBSTACLE_RGB = np.array(vis["binary_mask_colors"]["invalid_obstacle_rgb"]) / 255.0
UNQUERIED_RGB = np.array([0.80, 0.80, 0.80])
TARGET_PX = 512  # every panel is replicated to 512 x 512 px

obstacle = np.load(SRC / "local_obstacle_mask.npy")          # (128,128) [y,x]
query = np.load(SRC / "candidate_query_mask.npy")             # (64,64)


def save(rgb: np.ndarray, name: str) -> None:
    k = TARGET_PX // rgb.shape[0]
    assert k * rgb.shape[0] == TARGET_PX
    big = np.repeat(np.repeat(rgb, k, axis=0), k, axis=1)
    matplotlib.image.imsave(OUT / f"{name}.png", np.clip(big, 0, 1))


def response(arr: np.ndarray) -> np.ndarray:
    cmap = matplotlib.colormaps[vis["response_colormap"]]
    rgb = cmap(np.clip(arr / vis["response_vmax"], 0, 1))[..., :3]
    rgb[obstacle] = OBSTACLE_RGB
    return rgb


def mask(arr: np.ndarray) -> np.ndarray:
    rgb = np.repeat(arr.astype(float)[..., None], 3, axis=2)
    rgb[obstacle] = OBSTACLE_RGB
    return rgb


def prob(arr: np.ndarray) -> np.ndarray:
    vmax = vis["probability_shared_vmax"]
    v = np.log1p(999.0 * np.clip(arr, 0, None) / vmax) / np.log(1000.0)
    rgb = matplotlib.colormaps[vis["probability_colormap"]](np.clip(v, 0, 1))[..., :3]
    rgb[~query] = UNQUERIED_RGB
    return rgb


A = SRC / "A_decomposition_teacher"
B = SRC / "B_localization_teacher"
C = SRC / "C_student"

# Student (native prediction order, as exported)
save(response(np.load(C / "C1_student_input.npy")), "student_input")
for r in (1, 2, 3):
    save(mask(np.load(C / f"C2_student_mask_{r:02d}.npy")), f"student_mask_{r}")
    save(prob(np.load(C / f"C3_student_probability_{r:02d}.npy")), f"student_prob_{r}")
save(prob(np.load(C / "C4_aggregated_probability.npy")), "student_aggregated")

# Student extraction rollout: replay the model's own `peel` rule on its predicted
# masks in native order (a_t = min residual on M_t, M_t gated by y > 0). Verified to
# reach r_3 == 0 and to match the exported fitted strengths.
y_student = np.load(C / "C1_student_input.npy")
residual = y_student.copy()
save(response(residual), "stu_residual_0")
fitted = np.load(C / "C2_student_strengths.npy")
for t in (1, 2, 3):
    m_t = np.load(C / f"C2_student_mask_{t:02d}.npy") & (y_student > 0)
    a_t = residual[m_t].min()
    assert np.isclose(a_t, fitted[t - 1], atol=1e-6)
    residual = residual - a_t * m_t
    save(response(residual), f"stu_residual_{t}")
assert np.abs(residual[~obstacle]).max() < 1e-9

# Teacher I: residual decomposition
save(response(np.load(A / "A1_mixed_response.npy")), "teacher_mixed")
for r in (1, 2, 3):
    save(mask(np.load(A / f"A2_teacher_mask_{r:02d}.npy")), f"teacher_mask_{r}")

# Teacher I peeling sequence r_0 = y, r_t = r_{t-1} - a_t M*_t (teacher order).
# Exact arithmetic on the exported masks/strengths; verified that each a_t is
# the minimum positive residual and that r_3 == 0 on free pixels.
residual = np.load(A / "A1_mixed_response.npy").copy()
strengths = np.load(A / "A2_teacher_strengths.npy")
save(response(residual), "teacher_residual_0")
for t in range(len(strengths)):
    m = np.load(A / f"A2_teacher_mask_{t + 1:02d}.npy")
    assert np.isclose(residual[~obstacle][residual[~obstacle] > 1e-12].min(), strengths[t])
    residual = residual - strengths[t] * m
    save(response(residual), f"teacher_residual_{t + 1}")
assert np.abs(residual[~obstacle]).max() < 1e-9

# Teacher I illustration (panel b): separate example, scene 8501 / view 3
# (../teacher_peeling_scene8501_view3, K=4, R=4, no obstacles in the window).
# Same exact replay r_t = r_{t-1} - a_t M*_t; colour scale [0, max r_0] as in
# that export. Files: peel_residual_{0..4}.png, peel_mask_{1..4}.png
P = HERE.parent / "teacher_peeling_scene8501_view3"
p_resp = np.load(P / "original_response.npy")
p_obst = np.load(P / "obstacle.npy").astype(bool)
p_masks = np.load(P / "teacher_masks.npy").astype(bool)
p_strengths = np.load(P / "teacher_strengths.npy")
p_vmax = float(p_resp.max())


def peel_resp(arr: np.ndarray) -> np.ndarray:
    rgb = matplotlib.colormaps[vis["response_colormap"]](np.clip(arr / p_vmax, 0, 1))[..., :3]
    rgb[p_obst] = OBSTACLE_RGB
    return rgb


residual = p_resp.copy()
save(peel_resp(residual), "peel_residual_0")
for t, (a_t, m_t) in enumerate(zip(p_strengths, p_masks), start=1):
    free = residual[~p_obst]
    assert np.isclose(free[free > 1e-12].min(), a_t), "a_t must be the minimum positive residual"
    residual = residual - a_t * m_t
    save(peel_resp(residual), f"peel_residual_{t}")
    rgb = np.repeat(m_t.astype(float)[..., None], 3, axis=2)
    rgb[p_obst] = OBSTACLE_RGB
    save(rgb, f"peel_mask_{t}")
assert np.abs(residual[~p_obst]).max() < 1e-9

# Teacher II: physics inversion of a single unit-response layer
save(mask(np.load(B / "B1_single_layer_input.npy")), "teacher_unit_mask")
save(prob(np.load(B / "B2_teacher_probability_01.npy")), "teacher_prob")

# Colour-bar strips for the legend
ramp = np.linspace(0, 1, 256)[None, :].repeat(12, axis=0)
for name, cm in (("cbar_prob", vis["probability_colormap"]), ("cbar_resp", vis["response_colormap"])):
    matplotlib.image.imsave(OUT / f"{name}.png", matplotlib.colormaps[cm](ramp))

print("wrote", len(list(OUT.glob("*.png"))), "panels to", OUT)

# ---------------------------------------------------------------------------
# Active observation (separate single-source prototype): saved PPO test
# trajectory, scene 73469, frontier16 expand-only policy (see
# ../rind_architecture_assets/D_active_observation/D_active_trajectory.json).
# Arrays are decoded from the saved trajectory; nothing is re-run.
# ---------------------------------------------------------------------------
D = HERE.parent / "rind_architecture_assets" / "D_active_observation"
cov = np.load(D / "D_coverage_masks.npy").astype(bool)          # [K,64,64] tile occupancy
bel = np.load(D / "D_belief_history.npy")                        # [K,64,64] fused probability
tile_ids = np.load(D / "D_acquired_tile_ids.npy")
patches = np.load(D / "D_acquired_unit_response_patches.npy")    # unit binary visibility
assert np.array_equal(np.sort(np.flatnonzero(cov[-1])), np.sort(tile_ids))
SNAPS = (0, 12, 40, 90, 160, 255)
UNSEEN = np.array([0.74, 0.77, 0.82])
bel_vmax = float(bel[list(SNAPS)].max())
for j, k in enumerate(SNAPS):
    # window: observed unit responses inside acquired tiles, unseen elsewhere
    world = np.tile(UNSEEN, (1024, 1024, 1))
    for tid, patch in zip(tile_ids, patches):
        r, c = divmod(int(tid), 64)
        if cov[k, r, c]:
            world[r*16:(r+1)*16, c*16:(c+1)*16] = np.repeat(patch[..., None].astype(float), 3, axis=2)
    # zoom: square region holding the final window (tiles rows 25-63, cols 24-62)
    matplotlib.image.imsave(OUT / f"rl_window_{j}.png", world[400:1024, 384:1008])
    # fused belief on the candidate grid, window outline overlaid
    v = np.log1p(999.0 * bel[k] / bel_vmax) / np.log(1000.0)
    rgb = matplotlib.colormaps["viridis"](np.clip(v, 0, 1))[..., :3]
    big = np.repeat(np.repeat(rgb, 8, axis=0), 8, axis=1)
    m = np.repeat(np.repeat(cov[k], 8, axis=0), 8, axis=1)
    inner = m.copy()
    inner[1:, :] &= m[:-1, :]; inner[:-1, :] &= m[1:, :]
    inner[:, 1:] &= m[:, :-1]; inner[:, :-1] &= m[:, 1:]
    big[m & ~inner] = (1.0, 1.0, 1.0)
    matplotlib.image.imsave(OUT / f"rl_belief_{j}.png", big)
print("active-observation snapshots:", SNAPS)

# Full-scene geometry G of scene 3017 (teacher II input only): obstacles on white.
g = np.load(SRC / "scene_obstacle_mask.npy")[::2, ::2]           # 1024 -> 512
g_rgb = np.full(g.shape + (3,), 0.96)
g_rgb[g] = np.array([0.24, 0.31, 0.38])
matplotlib.image.imsave(OUT / "scene_geometry.png", g_rgb)
