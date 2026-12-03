"""Export numerical and visual assets from an EXISTING saved RL trajectory.

This module does not run a policy or a locator. It decodes the native float32
arrays embedded by ``active_rl.trajectory_view.save_view`` in a frozen results
HTML page. The single-source prototype is deliberately kept separate from the
multisource architecture assets.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
from PIL import Image
from matplotlib import colormaps


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_TRACE = (
    PROJECT.parent / "results/single_source_rl_frontier16_minimum_full/figures/"
    "scene73469_b65536_ppo.html"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _image(path: Path, values: np.ndarray, *, cmap: str, vmax: float,
           unknown=(185, 199, 212), log: bool = False, side: int = 1200) -> None:
    """Only nearest-neighbour display enlargement; numerical data are untouched."""
    valid = np.isfinite(values)
    scaled = np.zeros(values.shape, dtype=np.float64)
    scaled[valid] = np.clip(values[valid] / vmax, 0, 1)
    if log:
        scaled[valid] = np.log1p(999 * scaled[valid]) / np.log(1000)
    rgb = np.round(colormaps[cmap](scaled)[..., :3] * 255).astype(np.uint8)
    rgb[~valid] = unknown
    Image.fromarray(rgb).resize((side, side), Image.Resampling.NEAREST).save(path, dpi=(600, 600))


def _coverage_svg(path: Path, coverage: np.ndarray, tile: int, world: int,
                  next_window: list[int] | None) -> None:
    """Editable acquired-area perimeter and actual next window; no labels."""
    segments = []
    n = coverage.shape[0]
    for r, c in np.argwhere(coverage):
        x, y = int(c * tile), int(r * tile)
        if r == 0 or not coverage[r - 1, c]:
            segments.append(f"M{x},{y}h{tile}")
        if r == n - 1 or not coverage[r + 1, c]:
            segments.append(f"M{x},{y + tile}h{tile}")
        if c == 0 or not coverage[r, c - 1]:
            segments.append(f"M{x},{y}v{tile}")
        if c == n - 1 or not coverage[r, c + 1]:
            segments.append(f"M{x + tile},{y}v{tile}")
    items = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {world} {world}">',
             '<g id="acquired-coverage" fill="none" stroke="#00B9CC" stroke-width="2">',
             '<path d="' + " ".join(segments) + '"/></g>']
    if next_window is not None:
        x, y, size = next_window
        items.append(f'<rect id="actual-next-observation" x="{x}" y="{y}" '
                     f'width="{size}" height="{size}" fill="none" stroke="#D64F87" '
                     'stroke-width="2"/>')
    items.append('</svg>')
    path.write_text("\n".join(items) + "\n")


def export_rl(output_dir: str | Path, *, trace_path: str | Path = DEFAULT_TRACE) -> dict:
    """Decode and export one actual saved single-source PPO test trajectory.

    Coverage history is saved on its native 64x64 TILE lattice (one uint8 per
    16x16 acquired tile), not silently downsampled native pixels. Repeat each
    axis 16 times to recover exact 1024x1024 coverage. The belief history is the
    untouched saved 64x64 candidate-probability mass field at each actual step.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    trace = Path(trace_path).resolve()
    html = trace.read_text()
    match = re.search(r'<script id="trajectory-data" type="application/json">(.*?)</script>',
                      html, re.S)
    if match is None:
        raise ValueError(f"No saved trajectory payload in {trace}")
    saved = json.loads(match.group(1))
    world, tile, grid = int(saved['world']), int(saved['tile']), int(saved['grid'])
    count = len(saved['history'])
    if world % tile or saved.get('editable'):
        raise ValueError('This exporter expects the saved additive frontier prototype')
    if saved.get('fusion') != 'minimum':
        raise ValueError('The selected saved trajectory does not use minimum fusion')
    belief = np.frombuffer(base64.b64decode(saved['fused']), dtype='<f4').reshape(count, grid, grid)
    raw = np.frombuffer(base64.b64decode(saved['raw']), dtype='<f4').reshape(count, grid, grid)
    patches = np.frombuffer(base64.b64decode(saved['patches']), dtype='u1').reshape(-1, tile, tile)
    if len(patches) != len(saved['tiles']):
        raise ValueError('Acquired patch inventory mismatch')
    for name, field in [('belief', belief), ('raw', raw)]:
        if not np.isfinite(field).all() or (field < 0).any():
            raise ValueError(f'Invalid saved {name} probabilities')
        if not np.allclose(field.sum((1, 2), dtype=np.float64), 1, atol=2e-6, rtol=0):
            raise ValueError(f'Saved {name} does not sum to one')
    n = world // tile
    coverage = np.zeros((count, n, n), np.uint8)
    cumulative = np.zeros((n, n), np.uint8)
    by_tile = {int(t): p for t, p in zip(saved['tiles'], patches)}
    for i, step in enumerate(saved['history']):
        if step.get('window') is not None:
            x, y, size = map(int, step['window'])
            if size != tile or x % tile or y % tile:
                raise ValueError('Non-native window in saved frontier trajectory')
            cumulative[y // tile, x // tile] = 1
        coverage[i] = cumulative
        if int(cumulative.sum()) * tile * tile != int(saved['curve'][i]['spent']):
            raise ValueError('Coverage and unique-pixel budget disagree')

    # Check the saved operation without modifying the recorded probabilities.
    running = np.full((grid, grid), np.inf, np.float64)
    informative = np.asarray(saved['informative'], dtype=bool)
    reproduction_error = 0.0
    for i in range(count):
        if informative[i]:
            running = np.minimum(running, raw[i])
        expected = (running / running.sum() if informative[:i + 1].any()
                    else np.full((grid, grid), 1 / (grid * grid)))
        reproduction_error = max(reproduction_error, float(abs(expected - belief[i]).max()))
    if reproduction_error > 2e-6:
        raise ValueError('Saved trajectory does not reproduce raw-field minimum fusion')

    np.save(out / 'D_belief_history.npy', belief)
    np.save(out / 'D_raw_probability_history.npy', raw)
    np.save(out / 'D_coverage_masks.npy', coverage)
    np.save(out / 'D_acquired_unit_response_patches.npy', patches)
    np.save(out / 'D_acquired_tile_ids.npy', np.asarray(saved['tiles'], np.int64))
    np.save(out / 'D_informative_flags.npy', informative)
    spacing = world / grid
    axis = (np.arange(grid) + .5) * spacing
    xx, yy = np.meshgrid(axis, axis)
    candidate_xy = np.column_stack((xx.ravel(), yy.ravel()))
    np.save(out / 'D_candidate_xy.npy', candidate_xy)

    probability_max = float(max(belief.max(), raw.max()))
    indices = [('00', 0), ('01', min(1, count - 1)), ('02', min(2, count - 1)), ('final', count - 1)]
    first_informative = next((i for i, value in enumerate(informative) if value), None)
    if first_informative is not None and first_informative not in [i for _, i in indices]:
        indices.append((f'{first_informative:03d}_first_informative', first_informative))
    if first_informative is not None and first_informative + 1 < count:
        following = first_informative + 1
        if following not in [i for _, i in indices]:
            indices.append((f'{following:03d}_after_first_informative', following))

    snapshots = []
    for label, i in indices:
        prefix = f'D_active_step_{label}'
        _image(out / (prefix + '.png'), belief[i], cmap='viridis', vmax=probability_max)
        _image(out / (prefix + '_log.png'), belief[i], cmap='viridis', vmax=probability_max, log=True)
        observed = np.full((world, world), np.nan, np.float32)
        for row, col in np.argwhere(coverage[i]):
            tile_id = int(row * n + col)
            observed[row * tile:(row + 1) * tile, col * tile:(col + 1) * tile] = by_tile[tile_id]
        np.save(out / (prefix + '_observed_response.npy'), observed)
        _image(out / (prefix + '_observed_response.png'), observed, cmap='magma', vmax=1)
        next_window = saved['history'][i + 1].get('window') if i + 1 < count else None
        _coverage_svg(out / (prefix + '_coverage.svg'), coverage[i], tile, world, next_window)
        snapshots.append(dict(label=label, actual_history_index=i,
                              current_window=saved['history'][i].get('window'),
                              actual_next_window=next_window,
                              informative=bool(informative[i]),
                              metrics=saved['curve'][i]))

    run = trace.parent.parent
    protocol_path = run / 'protocol.json'
    protocol = json.loads(protocol_path.read_text())
    metrics_path = run / 'evaluation/metrics.json'
    metrics = json.loads(metrics_path.read_text())
    row_path = trace.with_suffix('.json')
    row = json.loads(row_path.read_text())
    split = [key for key, ids in protocol.get('scene_splits', {}).items() if saved['scene'] in ids]
    metadata = dict(
        status='exported_saved_single_source_prototype',
        separate_from_multisource_A_B_C=True,
        scene_id=saved['scene'], physical_source_count=1,
        dataset_root_recorded=protocol.get('data_root'),
        dataset_manifest_sha256=protocol.get('data_manifest_sha256'),
        split=split, world_size=[world, world], native_tile_size=tile,
        candidate_grid_shape=[grid, grid], candidate_spacing=spacing,
        candidate_coordinates='(x,y)=(spacing*(column+0.5),spacing*(row+0.5)); row-major; y increases down',
        seed=protocol['config'].get('seed'), algorithm='PPO, saved frontier16 prototype',
        policy_checkpoint=metrics.get('policy_checkpoint'),
        phase1_checkpoint=dict(path=protocol.get('source_checkpoint'),
                               sha256=protocol.get('source_sha256'), epoch=protocol.get('source_epoch')),
        source_position_for_evaluation_only=saved['source'],
        original_source_files=[dict(path=str(path), sha256=_sha256(path))
                               for path in [trace, row_path, protocol_path, metrics_path]],
        selection='One of three pre-existing saved test illustrations. Scene73469 selected after inspecting outcomes for an interpretable example; not representative performance evidence.',
        observation_budget_unit='Unique acquired native pixels, initial observation included',
        budget=row['budget'], steps=count, history=saved['history'], curve=saved['curve'],
        tile_ids=saved['tiles'], informative=informative.tolist(), snapshots=snapshots,
        fusion='P_i(s)=min_{j<=i, informative_j} p_j(s) / sum_u min_{j<=i, informative_j} p_j(u); uniform if no informative tile',
        normalization='Discrete candidate probability mass, not probability density or exact Bayesian posterior',
        probability_sums_min_max=[float(belief.sum((1, 2), dtype=np.float64).min()),
                                  float(belief.sum((1, 2), dtype=np.float64).max())],
        raw_minimum_reproduction_max_abs_error=reproduction_error,
        coverage_array=dict(shape=list(coverage.shape), dtype='uint8',
                            meaning='Exact cumulative acquired tile occupancy; each lattice cell is a native16x16 pixel block; repeat each spatial axis16 times for exact1024x1024 coverage'),
        image_format=dict(pixels=[1200, 1200], dpi=600, resampling='nearest, no smoothing',
                          probability_cmap='viridis', probability_vmin=0, probability_vmax=probability_max,
                          log_display_transform='log1p(999*p/vmax)/log(1000); *_log.png only; arrays unchanged',
                          response_cmap='magma', response_vmin=0, response_vmax=1,
                          unknown_rgb=[185, 199, 212],
                          overlay_svg='Cyan acquired coverage perimeter; pink actual next observed tile; separate editable vector asset'),
        response_representation='Saved acquired unit binary visibility responses passed to frozenPhase1; original physical intensity not available in saved HTML',
        limitations=['Single-source prototype, not a validated multisource RL loop',
                     'Steps0,1,2 are genuinely uninformative and have uniformbelief; informative later steps are additional assets, never relabeled',
                     'Obstacle mask unavailable in embedded trajectory; zero response can include blocked pixels, not inferred to be free space',
                     'Selected example still has substantial final localization error; no claim of source convergence',
                     'Checkpoint paths/hashes are recorded provenance; exporting saved arrays does not require checkpoint binaries'],
        final_metrics=saved['curve'][-1],
    )
    _write_json(out / 'D_active_trajectory.json', metadata)
    return metadata


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trace', type=Path, default=DEFAULT_TRACE)
    args = parser.parse_args()
    result = export_rl(args.output, trace_path=args.trace)
    print(json.dumps({key: result[key] for key in ('status', 'scene_id', 'steps', 'final_metrics')}, indent=2))
