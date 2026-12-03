"""Residual Decoupling Sampling: rise-seeded candidates plus a boundary check.

Methodology 3.3.1. Works on windows of any dimension and reads only the window
response and the observed obstacle mask: two free voxels are adjacent when they
share a face. Continuous obstacle geometry, source identities, source strengths
and per-source visibility are never inputs.

This does not replace ``layered_residual.trace_contribution``. The existing 2D
label caches are hash-locked to that single-seed rule and are not regenerated.
"""
import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(**kwargs):
        return lambda function: function


@njit(cache=True)
def _find(parent, a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


@njit(cache=True)
def _join_equal(free, value, shape):
    """Roots of the face-connected sets of free voxels with exactly equal values."""
    size = free.size
    parent = np.arange(size)
    stride = size
    for n in shape:                                  # C order
        block = stride
        stride = stride // n
        for start in range(0, size, block):
            for p in range(start, start + block - stride):
                q = p + stride
                if free[p] and free[q] and value[p] == value[q]:
                    a = _find(parent, p)
                    b = _find(parent, q)
                    if a != b:
                        parent[max(a, b)] = min(a, b)
    for p in range(size):
        parent[p] = _find(parent, p)
    return parent


@njit(cache=True)
def _contacts(label, shape):
    """Label pairs of adjacent free voxels in different sets, one row per voxel pair."""
    size = label.size
    count = 0
    stride = size
    for n in shape:
        block = stride
        stride = stride // n
        for start in range(0, size, block):
            for p in range(start, start + block - stride):
                a = label[p]
                b = label[p + stride]
                if a >= 0 and b >= 0 and a != b:
                    count += 1
    low = np.empty(count, np.int64)
    high = np.empty(count, np.int64)
    count = 0
    stride = size
    for n in shape:
        block = stride
        stride = stride // n
        for start in range(0, size, block):
            for p in range(start, start + block - stride):
                a = label[p]
                b = label[p + stride]
                if a >= 0 and b >= 0 and a != b:
                    low[count] = min(a, b)
                    high[count] = max(a, b)
                    count += 1
    return low, high


@njit(cache=True)
def _join_edges(n, left, right, same):
    parent = np.arange(n)
    for k in range(len(left)):
        if same[k]:
            a = _find(parent, left[k])
            b = _find(parent, right[k])
            if a != b:
                parent[max(a, b)] = min(a, b)
    for p in range(n):
        parent[p] = _find(parent, p)
    return parent


def _bins(values, tolerance):
    """Groups of values whose range is at most the tolerance (no transitive chaining)."""
    unique, inverse = np.unique(values, return_inverse=True)
    labels = np.zeros(len(unique), np.int64)
    label, first = 0, unique[0]
    for i, value in enumerate(unique):
        if value - first > tolerance:
            label, first = label + 1, value
        labels[i] = label
    return labels[inverse.reshape(-1)]


def _thin(values, tolerance):
    """Ascending representatives of candidate strengths closer than the tolerance."""
    kept = []
    for value in np.sort(values):
        if not kept or value - kept[-1] > tolerance:
            kept.append(float(value))
    return kept


class _Window:
    """Voxels grouped into atoms of exactly equal response, so residuals stay exact."""

    def __init__(self, response, obstacle):
        shape = np.array(response.shape, np.int64)
        free = np.ascontiguousarray(~obstacle).ravel()
        roots = _join_equal(free, np.ascontiguousarray(response).ravel(), shape)
        first, inverse = np.unique(roots[free], return_inverse=True)
        self.label = np.full(response.size, -1, np.int64)
        self.label[free] = inverse
        self.value = np.ascontiguousarray(response).ravel()[first].astype(np.float64)
        low, high = _contacts(self.label, shape)
        key, self.count = np.unique(low * len(first) + high, return_counts=True)
        self.low, self.high = key // max(1, len(first)), key % max(1, len(first))

    def voxels(self, atoms, shape):
        mask = np.zeros(self.label.size, bool)
        free = self.label >= 0
        mask[free] = atoms[self.label[free]]
        return mask.reshape(shape)


def _candidate_mask(level, source, target, a, tolerance):
    """Regions reachable from the seeds of a, except destinations of blocked transitions."""
    change = level[target] - level[source]
    blocked = (level[target] < a - tolerance) | ((change < -tolerance) & (np.abs(change + a) <= tolerance))
    present = np.abs(level - a) <= tolerance
    present[target[np.abs(change - a) <= tolerance]] = True
    front = present.copy()
    while front.any():
        reached = np.zeros(len(level), bool)
        reached[target[~blocked & front[source]]] = True
        front = reached & ~present
        present |= front
    exits = np.zeros(len(level), bool)
    exits[target[blocked & present[source]]] = True
    return present & ~exits


def _boundary_score(window, residual, inside, a, tolerance):
    """kappa as (pairs that drop by a, boundary pairs), counted in voxel pairs."""
    crossing = inside[window.low] != inside[window.high]
    drop = residual[window.low] - residual[window.high]
    drop = np.where(inside[window.low], drop, -drop)
    matches = crossing & (np.abs(drop - a) <= tolerance)
    return int(window.count[matches].sum()), int(window.count[crossing].sum())


def _next_layer(window, residual, tolerance):
    same = _bins(residual, tolerance)
    root = _join_edges(len(residual), window.low, window.high, same[window.low] == same[window.high])
    _, region = np.unique(root, return_inverse=True)
    level = np.full(region.max() + 1, np.inf)
    np.minimum.at(level, region, residual)
    left, right = region[window.low], region[window.high]
    pairs = np.unique(np.column_stack((left, right))[left != right], axis=0).reshape(-1, 2)
    source = np.concatenate((pairs[:, 0], pairs[:, 1]))
    target = np.concatenate((pairs[:, 1], pairs[:, 0]))
    difference = np.abs(level[pairs[:, 0]] - level[pairs[:, 1]])
    candidates = _thin(np.append(difference[difference > tolerance], level[level > tolerance].min()), tolerance)
    best = None
    for a in candidates:                             # ascending: ties keep the smallest strength
        keep = _candidate_mask(level, source, target, a, tolerance)
        if not keep.any():
            continue
        hit, total = _boundary_score(window, residual, keep[region], a, tolerance)
        hit, total = (hit, total) if total else (1, 1)
        if best is None or hit * best[1] > best[0] * total:
            best = hit, total, a, keep[region]
    return best, len(candidates)


def rds_decomposition(response, obstacle, *, tolerance=1e-9, max_layers=32):
    """Binary layers and strengths of one window response.

    Returns ``status`` ``complete``, ``skip`` (no free voxel, or no response) or
    ``incomplete``. Complete layers reconstruct the response within the tolerance
    on free voxels. They equal the effective layers only under the conditions of
    Appendix A: reconstruction alone does not identify them.
    """
    response = np.asarray(response, dtype=np.float64)
    obstacle = np.asarray(obstacle, dtype=bool)
    if (response.ndim < 1 or response.shape != obstacle.shape or not np.isfinite(response).all() or
            not np.isfinite(tolerance) or tolerance <= 0 or max_layers < 1 or
            np.any(response < -tolerance) or np.any(np.abs(response[obstacle]) > tolerance)):
        raise ValueError("invalid window observation")
    if obstacle.all():
        return {"status": "skip", "reason": "no_free_voxels"}
    if not np.any(response[~obstacle] > tolerance):
        return {"status": "skip", "reason": "all_dark"}
    window = _Window(response, obstacle)
    residual = window.value.copy()
    residual[np.abs(residual) <= tolerance] = 0.0
    atoms, strengths, scores, evaluated = [], [], [], []
    while residual.any():
        if len(atoms) == max_layers:
            return {"status": "incomplete", "reason": "layer_capacity_exceeded"}
        best, candidates = _next_layer(window, residual, tolerance)
        if best is None:
            return {"status": "incomplete", "reason": "no_nonempty_candidate"}
        hit, total, a, inside = best
        residual = residual - a * inside
        residual[np.abs(residual) <= tolerance] = 0.0
        if residual.min() < 0:
            return {"status": "incomplete", "reason": "negative_residual"}
        atoms.append(inside)
        strengths.append(a)
        scores.append(hit / total)
        evaluated.append(candidates)
    reconstructed = sum(a * inside for a, inside in zip(strengths, atoms))
    error = float(np.max(np.abs(window.value - reconstructed)))
    if error > tolerance * (1 + 1e-6) + 1e-14:
        raise ValueError("complete RDS layers do not reconstruct the response")
    return {"status": "complete",
            "masks": np.stack([window.voxels(inside, response.shape) for inside in atoms]),
            "intensities": np.asarray(strengths), "boundary_scores": np.asarray(scores),
            "candidates_per_layer": evaluated, "reconstruction_max_error": error,
            "candidate_renders": 0, "physical_single_source_checked": False}


def effective_layers(masks, obstacle):
    """Distinct nonempty visibility patterns on free voxels. Evaluation only: reads per-source truth."""
    result = []
    for mask in np.asarray(masks, dtype=bool) & ~np.asarray(obstacle, dtype=bool):
        if mask.any() and not any(np.array_equal(mask, other) for other in result):
            result.append(mask)
    return result


def same_layers(predicted, effective):
    """Whether two mask lists are equal as unordered sets."""
    return (len(predicted) == len(effective) and
            all(any(np.array_equal(mask, other) for other in effective) for mask in predicted) and
            all(any(np.array_equal(mask, other) for other in predicted) for mask in effective))
