"""Joint strength refit with fixed masks (methodology 3.3.2).

    minimize ||y - sum_j a_j M_j||^2   subject to   a >= 0,  sum_j a_j M_j <= y

Voxels with the same mask pattern share one row, so the problem has one variable
per layer and one constraint per pattern. It is solved as a least-distance problem
by nonnegative least squares. The earlier ``conserved_strengths`` rescales an
unconstrained fit instead, which is feasible but generally not the minimizer.
"""
import numpy as np
import torch


def nonnegative_least_squares(matrix, target):
    """Lawson-Hanson active set."""
    count = matrix.shape[1]
    x, free = np.zeros(count), np.zeros(count, bool)
    floor = 10 * np.finfo(np.float64).eps * max(matrix.shape) * max(1., float(np.abs(matrix).max(initial=0)))
    for _ in range(10 * count + 10):
        gradient = matrix.T @ (target - matrix @ x)
        if free.all() or gradient[~free].max() <= floor:
            return x
        free[np.flatnonzero(~free)[gradient[~free].argmax()]] = True
        while True:
            trial = np.zeros(count)
            trial[free] = np.linalg.lstsq(matrix[:, free], target, rcond=None)[0]
            bad = free & (trial <= 0)
            if not bad.any():
                x = trial
                break
            x = x + (x[bad] / (x[bad] - trial[bad])).min() * (trial - x)
            free &= x > floor
            x[~free] = 0
            if not free.any():
                break
    return x


def solve(patterns, weight, mean, ceiling):
    """Strengths from distinct mask patterns, voxel counts, mean and minimum responses."""
    root = np.sqrt(weight / weight.sum())
    unconstrained = np.linalg.lstsq(patterns * root[:, None], mean * root, rcond=None)[0]
    scale = max(float(mean.max()), np.finfo(np.float64).tiny)
    slack = 64 * np.finfo(np.float64).eps * scale
    if unconstrained.min() >= 0 and np.all(patterns @ unconstrained <= ceiling + slack):
        return unconstrained                         # feasible, hence optimal
    n = patterns.shape[1]
    hessian = patterns.T @ (patterns * root[:, None] ** 2)
    # Linearly dependent masks leave strengths undetermined. A negligible ridge selects one solution.
    factor = np.linalg.cholesky(hessian + 1e-13 * np.trace(hessian) * np.eye(n))
    inverse = np.linalg.inv(factor)
    center = inverse @ (patterns.T @ (mean / scale * root ** 2))
    bounds = np.vstack((np.eye(n), -patterns))
    lower = np.concatenate((np.zeros(n), -ceiling / scale))
    distance = bounds @ inverse.T
    needed = lower - distance @ center
    rows = np.vstack((distance.T, needed))
    unit = np.zeros(n + 1)
    unit[-1] = 1
    dual = nonnegative_least_squares(rows, unit)
    gap = unit - rows @ dual
    if gap[-1] <= 0:                                 # a = 0 is always feasible, so only roundoff can land here
        return np.zeros(n)
    return scale * (inverse.T @ (center - gap[:n] / gap[-1]))


@torch.no_grad()
def constrained_strengths(masks, active, response, tolerance, provisional=None):
    """Same contract as ``conserved_strengths``; no mask, count or observation is changed."""
    y = response.double().flatten(1).cpu().numpy()
    m = (masks & active[:, :, None, None]).flatten(2).cpu().numpy()
    on = active.cpu().numpy()
    fit, residual = np.zeros(on.shape), y.copy()
    for b in range(len(y)):
        layers = np.flatnonzero(on[b] & m[b].any(1))
        if not len(layers):
            continue
        covered = m[b][layers].any(0)
        patterns, inverse = np.unique(m[b][layers][:, covered].T, axis=0, return_inverse=True)
        inverse, values = inverse.reshape(-1), y[b][covered]
        weight = np.bincount(inverse).astype(np.float64)
        ceiling = np.full(len(patterns), np.inf)
        np.minimum.at(ceiling, inverse, values)
        a = np.maximum(solve(patterns.astype(np.float64), weight, np.bincount(inverse, values) / weight, ceiling), 0)
        # Roundoff only: the stored strengths must never exceed the measured response.
        total = patterns @ a
        factor = min(1., float(np.min(np.where(total > 0, ceiling / np.maximum(total, np.finfo(np.float64).tiny), 1.))))
        if factor < 1:
            a = a * factor * (1 - 4 * len(layers) * np.finfo(np.float64).eps)
        fit[b, layers] = a
        residual[b][covered] = values - (patterns @ a)[inverse]
    fit = torch.as_tensor(fit, device=response.device)
    residual = torch.as_tensor(residual, device=response.device)
    nonempty = (masks & active[:, :, None, None]).flatten(2).any(2)
    accepted = ((residual.amax(1) <= tolerance) & (residual.amin(1) >= 0) &
                ((fit > 0) | ~active).all(1) & (nonempty | ~active).all(1))
    return fit, residual.reshape(response.shape), accepted
