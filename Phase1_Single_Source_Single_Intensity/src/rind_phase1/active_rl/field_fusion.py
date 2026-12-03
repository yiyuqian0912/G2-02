"""Cross-window fusion and association of location fields (methodology 3.5.1).

Fields are probability maps over one candidate grid, as rows ``[..., candidates]``.
Nothing here depends on the spatial dimension, and no function reads a true source,
a source count or hidden geometry.
"""
import torch


def inside_box(candidates, origin, size):
    """Candidates in the closed window box. A window gives no evidence about them."""
    origin = torch.as_tensor(origin, device=candidates.device, dtype=candidates.dtype)
    size = torch.as_tensor(size, device=candidates.device, dtype=candidates.dtype)
    return ((candidates >= origin) & (candidates <= origin + size)).all(-1)


def relative_log(log_field, inside=None):
    """log(P / max P), with log 1 (neutral) inside the window's own box."""
    value = log_field - log_field.amax(-1, keepdim=True)
    return value if inside is None else value.masked_fill(inside, 0.)


def consistency(fields, others):
    """c(P, P') = max_s min(P / max P, P' / max P') for every pair of rows."""
    a = fields / fields.amax(-1, keepdim=True)
    b = others / others.amax(-1, keepdim=True)
    if not len(a) or not len(b):
        return a.new_zeros((len(a), len(b)))
    return torch.stack([torch.minimum(row, b).amax(-1) for row in a])


def summary_map(fields):
    """Normalized pointwise maximum over hypothesis and ambiguous fields."""
    out = fields.amax(0)
    return out / out.sum()


class PeakMinimum:
    """Pointwise minimum of peak-normalized window fields for one source.

    The log minimum starts at zero, so a candidate that lies in every informative
    box, or a source without informative windows, keeps the value one.
    """

    def __init__(self, count, *, device=None, dtype=torch.float32):
        self.minimum = torch.zeros(count, device=device, dtype=dtype)
        self.windows = 0

    def add(self, log_field, inside=None):
        if log_field.shape != self.minimum.shape:
            raise ValueError('single-window candidate grid mismatch')
        self.minimum = torch.minimum(self.minimum, relative_log(log_field, inside))
        self.windows += 1

    @property
    def peak(self):
        """Largest value before normalization. Below beta it flags a fusion conflict."""
        return float(self.minimum.max().exp())

    def probability(self):
        # A field may have hard zeros. Without any common support there is no
        # distribution to return, and a uniform fallback would hide the conflict.
        if not bool(torch.isfinite(self.minimum).any()):
            return None
        return self.minimum.softmax(0)


class HypothesisTracks:
    """Source hypotheses of a multi-source episode, associated by consistency.

    A layer joins a hypothesis only if they are compatible and neither is compatible
    with another hypothesis or another layer of the window. A layer compatible with
    no hypothesis starts one. Every other layer is ambiguous: it stays a separate
    field and enters no minimum, so it cannot suppress a hypothesis.
    """

    def __init__(self, threshold):
        if not 0 < threshold <= 1:
            raise ValueError('consistency threshold must lie in (0,1]')
        self.threshold = float(threshold)
        self.hypotheses, self.events, self.ambiguous = [], [], []

    def probabilities(self):
        return torch.stack([h.probability() for h in self.hypotheses]) if self.hypotheses else None

    def conflicts(self):
        return [h.peak < self.threshold for h in self.hypotheses]

    @torch.no_grad()
    def update(self, fields, informative=None, inside=None):
        """Associate the layer fields of one new window."""
        if fields.ndim != 2 or not torch.isfinite(fields).all() or (fields < 0).any():
            raise ValueError('Invalid fields')
        if not torch.allclose(fields.sum(1), torch.ones(len(fields), device=fields.device, dtype=fields.dtype), atol=1e-6, rtol=0):
            raise ValueError('Each window field must sum to one')
        keep = (torch.ones(len(fields), device=fields.device, dtype=torch.bool) if informative is None else
                torch.as_tensor(informative, device=fields.device, dtype=torch.bool))
        if keep.shape != (len(fields),):
            raise ValueError('Misaligned informativeness flags')
        # A constant layer has no location field: neutral evidence, not a uniform veto.
        events = [dict(layer=i, event='constant_layer_neutral') for i in (~keep).nonzero().flatten().tolist()]
        indices, fields = keep.nonzero().flatten().tolist(), fields[keep]
        previous = self.probabilities()
        scores = consistency(fields, previous) if previous is not None else fields.new_zeros((len(fields), 0))
        compatible = scores >= self.threshold
        for row, layer in enumerate(indices):
            matches = compatible[row].nonzero().flatten().tolist()
            best = float(scores[row].max()) if scores.shape[1] else None
            if not matches:
                track = PeakMinimum(fields.shape[1], device=fields.device, dtype=fields.dtype)
                track.add(fields[row].log(), inside)
                self.hypotheses.append(track)
                events.append(dict(layer=layer, event='birth', track=len(self.hypotheses) - 1, consistency=best))
                continue
            column = matches[0]
            if len(matches) == 1 and int(compatible[:, column].sum()) == 1:
                # The box exclusion can only raise values, so compatible fields keep support.
                self.hypotheses[column].add(fields[row].log(), inside)
                events.append(dict(layer=layer, event='matched_peak_minimum', track=column, consistency=best))
            else:
                self.ambiguous.append(fields[row])
                events.append(dict(layer=layer, event='ambiguous_no_veto', consistency=best))
        self.events.extend(events)
        return events

    def combined(self, count, device):
        p = self.probabilities()
        parts = ([] if p is None else list(p)) + self.ambiguous
        if not parts:
            return torch.full((count,), 1 / count, device=device, dtype=torch.float64)
        return summary_map(torch.stack(parts))
