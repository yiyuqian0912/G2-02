"""Independent decoder/attention checks and a local interface aliasing example."""
from math import sqrt

import numpy as np
import pytest
import torch

from Baseline.observation import Reading, patch_grid
from Baseline.PerceiverIO.model import Model


def explicit_attention(block, queries, context):
    def split(t):
        return t.reshape(*t.shape[:2], block.heads, -1).transpose(1, 2)

    q = split(block.queries(queries))
    k, v = [split(x) for x in block.context(context).chunk(2, dim=-1)]
    weights = ((q @ k.transpose(-1, -2)) / sqrt(q.shape[-1])).softmax(-1)
    y = queries + block.output((weights @ v).transpose(1, 2).flatten(2))
    return y + block.mlp(y)


@pytest.mark.parametrize("query_grid", [2, 4])
def test_perceiver_matches_explicit_dense_attention_and_xyz_gradients(query_grid):
    torch.manual_seed(83)
    m = Model(grid=4, bin_side=1, patch_side=2, width=16, latent_count=5,
              depth=2, heads=4, bands=2, query_grid=query_grid, query_chunk=3,
              checkpoint_decoder=True).double().train()
    a, b = [torch.randn(n, 16, dtype=torch.float64, requires_grad=True) for n in (11, 7)]
    actual = m.decode_memory([[a, b], [b]])

    # Explicit softmax(Q K^T / sqrt(d)) V, no fused attention or checkpoint.
    z = torch.cat([explicit_attention(m.read, m.latents, tokens[None])
                   for tokens in (torch.cat([a, b]), b)])
    for block in m.latent_blocks:
        z = explicit_attention(block, z, z)
    queries = m.query(m.positions)[None].expand(2, -1, -1)
    raw = m.head(explicit_attention(m.write, queries, z))
    # Direct XYZ index lookup checks which physical cell receives each offset.
    x, y, z = torch.cartesian_prod(*(torch.arange(4) for _ in range(3))).T
    stride = 4 // query_grid
    parent = ((x // stride * query_grid + y // stride) * query_grid + z // stride)
    offset = ((x % stride * stride + y % stride) * stride + z % stride)
    expected = raw[:, parent, offset]
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    direction = torch.randn_like(actual)
    inputs = [a, b, m.latents, *m.read.parameters(), *m.latent_blocks.parameters(),
              *m.query.parameters(), *m.write.parameters(), *m.head.parameters()]
    actual_grad = torch.autograd.grad(actual, inputs, direction)
    expected_grad = torch.autograd.grad(expected, inputs, direction)
    for g, reference in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(g, reference, atol=1e-9, rtol=1e-9)


def test_observation_pooling_can_erase_interface_orientation():
    # Synthetic all-free observations, alternating along world X or world Y.
    # Each measured voxel touches an interface in both cubes.
    stripes = np.broadcast_to(np.arange(64, dtype=np.uint8) % 2, (64, 64, 64))
    a, b = [Reading((0, 0, 0), s.copy(), np.array([0., 1.]))
            for s in (stripes, stripes.transpose(0, 2, 1))]
    assert np.count_nonzero(a.levels != b.levels) == 64**3 // 2
    pooled = [patch_grid(r, 16, 2, "cpu").channels for r in (a, b)]
    assert torch.equal(*pooled)
    native = [patch_grid(r, 8, 1, "cpu") for r in (a, b)]
    assert (native[0].channels[0] != native[1].channels[0]).sum().item() == 64**3 // 2
    torch.manual_seed(27)
    m = Model(grid=8, bin_side=1, patch_side=8, width=16, latent_count=9,
              depth=2, heads=4, bands=3, query_grid=8, query_chunk=64,
              checkpoint_decoder=True).eval()
    with torch.no_grad():
        logits = m([[native[0]], [native[1]]])
        assert not torch.allclose(*logits.unbind())
