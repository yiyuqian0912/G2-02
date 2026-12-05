"""Perceiver IO with variable observed tokens and a spatial query decoder."""
from math import pi

import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention
from torch.utils.checkpoint import checkpoint

from Baseline.observation import WORLD, centres


def fourier(xyz, bands):
    frequency = 2 * pi * 2 ** torch.arange(bands, device=xyz.device, dtype=xyz.dtype)
    phase = xyz[..., None] * frequency
    return torch.cat((xyz, phase.sin().flatten(-2), phase.cos().flatten(-2)), dim=-1)


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.queries = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))
        self.context = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width))
        self.output = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width),
                                 nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, queries, context):
        def heads(x):
            return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        q = heads(self.queries(queries))
        k, v = (heads(x.contiguous()) for x in self.context(context).chunk(2, dim=-1))
        y = scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
        y = queries + self.output(y)
        return y + self.mlp(y)


class Model(nn.Module):
    def __init__(self, *, grid, bin_side, patch_side, width, latent_count, depth, heads, bands,
                 query_grid, query_chunk, checkpoint_decoder):
        super().__init__()
        if (min(grid, bin_side, patch_side, width, latent_count, depth, heads, bands, query_grid, query_chunk) < 1
                or WORLD % patch_side or patch_side % bin_side or grid % query_grid or width % heads):
            raise ValueError("incompatible Perceiver IO dimensions")
        self.grid, self.bin_side, self.patch_side = grid, bin_side, patch_side
        self.query_grid, self.query_chunk, self.bands = query_grid, query_chunk, bands
        self.checkpoint_decoder = checkpoint_decoder
        factor = patch_side // bin_side
        self.sensor = nn.Conv3d(5, width, factor, stride=factor)
        pos_features = 3 * (1 + 2 * bands)
        self.input_position = nn.Linear(pos_features + 4, width)
        self.latents = nn.Parameter(torch.randn(1, latent_count, width) * 0.02)
        self.read = Attention(width, heads)
        self.latent_blocks = nn.ModuleList(Attention(width, heads) for _ in range(depth))
        self.query = nn.Linear(pos_features, width)
        self.write = Attention(width, heads)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, (grid // query_grid)**3))
        self.register_buffer("positions", fourier(centres(query_grid).reshape(-1, 3), bands), persistent=False)

    def encode_window(self, patch):
        """Return a compact token memory contribution for one measured window."""
        content = self.sensor(patch.channels[None])[0]
        axes = [(torch.arange(n, device=content.device) + 0.5) * self.patch_side + o
                for n, o in zip(content.shape[1:], patch.origin)]
        xyz = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
        origin = xyz.new_tensor(patch.window_origin)
        relative = (xyz - origin) / patch.window_side
        side = xyz.new_full((len(xyz), 1), patch.window_side / WORLD)
        position = torch.cat((fourier(xyz / WORLD, self.bands), relative, side), dim=-1)
        return content.flatten(1).T + self.input_position(position)

    def decode_chunk(self, positions, latent):
        queries = self.query(positions)[None].expand(latent.shape[0], -1, -1)
        return self.head(self.write(queries, latent))

    def decode_memory(self, histories):
        # Ragged token histories need no padding and no attention mask.
        latent = torch.cat([self.read(self.latents, torch.cat(tokens)[None]) for tokens in histories])
        for block in self.latent_blocks:
            latent = block(latent, latent)
        chunks = []
        for p in self.positions.split(self.query_chunk):
            if self.training and self.checkpoint_decoder:
                chunks.append(checkpoint(self.decode_chunk, p, latent, use_reentrant=False))
            else:
                chunks.append(self.decode_chunk(p, latent))
        q, k = self.query_grid, self.grid // self.query_grid
        subcells = torch.cat(chunks, dim=1).reshape(-1, q, q, q, k, k, k)
        return subcells.permute(0, 1, 4, 2, 5, 3, 6).reshape(len(histories), self.grid**3)

    def forward(self, histories):
        return self.decode_memory([[self.encode_window(p) for p in patches] for patches in histories])
