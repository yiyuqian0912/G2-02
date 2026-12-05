"""The official 3D NeuralOperator TFNO over a measured world grid."""
import torch
from torch import nn
from torch.nn.functional import avg_pool3d
from torch.utils.checkpoint import checkpoint

from Baseline.observation import WORLD, centres


def _remove_library_metadata(module, state, prefix, local_metadata):
    # NeuralOperator 2.0 adds an unprefixed metadata KEY when nested. PyTorch's
    # attribute-based state metadata stays intact. The runner stores the recipe.
    state.pop("_metadata", None)


def _read_early_checkpoint(module, state, prefix, local_metadata, strict, missing, unexpected, errors):
    state.pop("_metadata", None)


class CheckpointedBlocks(nn.Module):
    """Call the unmodified NeuralOperator block with activation recomputation."""
    def __init__(self, blocks):
        super().__init__()
        self.blocks = blocks

    def forward(self, x, layer, *, output_shape=None):
        if self.training and torch.is_grad_enabled():
            return checkpoint(self.blocks, x, layer, output_shape=output_shape, use_reentrant=False)
        return self.blocks(x, layer, output_shape=output_shape)


class Model(nn.Module):
    def __init__(self, *, grid, bin_side, hidden_channels, memory_channels, n_modes, n_layers, rank,
                 domain_padding, checkpoint_blocks):
        super().__init__()
        from neuralop.models import TFNO

        self.grid, self.bin_side = grid, bin_side
        self.patch_side = WORLD // grid
        if (not 0 < bin_side <= self.patch_side or self.patch_side % bin_side
                or len(n_modes) != 3 or not all(2 <= m <= grid for m in n_modes)):
            raise ValueError("incompatible TFNO grid, bins or spectral modes")
        self.memory_channels = memory_channels
        factor = self.patch_side // bin_side
        # Linearity and no bias make deposits additive, including at unaligned boundaries.
        self.measure = nn.Conv3d(5, memory_channels, factor, stride=factor, bias=False)
        self.operator = TFNO(n_modes=tuple(n_modes), in_channels=memory_channels + 6, out_channels=1,
                             hidden_channels=hidden_channels, n_layers=n_layers, rank=rank,
                             factorization="ComplexTucker", implementation="factorized", positional_embedding=None,
                             lifting_channel_ratio=1, projection_channel_ratio=1,
                             fno_block_precision="full", domain_padding=domain_padding or None)
        if checkpoint_blocks:
            self.operator.fno_blocks = CheckpointedBlocks(self.operator.fno_blocks)
        self.register_buffer("xyz", centres(grid).permute(3, 0, 1, 2).contiguous(), persistent=False)
        self.register_state_dict_post_hook(_remove_library_metadata)
        self.register_load_state_dict_pre_hook(_read_early_checkpoint)

    def encode_window(self, patch):
        """Return one XYZ deposit. The first channel counts observed volume."""
        x = patch.channels[None]
        coverage = avg_pool3d(x[:, 4:5], self.patch_side // self.bin_side)[0]
        data = torch.cat((coverage, coverage * (patch.window_side / WORLD), self.measure(x)[0]), dim=0)
        axes = [torch.arange(n, device=x.device) + o // self.patch_side
                for n, o in zip(data.shape[1:], patch.origin)]
        i, j, k = torch.meshgrid(*axes, indexing="ij")
        ids = (i * self.grid + j) * self.grid + k
        return ids.reshape(-1), data.flatten(1)

    def assemble(self, memory):
        ids = torch.cat([row[0] for row in memory])
        data = torch.cat([row[1] for row in memory], dim=1)
        volume = data.new_zeros((data.shape[0], self.grid**3)).index_add_(1, ids, data)
        volume = volume.reshape(-1, *(self.grid,) * 3)
        coverage = volume[:1]
        return torch.cat((volume, (coverage > 0).to(volume.dtype), self.xyz), dim=0)

    def decode_memory(self, histories):
        # Always evaluate the FFT and complex tensor contractions in float32.
        with torch.autocast(self.xyz.device.type, enabled=False):
            x = torch.stack([self.assemble(m) for m in histories]).float().contiguous()
            return self.operator(x)[:, 0].flatten(1)

    def forward(self, histories):
        return self.decode_memory([[self.encode_window(p) for p in patches] for patches in histories])
