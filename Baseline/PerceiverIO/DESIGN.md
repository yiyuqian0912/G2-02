# Perceiver IO for RIND3D

Each acquired window provides scalar response and SOLID in ZYX storage order, a world XYZ origin, and its side. World-aligned 16³ patches contain response mean, response second moment, SOLID fraction, observed free/free interface fraction, and measured volume fraction on a two-voxel subgrid. All measured voxels contribute. A trainable patch projection and Fourier encoding of patch centers give a variable-length set of tokens. Earlier acquisitions stay in the set, including windows with constant response.

The PyTorch implementation follows the three stages of Perceiver IO. Learned latents read input tokens by cross-attention, process them by latent self-attention, and write to coordinate queries by decoder cross-attention. It uses PyTorch scaled dot-product attention. The DeepMind reference uses JAX and Haiku. Senseiver informs the coordinate-query and variable observation design. Each query at a 32³ lattice cell decodes 4³ independent subcell logits, laid out on the actual 128³ XYZ lattice. This retains separate probabilities for all output cells at a bounded attention cost. The training path uses the full output normalization.

| Tensor | Formal shape and order |
| --- | --- |
| Measured descriptors per window | `[5, X/2, Y/2, Z/2]` on its world-padded box |
| Memory for one scene history | `[T, 256]` where `T` counts the measured patches |
| Latents | `[B, 256, 256]` after the cross-attention read |
| Spatial logits | `[B, 32³, 4³]` before rearranging the subcells into `[B, 128³]` |

Token positions include absolute patch center, relative position in the window and window side. The subcell head gives each offset a separate set of parameters. The outer adapter applies public source support to logits before normalization.

See [Perceiver IO](https://arxiv.org/abs/2107.14795), [DeepMind reference](https://github.com/google-deepmind/deepmind-research/tree/master/perceiver) and [Senseiver](https://github.com/OrchardLANL/Senseiver).
