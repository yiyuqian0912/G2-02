# Perceiver IO for RIND3D

Each acquired window provides scalar response and SOLID in ZYX storage order, a world XYZ origin, and its side. In `config.json`, world-aligned 16³ patches contain response mean, response second moment, SOLID fraction, observed free/free interface fraction, and measured volume fraction on a two-voxel subgrid. All measured voxels contribute. The two-voxel means can erase the spatial ordering of responses within a bin. A trainable patch projection and Fourier encoding of patch centers give a variable-length set of tokens. Earlier acquisitions stay in the set, including windows with constant response.

Learned latents read input tokens by cross-attention. Eight latent self-attention blocks process them, then spatial queries read the latents by decoder cross-attention. This PyTorch implementation uses scaled dot-product attention, separately parameterized latent blocks and a query residual in the decoder. DeepMind's Haiku implementation supports task-specific readouts and makes the decoder query residual configurable. Senseiver motivates the variable observations and coordinate-conditioned readout. In `config.json`, each of 32³ spatial queries produces 64 logits with separate output weights and a shared attention result. Normalization couples all 128³ output cells. [Perceiver IO](https://arxiv.org/abs/2107.14795) · [DeepMind implementation](https://github.com/google-deepmind/deepmind-research/blob/master/perceiver/perceiver.py) · [Senseiver](https://github.com/OrchardLANL/Senseiver)

| Tensor | Shape and order in `config.json` |
| --- | --- |
| Measured descriptors per window | `[5, X/2, Y/2, Z/2]` on its world-padded box |
| Memory for one scene history | `[T, 256]` where `T` counts the measured patches |
| Latents | `[B, 256, 256]` after the cross-attention read |
| Spatial logits | `[B, 32³, 4³]` before rearranging the subcells into `[B, 128³]` |

Token positions include absolute patch center, relative position in the window and window side. The subcell head gives each offset a separate set of parameters. The outer adapter applies public source support to logits before normalization.

The two additional formal presets expose the input and output adaptations separately. `voxel-input.json` presents all 8³ native voxel positions in each patch to the trained sensor projection, retaining the 32³ query lattice. `voxel-query.json` keeps that input and gives every 128³ posterior cell its own coordinate-conditioned attention query. Both use all measured voxels, the same 256 × 256 latent array, the same training recipe and the same full-grid loss. In both variants the learned patch encoder still compresses its input. Changing the input bin and patch sides together keeps the sensor weight shape identical. A checkpoint's complete model recipe is required to distinguish these representations.
