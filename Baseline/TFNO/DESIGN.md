# TFNO for RIND3D

Measurements are deposited by their exact voxel indices into world-aligned subcells. The input records scalar response first and second moments, SOLID, free/free response interfaces, and measured volume. A learned linear patch projection deposits each observation into a 128³ XYZ memory. Disjoint acquisitions add even when they occupy the same output cell; coverage is measured as a fraction of the cell. An explicit coverage channel and a binary observation mask distinguish unknown locations from measured zero response.

The backbone is the official `neuralop.models.TFNO` with three spectral axes and Tucker-factorized weights. The input is the accumulated grid concatenated with cell-centered XYZ coordinates. The operator emits one logit per original 128³ cell. The mode budget follows the scale used by The Well's TFNO configuration. RecFNO motivates the mask encoding for sparse observations.

| Tensor | Formal shape and order |
| --- | --- |
| Measured descriptors per window | `[5, X/b, Y/b, Z/b]` on its world-padded box, with `b=1` for native-voxel input and `b=2` for the pooled control |
| Stored sparse deposit | `[22, M]` plus `M` integer XYZ cell indices |
| Operator input | `[B, 26, 128, 128, 128]`, including coverage, observed mask and absolute coordinates |
| Global logits | `[B, 128³]` in XYZ order |

The learned projection is linear without a bias, so two disjoint fragments in the same global cell add without losing measured coverage. The pooled control averages descriptors over each 2³ bin. The native-voxel configuration lets the projection distinguish placements within those bins and adds 44,800 trainable weights. Both project an 8³ physical block into 20 channels. The FFT and logits use FP32. The exponential normalizer accumulates in FP64.

See [FNO](https://arxiv.org/abs/2010.08895), [TFNO](https://arxiv.org/abs/2310.00120), [NeuralOperator](https://github.com/neuraloperator/neuraloperator), [The Well configuration](https://github.com/PolymathicAI/the_well/blob/master/the_well/benchmark/configs/model/tfno.yaml) and [RecFNO](https://arxiv.org/abs/2302.09808).
