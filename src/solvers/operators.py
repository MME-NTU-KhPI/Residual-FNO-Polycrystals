"""The stiffness as a Mandel 6 x 6 matrix: `c21_to_c6` builds it from the 21 upper-triangle components that the volumes store."""
import numpy as np
import torch


def c21_to_c6(C21):
    """(..., 21) -> (..., 6, 6) symmetric, the inverse of `microstructure.upper_triangle`; a numpy array or a torch tensor, and the result is the same kind."""
    i, j = np.triu_indices(6)
    if isinstance(C21, torch.Tensor):
        out = C21.new_zeros(C21.shape[:-1] + (6, 6))
        out[..., i, j] = C21
        out[..., j, i] = C21
        return out
    out = np.zeros(C21.shape[:-1] + (6, 6), dtype=C21.dtype)
    out[..., i, j] = C21
    out[..., j, i] = C21
    return out
