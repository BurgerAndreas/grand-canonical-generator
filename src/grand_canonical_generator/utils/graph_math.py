"""Point-cloud alignment helpers."""

import torch


def rigid_alignment(x_0, x_1, pre_centered=False):
    """Align two point clouds with the Kabsch algorithm."""
    d = x_0.shape[1]
    assert x_0.shape == x_1.shape, "x_0 and x_1 must have the same shape"

    if pre_centered:
        x_0_mean = torch.zeros(1, d, device=x_0.device, dtype=x_0.dtype)
        x_1_mean = torch.zeros(1, d, device=x_1.device, dtype=x_1.dtype)
        x_0_c = x_0
        x_1_c = x_1
    else:
        x_0_mean = x_0.mean(dim=0, keepdim=True)
        x_1_mean = x_1.mean(dim=0, keepdim=True)
        x_0_c = x_0 - x_0_mean
        x_1_c = x_1 - x_1_mean

    covariance = x_0_c.T.mm(x_1_c)
    u, _, v = torch.svd(covariance)
    rotation = v.mm(u.T)
    if pre_centered:
        translation = torch.zeros(1, d, device=x_0.device, dtype=x_0.dtype)
    else:
        translation = x_1_mean - rotation.mm(x_0_mean.T).T

    return rotation, translation
