"""Upsample Guidance for variance-preserving epsilon predictors (Algorithm 1)."""
import math

import torch
import torch.nn.functional as F


def block_mean(x, scale):
    if any(size % scale for size in x.shape[-2:]):
        raise ValueError("Both spatial dimensions must be divisible by the scale.")
    return F.avg_pool2d(x, scale, stride=scale)


def scale_schedule(alpha_bar, scale):
    # Pooling an m by m block divides independent noise variance by m squared.
    log_snr = torch.log(alpha_bar / (1 - alpha_bar))
    target = log_snr + 2 * math.log(scale)
    tau = (target[:, None] - log_snr[None, :]).abs().argmin(dim=1)
    normalization = (alpha_bar + (1 - alpha_bar) / scale**2).rsqrt()
    return tau, normalization


def guided_epsilon(eps_high, eps_low, scale, theta):
    # The low-resolution model predicts unit-scale noise. Map it back to
    # block-mean noise units before correcting the coarse component.
    residual = eps_low / scale - block_mean(eps_high, scale)
    return eps_high + theta * F.interpolate(residual, scale_factor=scale, mode="nearest")
