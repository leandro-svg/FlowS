# Copyright (c) 2025-present, Leandro Di Bella.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Interpolation between x0 (prior) and x1 (data).

linear: x_t = (1 - t) * x0 + t * x1
cosine: x_t = cos(pi t / 2) * x0 + sin(pi t / 2) * x1
"""

import math
import torch

_HALF_PI = math.pi / 2.0


# Core coefficient functions

def alpha_beta(t, schedule='linear'):
    """Return (alpha, beta) such that x_t = alpha * x0 + beta * x1."""
    if schedule == 'linear':
        return 1.0 - t, t
    elif schedule == 'cosine':
        s = _HALF_PI * t
        return torch.cos(s), torch.sin(s)
    else:
        raise ValueError(f"Unknown path schedule: {schedule}")


# Interpolation

def interpolate(x0, x1, t, schedule='linear'):
    """Compute x_t along the path from x0 to x1."""
    a, b = alpha_beta(t, schedule)
    return a * x0 + b * x1


# Velocity

def vel_from_x1(x1_pred, xt, t, schedule='linear'):
    """Velocity implied by x_t and the predicted x1."""
    if schedule == 'linear':
        den = (1.0 - t).clamp_min(1e-6)
        return (x1_pred - xt) / den
    elif schedule == 'cosine':
        s = _HALF_PI * t
        cos_s = torch.cos(s).clamp_min(1e-6)
        sin_s = torch.sin(s)
        return (_HALF_PI / cos_s) * (x1_pred - sin_s * xt)
    else:
        raise ValueError(f"Unknown path schedule: {schedule}")


# Euler integration

def euler_step(xt, x1_pred, t, dt, schedule='linear'):
    """x_{t+dt} from x_t and the predicted x1. Equals x1 when t + dt = 1."""
    if schedule == 'linear':
        rem = (1.0 - t).clamp_min(1e-8)
        a = (dt / rem).clamp(max=1.0)
        return (1.0 - a) * xt + a * x1_pred
    elif schedule == 'cosine':
        r = _HALF_PI * t
        s = _HALF_PI * (t + dt)
        cos_r = torch.cos(r).clamp_min(1e-8)
        a = torch.cos(s) / cos_r
        b = torch.sin(s) - a * torch.sin(r)
        return a * xt + b * x1_pred
    else:
        raise ValueError(f"Unknown path schedule: {schedule}")

