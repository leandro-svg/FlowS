# Copyright (c) 2025-present, Leandro Di Bella.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Choose the output trajectories by how much predicted probability they cover.

Endpoints are sampled from the predicted mixture at 3, 5 and 8 s. Trajectories are picked one at a
time: each pick covers the most samples that no earlier pick covers, and that share is its score.
A sample is covered when it lies inside the WOMD miss window around the trajectory.

The idea follows TraDiE (arXiv:2607.01133). Here the outputs are always trajectories of the model.
"""

import torch

STEPS = (29, 49, 79)               # 3, 5 and 8 s at 10 Hz
LONGITUDINAL = (2.0, 3.6, 6.0)     # half length of the miss window (m)
LATERAL = (1.0, 1.8, 3.0)          # half width (m)
MAX_ELEMENTS = 2 ** 26             # limits memory: agents x candidates x samples per chunk


def select_by_coverage(trajs, log_probs, gaussians, speed, num_out=6, num_samples=2048):
    """
    trajs      [B, K, 80, 2]  candidates in the agent frame
    log_probs  [B, K]         candidate log-probabilities, up to a constant
    gaussians  [B, K, 3, 3]   log sigma_x, log sigma_y, rho at 3, 5 and 8 s
    speed      [B]            current speed (m/s), sets the size of the miss window
    returns    indices [B, num_out] and scores [B, num_out]
    """
    generator = torch.Generator(trajs.device).manual_seed(0)
    chunk = max(1, MAX_ELEMENTS // (log_probs.shape[1] * num_samples))
    out = [
        _select(*parts, num_out, num_samples, generator)
        for parts in zip(*(x.float().split(chunk) for x in (trajs, log_probs, gaussians, speed)))
    ]
    indices, scores = zip(*out)
    return torch.cat(indices), torch.cat(scores)


def _select(trajs, log_probs, gaussians, speed, num_out, num_samples, generator):
    B, K = log_probs.shape
    device = trajs.device
    batch = torch.arange(B, device=device)
    scale = (0.5 + 0.5 * (speed - 1.4) / (11.0 - 1.4)).clamp(0.5, 1.0)[:, None, None]

    mode = torch.multinomial(log_probs.softmax(-1), num_samples, replacement=True, generator=generator)
    noise = torch.randn(B, num_samples, 2, device=device, generator=generator)
    sigma = gaussians[..., :2].clamp(-1.609, 5.0).exp()
    rho = gaussians[..., 2].clamp(-0.5, 0.5)

    covered = []
    for h, t in enumerate(STEPS):
        point = trajs[:, :, t]
        centre = point[batch[:, None], mode]
        s = sigma[batch[:, None], mode, h]
        r = rho[batch[:, None], mode, h]
        sample = centre + torch.stack([
            s[..., 0] * noise[..., 0],
            s[..., 1] * (r * noise[..., 0] + (1 - r ** 2).sqrt() * noise[..., 1]),
        ], dim=-1)

        # Heading of the sampled mode over the last 0.5 s, zero when it barely moves
        motion = centre - trajs[:, :, t - 5][batch[:, None], mode]
        heading = torch.atan2(motion[..., 1], motion[..., 0]) * (motion.norm(dim=-1) >= 0.15)
        cos, sin = heading.cos()[:, None], heading.sin()[:, None]

        diff = point[:, :, None] - sample[:, None]
        along = (cos * diff[..., 0] + sin * diff[..., 1]).abs()
        across = (cos * diff[..., 1] - sin * diff[..., 0]).abs()
        covered.append((along <= LONGITUDINAL[h] * scale) & (across <= LATERAL[h] * scale))
    covered = torch.stack(covered, dim=1).float()                 # [B, 3, K, num_samples]

    uncovered = torch.ones(B, 3, num_samples, device=device)
    used = torch.zeros(B, K, dtype=torch.bool, device=device)
    indices, scores = [], []
    for _ in range(num_out):
        gain = torch.einsum('bhks,bhs->bk', covered, uncovered) / (3 * num_samples)
        best = gain.masked_fill(used, -1.0).argmax(dim=1)
        indices.append(best)
        scores.append(gain[batch, best])
        used[batch, best] = True
        uncovered = uncovered * (1 - covered[batch, :, best])
    return torch.stack(indices, dim=1), torch.stack(scores, dim=1)
