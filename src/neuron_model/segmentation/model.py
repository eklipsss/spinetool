"""DiffusionNet (Sharp, Attaiki, Crane, Ovsjanikov 2022, ACM TOG 41(3):27), written from the paper.

A block keeps per-vertex features x [V, C] and adds three things before a per-vertex MLP with a residual:

- learned heat diffusion in the spectral basis: x_diff = Phi diag(exp(-lambda t_c)) Phi^T M x, one learned time t_c >= 0
  per channel (the receptive field is learned, from local to global, independent of the mesh resolution);
- spatial gradient features: g = (G_x x_diff, G_y x_diff) in the vertex tangent frames; a learned complex-linear map A
  (a rotation and scaling of the tangent vectors that is equivariant to the arbitrary frame choice) and the
  rotation-invariant product tanh(Re(g conj(A g))) give orientation-aware, frame-independent features;
- the MLP on [x, x_diff, grad features].

Inputs are per-vertex features (heat kernel signature in um^2, or positions); outputs are per-vertex logits.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import nn


class LearnedTimeDiffusion(nn.Module):
    def __init__(self, channels: int, init_time: float = 0.0):
        super().__init__()
        self.time = nn.Parameter(torch.full((channels,), float(init_time)))

    def forward(self, x, mass, evals, evecs):
        t = torch.clamp(self.time, min=1e-8)
        spec = evecs.transpose(0, 1) @ (x * mass[:, None])  # [K, C]
        coef = torch.exp(-evals[:, None] * t[None, :])
        return evecs @ (coef * spec)


class SpatialGradientFeatures(nn.Module):
    def __init__(self, channels: int, with_gradient_rotations: bool = True):
        super().__init__()
        self.rot = with_gradient_rotations
        self.a_re = nn.Linear(channels, channels, bias=False)
        if self.rot:
            self.a_im = nn.Linear(channels, channels, bias=False)

    def forward(self, gx, gy):
        if self.rot:
            b_re = self.a_re(gx) - self.a_im(gy)
            b_im = self.a_re(gy) + self.a_im(gx)
        else:
            b_re, b_im = self.a_re(gx), self.a_re(gy)
        return torch.tanh(gx * b_re + gy * b_im)


class DiffusionNetBlock(nn.Module):
    def __init__(self, width: int, mlp_hidden: int, dropout: float = 0.0, use_gradients: bool = True):
        super().__init__()
        self.diffusion = LearnedTimeDiffusion(width)
        self.use_gradients = use_gradients
        if use_gradients:
            self.gradient = SpatialGradientFeatures(width)
        n_in = width * (3 if use_gradients else 2)
        self.mlp = nn.Sequential(nn.Linear(n_in, mlp_hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(mlp_hidden, width))

    def forward(self, x, ops: Dict[str, torch.Tensor]):
        xd = self.diffusion(x, ops["mass"], ops["evals"], ops["evecs"])
        parts = [x, xd]
        if self.use_gradients:
            parts.append(self.gradient(torch.sparse.mm(ops["gradX"], xd), torch.sparse.mm(ops["gradY"], xd)))
        return x + self.mlp(torch.cat(parts, dim=-1))


class DiffusionNet(nn.Module):
    def __init__(self, in_channels: int, out_channels: int = 2, width: int = 128, n_blocks: int = 4, mlp_hidden: Optional[int] = None,
                 dropout: float = 0.0, use_gradients: bool = True):
        super().__init__()
        self.config = dict(in_channels=in_channels, out_channels=out_channels, width=width, n_blocks=n_blocks,
                           mlp_hidden=mlp_hidden or width, dropout=dropout, use_gradients=use_gradients)
        self.first = nn.Linear(in_channels, width)
        self.blocks = nn.ModuleList(DiffusionNetBlock(width, mlp_hidden or width, dropout, use_gradients) for _ in range(n_blocks))
        self.last = nn.Linear(width, out_channels)

    def forward(self, features, ops: Dict[str, torch.Tensor]):
        x = self.first(features)
        for block in self.blocks:
            x = block(x, ops)
        return self.last(x)


def ops_to_torch(ops: Dict, device, k_eig: Optional[int] = None) -> Dict[str, torch.Tensor]:
    """numpy / scipy operators -> torch tensors on ``device`` (sparse COO gradients); ``k_eig`` truncates the basis."""
    import numpy as np

    def sparse(m):
        m = m.tocoo()
        idx = torch.from_numpy(np.vstack([m.row, m.col]).astype(np.int64))
        return torch.sparse_coo_tensor(idx, torch.from_numpy(m.data.astype(np.float32)), m.shape).coalesce().to(device)

    k = k_eig or len(ops["evals"])
    return {"mass": torch.from_numpy(np.asarray(ops["mass"], np.float32)).to(device),
            "evals": torch.from_numpy(np.asarray(ops["evals"][:k], np.float32)).to(device),
            "evecs": torch.from_numpy(np.ascontiguousarray(ops["evecs"][:, :k], np.float32)).to(device),
            "gradX": sparse(ops["gradX"]), "gradY": sparse(ops["gradY"])}
