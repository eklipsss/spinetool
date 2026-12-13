"""Flow Matching for point clouds, as in MoGen (``connectomics/mogen/flow_matching``).

- path: ``x_t = (1 - t) x_0 + t x_1``, ``x_0 ~ N(0, I)`` noise, ``x_1`` data;
  target velocity ``x_1 - x_0``; loss = MSE (spec, "Обучение Flow Matching");
- training times: ``t ~ U(0, 1)`` passed through the schedule
  (``mogen_cosine`` = ``cosine_2.0`` from the ``mouse_mixed`` config);
- sampling: explicit midpoint ODE solver from t=0 to t=1 over the schedule
  applied to ``linspace(0, 1, n_steps + 1)`` (``generate_step_midpoint``);
- classifier-free guidance (conditional model trained with condition dropout, conditioning.py):
  ``v = v(x, t, 0) + w (v(x, t, c) - v(x, t, 0))``; ``w = 1`` is plain conditional sampling.
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import torch

SCHEDULE_ALIASES = {"mogen_cosine": "cosine_2.0"}


def cosine_schedule(t: torch.Tensor, exponent: float = 1.0, skew: float = 1.0) -> torch.Tensor:
    """``schedules.cosine``: ``((|(|cos(pi t)| - 1)|^e) - 1) * ((t < 0.5) - 0.5) + 0.5`` with ``t := t^skew``."""
    t = t**skew
    return ((torch.abs(torch.abs(torch.cos(t * math.pi)) - 1) ** exponent) - 1) * ((t < 0.5).to(t.dtype) - 0.5) + 0.5


def t_schedule(t: torch.Tensor, name: str = "linear") -> torch.Tensor:
    """``schedules.t_schedule`` (linear / cosine / cosine_<exp> / cosine_<exp>_<skew> / linear_logsnr[_min_max])."""
    name = SCHEDULE_ALIASES.get(name, name)
    if name in ("linear", "uniform"):
        return t
    if name.startswith("cosine"):
        parts = name.split("_")
        if len(parts) == 1:
            return cosine_schedule(t)
        if len(parts) == 2:
            return cosine_schedule(t, float(parts[1]))
        return cosine_schedule(t, float(parts[1]), float(parts[2]))
    if name.startswith("linear_logsnr"):
        lo, hi = (-20.0, 20.0) if name == "linear_logsnr" else map(float, name.split("_")[-2:])
        return torch.sigmoid(t * (hi - lo) + lo)
    raise ValueError(f"Unknown time schedule: {name}")


def flow_matching_loss(
    model: Callable[..., torch.Tensor],
    x_1: torch.Tensor,
    *,
    schedule: str = "mogen_cosine",
    cond: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Mean squared error between predicted and target velocity for a batch ``x_1`` ``[B, N, 3]``.

    With a ``generator`` (e.g. fixed-seed validation) noise and times are drawn
    on the generator's device (CPU) and moved to ``x_1``'s device, so the same
    draws are obtained on CUDA, MPS and CPU.
    """
    b = x_1.shape[0]
    draw_device = generator.device if generator is not None else x_1.device
    x_0 = torch.randn(x_1.shape, device=draw_device, dtype=x_1.dtype, generator=generator).to(x_1.device)
    t = torch.rand(b, device=draw_device, dtype=x_1.dtype, generator=generator).to(x_1.device)
    t = t_schedule(t, schedule)
    t_exp = t.view(b, *([1] * (x_1.dim() - 1)))
    x_t = (1 - t_exp) * x_0 + t_exp * x_1
    target = x_1 - x_0
    pred = model(x_t, t, cond) if cond is not None else model(x_t, t)
    return torch.mean((pred - target) ** 2)


def log_size_stats(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """[B, N, 3] -> [B, 2]: log of the rms distance of the points from the spine axis (the y axis through the centroid:
    x and z) and log of the rms spread along the axis (y). Scale-free (logs), invariant to the coordinate scale."""
    d = x - x.mean(dim=1, keepdim=True)
    radial = (d[..., 0] ** 2 + d[..., 2] ** 2).mean(dim=1)
    axial = (d[..., 1] ** 2).mean(dim=1)
    return 0.5 * torch.log(torch.stack([radial, axial], dim=1) + eps)


def rollout_to_one(model, x: torch.Tensor, t0: torch.Tensor, *, n_steps: int, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Integrate dx/dt = v(x, t) from per-sample times ``t0`` [B] to t = 1 with ``n_steps`` midpoint steps, WITH gradients."""
    b = x.shape[0]
    shape = (b,) + (1,) * (x.dim() - 1)
    dt = (1.0 - t0) / n_steps

    def call(y, tt):
        return model(y, tt, cond) if cond is not None else model(y, tt)

    t = t0
    for _ in range(n_steps):
        v0 = call(x, t)
        x_mid = x + v0 * (dt / 2).view(shape)
        v_mid = call(x_mid, t + dt / 2)
        x = x + v_mid * dt.view(shape)
        t = t + dt
    return x


def size_penalty_loss(model, x_1: torch.Tensor, *, n_sub: int = 2, t_min: float = 0.0, t_max: float = 0.8, n_steps: int = 6,
                      cond: Optional[torch.Tensor] = None, weights=(1.0, 1.0), generator: Optional[torch.Generator] = None):
    """Distributional size penalty (2026-11-24, docs: legacy/23.11-29.11.md, stage 25).

    Why distributional: if the velocity field is right, the end points of the ODE started from the TRUE intermediate
    marginal x_t = (1 - t) x_0 + t x_1 (x_1 data, x_0 noise) are distributed as the data, but a single end point is NOT the
    x_1 it was built from (the flow is deterministic and does not invert the coupling), and the one-step estimate
    x_hat_1 = x_t + (1 - t) v is the conditional MEAN, shrunk by construction - so matching either to its own x_1 would
    be biased. Instead: ``n_sub`` clouds of the batch, start times t0 ~ U(t_min, t_max), ``n_steps`` midpoint steps to 1
    with gradients, and the squared difference of the batch means of (log radial size, log axial size) between these end
    points and ALL real clouds of the batch, weighted by ``weights``. Returns (loss, info with the gaps in log units)."""
    b = x_1.shape[0]
    n = min(int(n_sub), b)
    draw_device = generator.device if generator is not None else x_1.device
    x_0 = torch.randn((n,) + tuple(x_1.shape[1:]), device=draw_device, dtype=x_1.dtype, generator=generator).to(x_1.device)
    t0 = (t_min + (t_max - t_min) * torch.rand(n, device=draw_device, dtype=x_1.dtype, generator=generator)).to(x_1.device)
    t_exp = t0.view(n, *([1] * (x_1.dim() - 1)))
    x_t = (1 - t_exp) * x_0 + t_exp * x_1[:n]
    end = rollout_to_one(model, x_t, t0, n_steps=n_steps, cond=None if cond is None else cond[:n])
    gap = log_size_stats(end).mean(dim=0) - log_size_stats(x_1).mean(dim=0).detach()
    w = torch.as_tensor(weights, dtype=gap.dtype, device=gap.device)
    loss = (w * gap ** 2).sum()
    return loss, {"size_gap_radial": float(gap[0].detach()), "size_gap_axial": float(gap[1].detach()), "size_penalty": float(loss.detach())}


SIZE_STATS = ("radial", "axial", "radial_median")


def size_stats(x: torch.Tensor, names=("radial", "axial"), eps: float = 1e-12) -> torch.Tensor:
    """[B, N, 3] -> [B, len(names)] log sizes: ``radial`` = log rms distance from the spine axis (y through the centroid),
    ``axial`` = log rms spread along y, ``radial_median`` = log median distance from the axis (robust to a few far points)."""
    d = x - x.mean(dim=1, keepdim=True)
    r2 = d[..., 0] ** 2 + d[..., 2] ** 2
    out = []
    for name in names:
        if name == "radial":
            out.append(0.5 * torch.log(r2.mean(dim=1) + eps))
        elif name == "axial":
            out.append(0.5 * torch.log((d[..., 1] ** 2).mean(dim=1) + eps))
        elif name == "radial_median":
            out.append(0.5 * torch.log(r2.median(dim=1).values + eps))
        else:
            raise ValueError(f"unknown size statistic {name!r}; known: {SIZE_STATS}")
    return torch.stack(out, dim=1)


def sample_with_grad(model, x_0: torch.Tensor, *, n_steps: int, schedule: str = "mogen_cosine", cond: Optional[torch.Tensor] = None,
                     grad_steps: Optional[int] = None, checkpoint: bool = True) -> torch.Tensor:
    """The sampler of ``sample_midpoint`` (same time grid, same midpoint rule, from pure noise at t = 0) WITH gradients.

    ``grad_steps`` K: only the last K steps carry gradients, the earlier ones run under no_grad (truncated backpropagation,
    DRaFT-K of Clark et al. 2023); None = all steps (full backpropagation through the sampler). ``checkpoint``: each step
    is recomputed in the backward pass (torch.utils.checkpoint), so memory is one step's activations plus the states."""
    timesteps = t_schedule(torch.linspace(0.0, 1.0, n_steps + 1, device=x_0.device, dtype=x_0.dtype), schedule)
    b = x_0.shape[0]
    first_grad = 0 if grad_steps is None else max(0, n_steps - int(grad_steps))

    def call(y, tt):
        return model(y, tt, cond) if cond is not None else model(y, tt)

    def step(y, t0, dt):
        v0 = call(y, t0.expand(b))
        y_mid = y + v0 * dt / 2
        return y + dt * call(y_mid, (t0 + dt / 2).expand(b))

    x = x_0
    for i in range(n_steps):
        t0, t1 = timesteps[i], timesteps[i + 1]
        dt = t1 - t0
        if i < first_grad:
            with torch.no_grad():
                x = step(x, t0, dt)
        elif checkpoint and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint as ckpt

            x = ckpt(step, x, t0, dt, use_reentrant=False)
        else:
            x = step(x, t0, dt)
    return x


def energy_distance_terms(gen: torch.Tensor, ref: torch.Tensor, eps: float = 1e-8):
    """Unbiased estimate of the energy distance between the distributions of ``gen`` [n, d] (n >= 2) and ``ref`` [M, d]
    without the ref-ref term (a constant for the gradient): 2 E|G - R| - E|G - G'| with the U-statistic over i != i'.
    Its expectation over mini-batches is the population energy distance minus E|R - R'|, so the stochastic gradient is
    unbiased (Szekely and Rizzo 2013); it is zero only when the two distributions coincide (not only their means)."""
    n = gen.shape[0]
    if n < 2:
        raise ValueError("the energy distance needs at least 2 generated samples")
    d_gr = torch.sqrt(((gen[:, None, :] - ref[None, :, :]) ** 2).sum(-1) + eps).mean()
    d_gg = torch.sqrt(((gen[:, None, :] - gen[None, :, :]) ** 2).sum(-1) + eps)
    d_gg = (d_gg.sum() - d_gg.diagonal().sum()) / (n * (n - 1))
    return 2 * d_gr - d_gg


class SizeReference:
    """Log size statistics of real training clouds (model units): standardisation (mean, sd per statistic) and the
    ref-ref term of the energy distance, so that the logged ``size_ed`` is ~0 for a generator with the real distribution."""

    def __init__(self, stats: torch.Tensor, names, seed: int = 0, n_rr: int = 2048):
        self.names = tuple(names)
        self.raw = stats.double()
        self.mean = self.raw.mean(dim=0)
        self.std = self.raw.std(dim=0).clamp_min(1e-6)
        self.z = (self.raw - self.mean) / self.std
        g = torch.Generator().manual_seed(seed)
        a = self.z[torch.randperm(len(self.z), generator=g)[:n_rr]]
        d = torch.cdist(a, a)
        self.rr = float((d.sum() - d.diagonal().sum()) / (len(a) * (len(a) - 1)))

    def standardise(self, s: torch.Tensor) -> torch.Tensor:
        return (s - self.mean.to(s)) / self.std.to(s)

    def energy_distance(self, s: torch.Tensor) -> torch.Tensor:
        """Energy distance (with the ref-ref term) of raw statistics ``s`` [n, d] against the reference."""
        return energy_distance_terms(self.standardise(s), self.z.to(s)) - self.rr

    def energy_distance_jackknife(self, s: torch.Tensor):
        """Energy distance of ``s`` [n, d] and its jackknife standard error over the n generated samples (leave one out:
        SE^2 = (n - 1) / n * sum (ED_(-i) - mean)^2; suits the U-statistic, unlike a bootstrap with duplicated samples)."""
        s = s.detach().double()
        n = s.shape[0]
        full = float(self.energy_distance(s))
        loo = torch.tensor([float(self.energy_distance(torch.cat([s[:i], s[i + 1:]]))) for i in range(n)], dtype=torch.float64)
        se = float(torch.sqrt((n - 1) / n * ((loo - loo.mean()) ** 2).sum()))
        return full, se


def trajectory_size_loss(model, reference: SizeReference, *, n_gen: int, n_points: int, n_steps: int, schedule: str = "mogen_cosine",
                         grad_steps: Optional[int] = None, checkpoint: bool = True, fp32: bool = True,
                         cond: Optional[torch.Tensor] = None, device=None, generator: Optional[torch.Generator] = None):
    """Size penalty on the SAMPLING trajectory (2026-11-30, replaces ``size_penalty_loss`` after chain AQ).

    ``n_gen`` clouds of ``n_points`` points are sampled from pure noise by the sampler itself (``sample_with_grad``: the
    same time grid and midpoint rule as generation), and the energy distance between the distribution of their log size
    statistics and the real reference (``SizeReference``, standardised) is returned. Two differences from
    ``size_penalty_loss``: (1) the penalty sees the states the sampler actually visits, not the true marginal x_t (in AQ
    the gap from x_t was ~0 while sampling from noise stayed biased), (2) it matches the whole distribution, not the batch
    mean (a mean penalty has collapsed solutions: AQ shrank p99 of the size to 0.4 of the real one). ``fp32``: the rollout
    runs without autocast, as generation does. Returns (loss, info: size_ed and median log gaps per statistic)."""
    import contextlib

    device = torch.device(device) if device is not None else next(model.parameters()).device
    draw_device = generator.device if generator is not None else device
    x_0 = torch.randn((int(n_gen), int(n_points), 3), device=draw_device, dtype=torch.float32, generator=generator).to(device)
    ctx = torch.autocast(device_type=device.type, enabled=False) if fp32 else contextlib.nullcontext()
    with ctx:
        end = sample_with_grad(model, x_0, n_steps=n_steps, schedule=schedule, cond=cond, grad_steps=grad_steps, checkpoint=checkpoint)
        s = size_stats(end.float(), reference.names)
    loss = reference.energy_distance(s)
    gap = s.detach().median(dim=0).values - reference.raw.median(dim=0).values.to(s)
    info = {"size_ed": float(loss.detach())}
    info.update({f"size_gap_{name}": float(g) for name, g in zip(reference.names, gap)})
    return loss, info


@torch.no_grad()
def sample_midpoint(
    model: Callable[..., torch.Tensor],
    x_0: torch.Tensor,
    *,
    n_steps: int = 100,
    schedule: str = "mogen_cosine",
    cond: Optional[torch.Tensor] = None,
    guidance: float = 1.0,
    return_history: bool = False,
):
    """Integrate ``dx/dt = v(x, t)`` from t=0 (noise ``x_0``) to t=1 with the explicit midpoint rule.

    ``guidance`` != 1 (with ``cond``): classifier-free guidance against the null condition (zeros); the conditional
    and the null velocity are evaluated in one batch of size 2B."""
    timesteps = t_schedule(torch.linspace(0.0, 1.0, n_steps + 1, device=x_0.device, dtype=x_0.dtype), schedule)
    b = x_0.shape[0]
    x = x_0
    history = [x] if return_history else None
    if cond is not None and float(guidance) != 1.0:
        both = torch.cat([cond, torch.zeros_like(cond)], dim=0)
        w = float(guidance)

        # PointInfinity: the k-NN features of y are computed once and used for both halves (the same values as computing
        # them on [y, y], half the cost; 2026-12-13)
        from .pointinfinity import PointInfinity, knn_features
        share_knn = isinstance(model, PointInfinity) and model.cfg.k_nn > 0

        def call(y, tt):
            if share_knn:
                f = knn_features(y, model.cfg.k_nn)
                v = model(torch.cat([y, y], dim=0), torch.cat([tt, tt], dim=0), both, knn_feats=torch.cat([f, f], dim=0))
            else:
                v = model(torch.cat([y, y], dim=0), torch.cat([tt, tt], dim=0), both)
            v_cond, v_null = v[: y.shape[0]], v[y.shape[0]:]
            return v_null + w * (v_cond - v_null)
    else:
        call = (lambda y, tt: model(y, tt, cond)) if cond is not None else (lambda y, tt: model(y, tt))
    for i in range(n_steps):
        t0, t1 = timesteps[i], timesteps[i + 1]
        dt = t1 - t0
        v0 = call(x, t0.expand(b))
        x_mid = x + v0 * dt / 2
        v_mid = call(x_mid, (t0 + dt / 2).expand(b))
        x = x + dt * v_mid
        if return_history:
            history.append(x)
    return torch.stack(history, dim=1) if return_history else x
