"""MoGen training on spine point clouds: pretrained fine-tuning (model A) and scratch (model B).

Both use the same architecture, split, point count, coordinate scale, solver
and evaluation (spec: "Обязательные условия сравнения pretrained и scratch");
only ``model.init`` differs (``pretrained`` vs ``random``). Configs:
``configs/neuron-model/mogen/{pretrained_finetune,scratch_pilot,scratch_final}.yaml``.

Conditional fine-tuning (``conditional_finetune.yaml``, s-module-conditional-design.md): ``model.init: run`` starts
from the EMA weights of a finished run (MoGen A); the batch carries ``cond`` (conditioning.py) and the loss applies
block / whole-vector condition dropout; validation reports the loss with the condition and with the null one.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from ...data.datasets import PointCloudDataset, make_loader
from ...data.index import SpineIndex
from ...experiment.artifacts import write_pointcloud_ply
from ...experiment.config import resolve_path
from .flow import SizeReference, flow_matching_loss, sample_midpoint, size_penalty_loss, size_stats, trajectory_size_loss
from .pointinfinity import PointInfinity, PointInfinityConfig
from .weights import load_flax_npz, load_pointinfinity_from_flax


def expand_cond_dim(model: PointInfinity, new_dim: int) -> PointInfinity:
    """The same network with a wider condition input: the extra columns of ``Dense_0`` are ZERO, so the expanded model
    computes exactly what the original does for any condition whose new inputs are 0 (the new blocks start "unknown")."""
    import dataclasses

    import torch

    old_dim = model.cfg.cond_dim
    if new_dim <= old_dim:
        return model
    if old_dim == 0:
        raise ValueError("the model has no condition input (cond_dim 0) to expand")
    wide = PointInfinity(dataclasses.replace(model.cfg, cond_dim=int(new_dim)))
    state = model.state_dict()
    weight = state["Dense_0.weight"]
    state["Dense_0.weight"] = torch.cat([weight, torch.zeros(weight.shape[0], new_dim - old_dim, dtype=weight.dtype)], dim=1)
    wide.load_state_dict(state)
    return wide


def build_model(model_cfg: Mapping[str, Any]) -> PointInfinity:
    """``init: pretrained`` -> exported MoGen weights (``collection``: ema_params/params); ``init: random`` -> fresh.
    ``expand_cond_dim``: widen the condition input of a pretrained / run model (zero columns, ``expand_cond_dim``)."""
    model = _build_model(model_cfg)
    if model_cfg.get("expand_cond_dim"):
        model = expand_cond_dim(model, int(model_cfg["expand_cond_dim"]))
    return model


def _build_model(model_cfg: Mapping[str, Any]) -> PointInfinity:
    init = model_cfg.get("init", "random")
    if init == "pretrained":
        path = resolve_path(model_cfg["pretrained_weights"])
        flax_params = load_flax_npz(path, model_cfg.get("pretrained_collection", "ema_params"))
        model = load_pointinfinity_from_flax(flax_params)
        expected = {k: v for k, v in (model_cfg.get("architecture") or {}).items() if v is not None}
        if expected:
            mismatch = {k: (v, getattr(model.cfg, k)) for k, v in expected.items() if getattr(model.cfg, k) != v}
            if mismatch:
                raise ValueError(f"Pretrained checkpoint differs from the configured architecture: {mismatch}")
        return model
    if init == "run":
        import json

        from ...experiment.checkpoint import CheckpointManager
        from ...experiment.run import open_run

        run = open_run(resolve_path(model_cfg["init_run"]))
        model = PointInfinity(PointInfinityConfig(**json.loads((run.root / "model_config.json").read_text(encoding="utf-8"))))
        payload = CheckpointManager(run.checkpoints).load(model_cfg.get("init_checkpoint", "latest"), restore_rng=False)
        state = payload["state"]
        model.load_state_dict(state["ema"]["model"] if "ema" in state else state["model"])  # EMA weights = what generation used
        return model
    if init == "random":
        architecture = dict(model_cfg["architecture"])
        if architecture.get("cond_dim") is None:
            raise ValueError(
                "model.architecture.cond_dim must be set for random init - use the pretrained checkpoint's value "
                "(printed by export_mogen_weights.py) so scratch and fine-tuned models share one architecture"
            )
        return PointInfinity(PointInfinityConfig(**architecture))
    raise ValueError(f"model.init must be 'pretrained', 'run' or 'random', got {init!r}")


def param_groups(model, lr: float, cond_lr_mult: float = 1.0):
    """Parameter groups: the condition -> token layer (top-level ``Dense_0``) gets ``lr * cond_lr_mult``. Why: with a
    small fine-tuning lr (1e-5) Adam moves a weight by at most ~lr per step, so ZERO-initialised condition columns
    (``expand_cond_dim``) stay near 0 after 30 000 steps (v2: norm 0.04-0.1 against 18-165 of the pretrained columns)
    and the model cannot use the condition. The first group is the main one (the lr schedule reads its lr)."""
    if cond_lr_mult == 1.0:
        return model.parameters()
    cond = [p for n, p in model.named_parameters() if n.startswith("Dense_0.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("Dense_0.")]
    if not cond:
        raise ValueError("optimizer.cond_lr_mult is set but the model has no condition layer (cond_dim 0)")
    return [{"params": rest, "lr": lr}, {"params": cond, "lr": lr * cond_lr_mult}]


def make_optimizer(model, opt_cfg: Mapping[str, Any]):
    import torch

    name = opt_cfg.get("name", "adamw").lower()
    lr = float(opt_cfg["lr"])
    wd = float(opt_cfg.get("weight_decay", 0.0))
    if name == "adamw":
        betas = tuple(opt_cfg.get("betas", (0.9, 0.999)))
        return torch.optim.AdamW(param_groups(model, lr, float(opt_cfg.get("cond_lr_mult", 1.0))), lr=lr, weight_decay=wd, betas=betas)
    if name == "prodigy":
        try:
            from prodigyopt import Prodigy
        except ImportError as exc:  # optional dependency, only for the MoGen reference optimizer
            raise ImportError("optimizer 'prodigy' needs `pip install prodigyopt`") from exc
        return Prodigy(model.parameters(), lr=lr, weight_decay=wd)
    raise ValueError(f"Unknown optimizer {name!r}")


def point_cloud_datasets(index: SpineIndex, data_cfg: Mapping[str, Any], cond_by_key: Optional[Mapping[str, np.ndarray]] = None
                         ) -> Tuple[PointCloudDataset, Optional[PointCloudDataset]]:
    """Train (random variant + physical jitter) and val (variant 1, no jitter) datasets. ``cond_by_key``: condition
    vector per ``spine_key`` (conditional training; spines without one are dropped)."""
    if cond_by_key is not None:
        index = index.subset([k for k in index.frame["spine_key"] if k in cond_by_key])
    train_index = index.subset(index.frame.loc[index.frame["split"] == "train", "spine_key"])
    val_index = index.subset(index.frame.loc[index.frame["split"] == "val", "spine_key"])
    common = dict(n_points=int(data_cfg["n_points"]), coord_scale=float(data_cfg["coord_scale"]), use_normals=False, variants=tuple(int(v) for v in data_cfg.get("variants", (1, 2, 3, 4))),
                  subsample=data_cfg.get("subsample_points"))

    def cond_of(idx):
        return None if cond_by_key is None else np.stack([cond_by_key[k] for k in idx.frame["spine_key"]]) if len(idx) else None

    train = PointCloudDataset(train_index, random_variant=True, jitter_std=float(data_cfg.get("jitter_std", 0.0)), cond=cond_of(train_index), **common)
    val = PointCloudDataset(val_index, random_variant=False, jitter_std=0.0, cond=cond_of(val_index), **common) if len(val_index) else None
    return train, val


def size_penalty_settings(flow_cfg: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """``flow.size_penalty`` (2026-11-24): {weight, every, n_sub, t_min, t_max, n_steps, weights: [radial, axial]}; None or
    weight 0 = off. See ``flow.size_penalty_loss``."""
    cfg = flow_cfg.get("size_penalty") or {}
    if not cfg or float(cfg.get("weight", 0.0)) <= 0:
        return None
    return {"weight": float(cfg["weight"]), "every": int(cfg.get("every", 1)), "n_sub": int(cfg.get("n_sub", 2)),
            "t_min": float(cfg.get("t_min", 0.0)), "t_max": float(cfg.get("t_max", 0.8)), "n_steps": int(cfg.get("n_steps", 6)),
            "weights": tuple(float(w) for w in cfg.get("weights", (1.0, 1.0)))}


def size_energy_settings(flow_cfg: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """``flow.size_energy`` (2026-11-30, after chain AQ): the energy-distance size penalty on the sampling trajectory
    (``flow.trajectory_size_loss``). Keys: ``ratio`` (norm of the penalty gradient as a fraction of the norm of the Flow
    Matching gradient of the same micro-batch; 0 = off), ``every`` (once per this many optimizer steps, on one micro-batch),
    ``n_gen`` clouds, ``n_steps`` sampler steps (schedule = ``inference_schedule``), ``grad_steps`` (None = all),
    ``checkpoint``, ``fp32``, ``stats`` (``flow.SIZE_STATS``), ``n_ref`` real training clouds for the reference."""
    cfg = flow_cfg.get("size_energy") or {}
    if not cfg or float(cfg.get("ratio", 0.0)) <= 0:
        return None
    grad_steps = cfg.get("grad_steps")
    return {"ratio": float(cfg["ratio"]), "every": int(cfg.get("every", 8)), "n_gen": int(cfg.get("n_gen", 4)),
            "n_steps": int(cfg.get("n_steps", 32)), "grad_steps": None if grad_steps in (None, "null", "none") else int(grad_steps),
            "checkpoint": bool(cfg.get("checkpoint", True)), "fp32": bool(cfg.get("fp32", True)),
            "stats": tuple(cfg.get("stats", ("radial", "axial"))), "n_ref": int(cfg.get("n_ref", 4096))}


def size_reference_settings(flow_cfg: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Statistics and reference size of the penalty and / or the sampling monitor (``flow.size_sample_monitor``)."""
    energy = size_energy_settings(flow_cfg)
    monitor = flow_cfg.get("size_sample_monitor") or {}
    if energy is None and not monitor.get("n_samples"):
        return None
    stats = energy["stats"] if energy else tuple(monitor.get("stats", ("radial", "axial")))
    n_ref = energy["n_ref"] if energy else int(monitor.get("n_ref", 4096))
    return {"stats": stats, "n_ref": n_ref}


def build_size_reference(train_dataset, *, stats, n_ref: int, seed: int, out_path=None) -> SizeReference:
    """Log size statistics of ``n_ref`` random clouds of a dataset (as training / validation sees it: resampling variant,
    jitter, model units). Saved to ``out_path`` (npz) for reproducibility. Used for the training and the validation
    references."""
    import torch

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(train_dataset), size=min(int(n_ref), len(train_dataset)), replace=False)
    rows = []
    for k in range(0, len(idx), 64):
        pts = torch.stack([train_dataset[int(i)]["points"] for i in idx[k:k + 64]])
        rows.append(size_stats(pts.double(), stats).float())
    values = torch.cat(rows)
    if out_path is not None:
        np.savez(out_path, stats=values.numpy(), names=np.array(stats), index=idx)
    print(f"size reference: {len(values)} clouds; median {dict(zip(stats, values.median(dim=0).values.tolist()))}", flush=True)
    return SizeReference(values, stats, seed=seed)


def make_loss_fn(flow_cfg: Mapping[str, Any], device, *, encoder=None, condition_cfg: Optional[Mapping[str, Any]] = None,
                 size_reference: Optional[SizeReference] = None, accumulation_steps: int = 1, n_points: Optional[int] = None):
    """Flow Matching loss; with ``cond`` in the batch the condition goes through block dropout (``encoder.drop_blocks``,
    probabilities ``condition.p_block`` / ``condition.p_all``) before the model. ``flow.size_penalty``: + weight x the
    distributional size penalty (``flow.size_penalty_loss``) every ``every`` steps (the generated spines are thicker than
    the real ones, chains AJ / AK / AM: the field itself, not the sampler).

    ``flow.size_energy`` (``size_energy_settings``, needs ``size_reference`` and ``n_points``): once per ``every`` optimizer
    steps, on the first micro-batch, the energy-distance penalty on the sampling trajectory is added with a BALANCED
    weight: its gradient g_E is rescaled to ``ratio`` x the norm of the Flow Matching gradient g_FM of that micro-batch
    (x ``accumulation_steps``, so that after the loop divides the micro-batch loss by it the penalty keeps that norm in
    the step). Why: in chain AQ the penalty gradient was 30-1000 times the FM one (grad_norm 10-300 against 0.2-0.3) and
    clipping to 0.1 left almost only the penalty in the update. Implemented with the surrogate fm + <lambda g_E, theta>
    (detached lambda g_E), whose gradient is g_FM + lambda g_E; the penalty is computed with the null condition."""
    schedule = flow_cfg.get("time_schedule", "mogen_cosine")
    condition_cfg = condition_cfg or {}
    p_block = condition_cfg.get("p_block", 0.15)
    p_block = dict(p_block) if isinstance(p_block, Mapping) else float(p_block)
    p_all = float(condition_cfg.get("p_all", 0.10))
    size = size_penalty_settings(flow_cfg)
    energy = size_energy_settings(flow_cfg)
    if energy is not None and (size_reference is None or not n_points):
        raise ValueError("flow.size_energy needs size_reference and n_points")
    inference_schedule = flow_cfg.get("inference_schedule", "mogen_cosine")
    state = {"last_step": None}

    def loss_fn(model, batch, step: int) -> Tuple[Any, Dict[str, float]]:
        import torch

        x1 = batch["points"].to(device, non_blocking=True)
        cond = batch.get("cond")
        if cond is not None:
            cond = cond.to(device, non_blocking=True)
            if encoder is not None:
                cond = encoder.drop_blocks(cond, p_block=p_block, p_all=p_all)
        fm = flow_matching_loss(model, x1, schedule=schedule, cond=cond)
        metrics = {"fm_loss": float(fm.detach())}
        loss = fm
        if size is not None and step % size["every"] == 0:
            pen, info = size_penalty_loss(model, x1, n_sub=size["n_sub"], t_min=size["t_min"], t_max=size["t_max"],
                                          n_steps=size["n_steps"], cond=cond, weights=size["weights"])
            loss = fm + size["weight"] * pen
            metrics.update(info)
        if energy is not None and step % energy["every"] == 0 and state["last_step"] != step:
            state["last_step"] = step
            params = [p for p in model.parameters() if p.requires_grad]
            g_fm = torch.autograd.grad(fm, params, retain_graph=True, allow_unused=True)
            null = None if cond is None else torch.zeros_like(cond[: energy["n_gen"]])
            pen, info = trajectory_size_loss(model, size_reference, n_gen=energy["n_gen"], n_points=int(n_points), n_steps=energy["n_steps"],
                                             schedule=inference_schedule, grad_steps=energy["grad_steps"], checkpoint=energy["checkpoint"],
                                             fp32=energy["fp32"], cond=null, device=device)
            g_e = torch.autograd.grad(pen, params, allow_unused=True)
            norm_fm = torch.sqrt(sum((g.float() ** 2).sum() for g in g_fm if g is not None))
            norm_e = torch.sqrt(sum((g.float() ** 2).sum() for g in g_e if g is not None))
            lam = energy["ratio"] * float(norm_fm) / max(float(norm_e), 1e-12) * float(accumulation_steps)
            surrogate = sum((lam * g.detach().to(p.dtype) * p).sum() for g, p in zip(g_e, params) if g is not None)
            loss = loss + surrogate - surrogate.detach()
            metrics.update(info)
            metrics.update({"size_grad_fm": float(norm_fm), "size_grad_energy": float(norm_e), "size_lambda": lam})
        metrics["loss"] = float(loss.detach())
        return loss, metrics

    return loss_fn


def make_validate_fn(val_dataset, flow_cfg: Mapping[str, Any], device, *, batch_size: int, seed: int, max_batches: Optional[int] = None,
                     size_reference: Optional[SizeReference] = None, n_points: Optional[int] = None,
                     size_reference_val: Optional[SizeReference] = None):
    """Val loss with fixed noise/time per batch (same draws every evaluation -> comparable across steps).

    ``flow.size_sample_monitor`` {n_samples, n_steps (default inference_steps), batch}: ``n_samples`` clouds from FIXED noise
    by the generation sampler (no gradients, null condition) -> ``val_sample_size_ed`` (energy distance to the training
    reference) and ``val_sample_gap_<stat>`` (median log size minus the reference median); logged with or without a penalty.
    With ``size_reference_val`` (real VALIDATION clouds) the same samples also give ``val_sample_size_ed_val`` and
    ``val_sample_gap_val_<stat>``: a penalty that fits the training clouds and not the population shows as a gap between
    the two. Each energy distance comes with its jackknife SE over the samples (``..._se``)."""
    import torch

    schedule = flow_cfg.get("time_schedule", "mogen_cosine")

    def validate(model, step: int) -> Dict[str, float]:
        if val_dataset is None:
            return {}
        loader = make_loader(val_dataset, batch_size=batch_size, shuffle=False, seed=seed)
        total, total_null, n = 0.0, 0.0, 0
        for i, batch in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            x1 = batch["points"].to(device)
            cond = batch.get("cond")
            generator = torch.Generator().manual_seed(seed + i)
            loss = flow_matching_loss(model, x1, schedule=schedule, cond=None if cond is None else cond.to(device), generator=generator)
            total += float(loss) * x1.shape[0]
            if cond is not None:  # same noise and times, null condition: the gap = what the condition explains
                generator = torch.Generator().manual_seed(seed + i)
                total_null += float(flow_matching_loss(model, x1, schedule=schedule, cond=torch.zeros_like(cond).to(device), generator=generator)) * x1.shape[0]
            n += x1.shape[0]
        out = {"val_loss": total / max(n, 1)}
        if total_null:
            out["val_loss_null_cond"] = total_null / max(n, 1)
        monitor = flow_cfg.get("size_monitor") or {}
        if monitor.get("n_batches", 0):  # size gap of ODE end points from the true x_t (no gradients), also without the penalty
            gaps = []
            with torch.no_grad():
                for i, batch in enumerate(make_loader(val_dataset, batch_size=batch_size, shuffle=False, seed=seed)):
                    if i >= int(monitor["n_batches"]):
                        break
                    x1 = batch["points"].to(device)
                    cond = batch.get("cond")
                    _, info = size_penalty_loss(model, x1, n_sub=x1.shape[0], t_min=float(monitor.get("t_min", 0.0)), t_max=float(monitor.get("t_max", 0.8)),
                                                n_steps=int(monitor.get("n_steps", 10)), cond=None if cond is None else cond.to(device),
                                                generator=torch.Generator().manual_seed(seed + 1000 + i))
                    gaps.append((info["size_gap_radial"], info["size_gap_axial"]))
            if gaps:
                out["val_size_gap_radial"] = float(np.mean([g[0] for g in gaps]))
                out["val_size_gap_axial"] = float(np.mean([g[1] for g in gaps]))
        sample_monitor = flow_cfg.get("size_sample_monitor") or {}
        if sample_monitor.get("n_samples") and size_reference is not None and n_points:
            n_total = int(sample_monitor["n_samples"])
            chunk = int(sample_monitor.get("batch", 16))
            n_steps = int(sample_monitor.get("n_steps", flow_cfg.get("inference_steps", 100)))
            generator = torch.Generator().manual_seed(seed + 5000)
            noise = torch.randn(n_total, int(n_points), 3, generator=generator)
            stats = []
            for k in range(0, n_total, chunk):
                x0 = noise[k:k + chunk].to(device)
                cond_dim = getattr(getattr(model, "cfg", None), "cond_dim", 0) or 0
                null = torch.zeros(x0.shape[0], cond_dim, device=device) if cond_dim else None
                end = sample_midpoint(model, x0, n_steps=n_steps, schedule=flow_cfg.get("inference_schedule", "mogen_cosine"), cond=null)
                stats.append(size_stats(end.float(), size_reference.names).cpu())
            s_all = torch.cat(stats).double()
            for suffix, ref in (("", size_reference), ("_val", size_reference_val)):
                if ref is None:
                    continue
                ed, se = ref.energy_distance_jackknife(s_all)
                out[f"val_sample_size_ed{suffix}"] = ed
                out[f"val_sample_size_ed{suffix}_se"] = se
                gaps = s_all.median(dim=0).values - ref.raw.median(dim=0).values
                gap_key = "val_sample_gap_" if not suffix else "val_sample_gap_val_"
                out.update({f"{gap_key}{name}": float(g) for name, g in zip(ref.names, gaps)})
        return out

    return validate


def make_sample_fn(run_samples_dir, flow_cfg: Mapping[str, Any], data_cfg: Mapping[str, Any], device, *, n_samples: int, seed: int):
    """Write ``n_samples`` generated point clouds (physical units) per call: samples/step_<N>/sample_<i>.ply."""
    import torch

    n_points = int(data_cfg["n_points"])
    coord_scale = float(data_cfg["coord_scale"])

    def sample(model, step: int) -> Dict[str, float]:
        generator = torch.Generator().manual_seed(seed)
        noise = torch.randn(n_samples, n_points, 3, generator=generator).to(device)
        points = sample_midpoint(model, noise, n_steps=int(flow_cfg["inference_steps"]), schedule=flow_cfg.get("inference_schedule", "mogen_cosine"))
        physical = (points / coord_scale).cpu().numpy()
        out_dir = run_samples_dir / f"step_{step:07d}"
        for i, cloud in enumerate(physical):
            write_pointcloud_ply(out_dir / f"sample_{i:03d}.ply", cloud)
        extent = physical.max(axis=1) - physical.min(axis=1)
        return {"sample_extent_mean": float(extent.mean()), "sample_finite": float(np.isfinite(physical).all())}

    return sample
