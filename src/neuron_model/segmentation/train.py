"""Training of the spine segmenter (DiffusionNet) on synthetic and / or real branch samples.

Data: ``index_*.parquet`` files of ``export_segmentation_samples.py``; a row filter picks the split, the source and the
minimum number of spines; ``real_neuron_fraction`` keeps a random share of the real training NEURONS (label-efficiency
curve: 1 / 10 / 100 %). One mesh per step (meshes differ in size), gradient accumulation gives the effective batch.

Inputs per vertex: heat kernel signature at ``hks_times`` um^2 (rotation invariant) and / or the centred positions in
um (``xyz``; randomly rotated in training, the frames of synthetic and EM branches are unrelated). Target: spine (label
> 0) against trunk (0); vertices with an unknown label (-1) are ignored. Loss: cross entropy weighted by the vertex area
(mesh-resolution independent) with a class weight for spines.

Validation (``make_validate_fn``): the SAME estimator on a fixed subset of training samples and on the validation samples
(eval mode, no augmentation): loss, area IoU, per-spine F1 and, for samples with VORTEX points, synapse recall / false
rate - the train and val curves of every training (project rule).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .metrics import evaluate_prediction, pool_scores, vertex_adjacency
from .operators import hks, operators_for
from .samples import load_sample


def select_rows(cfg: Mapping[str, Any], role: str, seed: int) -> pd.DataFrame:
    """Rows of the sample indexes for ``role`` (train / val): ``data.<role>.indexes`` (parquet files, paths relative to
    each index), ``split`` (None = any), ``sources`` (None = any), ``min_spines``, ``max_vertices``, ``real_neuron_fraction``."""
    part = cfg["data"][role]
    frames = []
    for ix in part["indexes"]:
        t = pd.read_parquet(ix)
        t["abs_path"] = [str(Path(ix).parent / p) for p in t["path"]]
        frames.append(t)
    t = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not len(t):
        return t
    if part.get("split"):
        t = t[(t["split"] == part["split"]) | (t["source"] == "synthetic")] if part.get("synthetic_any_split", True) else t[t["split"] == part["split"]]
    if part.get("sources"):
        t = t[t["source"].isin(part["sources"])]
    t = t[t["n_spines"] >= int(part.get("min_spines", 0))]
    if part.get("max_vertices"):
        t = t[t["n_vertices"] <= int(part["max_vertices"])]
    frac = part.get("real_neuron_fraction")
    if frac is not None and float(frac) < 1.0:
        real = t["source"] != "synthetic"
        neurons = np.array(sorted(t.loc[real, "neuron_id"].astype(str).unique()))
        rng = np.random.default_rng(seed)
        keep = set(rng.choice(neurons, size=max(1, int(round(float(frac) * len(neurons)))), replace=False)) if len(neurons) else set()
        t = t[~real | t["neuron_id"].astype(str).isin(keep)]
    if part.get("limit"):
        t = t.sample(n=min(int(part["limit"]), len(t)), random_state=seed)
    return t.reset_index(drop=True)


class MeshSamples:
    """Samples + cached operators + features (numpy); ``augment`` rotates the xyz input."""

    def __init__(self, rows: pd.DataFrame, cfg: Mapping[str, Any], augment: bool, seed: int = 0):
        self.paths = list(rows["abs_path"])
        self.cfg = cfg
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        m = cfg["model"]
        self.k_eig = int(m.get("k_eig", 128))
        self.inputs = list(m.get("inputs", ["hks"]))
        self.times = np.asarray(m.get("hks_times") or np.geomspace(1e-3, 10.0, 16), dtype=np.float64)
        self.label_key = cfg["data"].get("label_key", "vertex_label")
        self.cache_dir = cfg["data"].get("operator_cache")

    def __len__(self):
        return len(self.paths)

    def in_channels(self) -> int:
        return (len(self.times) if "hks" in self.inputs else 0) + (3 if "xyz" in self.inputs else 0)

    def load(self, i: int) -> Dict[str, Any]:
        s = load_sample(Path(self.paths[i]))
        ops = operators_for(Path(self.paths[i]), s["vertices"], s["faces"], self.k_eig, self.cache_dir)
        feats = []
        if "hks" in self.inputs:
            feats.append(hks(ops["evals"], ops["evecs"], self.times))
        if "xyz" in self.inputs:
            x = (s["vertices"] - s["vertices"].mean(axis=0)) / 1000.0
            if self.augment:
                from scipy.spatial.transform import Rotation

                x = x @ Rotation.random(random_state=int(self.rng.integers(2**31))).as_matrix().T
            feats.append(x.astype(np.float32))
        labels = np.asarray(s[self.label_key])
        target = np.where(labels < 0, -1, (labels > 0).astype(np.int64))
        return {"sample": s, "ops": ops, "features": np.concatenate(feats, axis=1).astype(np.float32), "target": target, "path": self.paths[i]}


def weighted_loss(logits, target, mass, spine_weight: float = 1.0):
    import torch
    import torch.nn.functional as F

    valid = target >= 0
    ce = F.cross_entropy(logits[valid], target[valid], weight=torch.tensor([1.0, float(spine_weight)], device=logits.device), reduction="none")
    w = mass[valid]
    return (ce * w).sum() / w.sum().clamp_min(1e-12)


def forward(model, item: Dict[str, Any], device, k_eig: Optional[int] = None):
    import torch

    from .model import ops_to_torch

    ops = ops_to_torch(item["ops"], device, k_eig)
    x = torch.from_numpy(item["features"]).to(device)
    return model(x, ops), ops


def make_loss_fn(device, spine_weight: float = 1.0):
    import torch

    def loss_fn(model, item, step: int):
        logits, ops = forward(model, item, device)
        target = torch.from_numpy(item["target"]).to(device)
        loss = weighted_loss(logits, target, ops["mass"], spine_weight)
        return loss, {"loss": float(loss.detach())}

    return loss_fn


def evaluate_set(model, data: MeshSamples, indices: Sequence[int], device, cfg: Mapping[str, Any], spine_weight: float = 1.0,
                 label_keys: Sequence[str] = ("vertex_label",)) -> Dict[str, Any]:
    """Loss (area-weighted mean over samples) and pooled metrics for each labelling in ``label_keys`` (those present)."""
    import torch

    ev = cfg.get("evaluation", {})
    losses, weights, rows = [], [], {k: [] for k in label_keys}
    model.eval()
    with torch.no_grad():
        for i in indices:
            item = data.load(i)
            logits, ops = forward(model, item, device)
            target = torch.from_numpy(item["target"]).to(device)
            losses.append(float(weighted_loss(logits, target, ops["mass"], spine_weight)))
            weights.append(float(item["ops"]["mass"].sum()))
            pred = (logits.argmax(dim=1) == 1).cpu().numpy()
            adj = vertex_adjacency(len(pred), item["sample"]["faces"])
            for key in label_keys:
                if key in item["sample"]:
                    rows[key].append(evaluate_prediction(pred, item["sample"], item["ops"]["mass"], label_key=key, adjacency=adj,
                                                         min_vertices=int(ev.get("min_instance_vertices", 10)), iou_threshold=float(ev.get("iou_threshold", 0.5))))
    out = {"loss": float(np.average(losses, weights=weights)) if losses else float("nan")}
    for key, r in rows.items():
        if r:
            suffix = "" if key == "vertex_label" else "_" + key.replace("vertex_label_", "")
            out.update({f"{k}{suffix}": v for k, v in pool_scores(r).items()})
    return out


def make_validate_fn(train_data: MeshSamples, val_data: Optional[MeshSamples], device, cfg: Mapping[str, Any], seed: int, spine_weight: float = 1.0):
    """The same estimator on a fixed subset of training samples (size = number of validation samples, at most
    ``evaluation.max_train_samples``) and on all validation samples."""
    n_train = min(len(train_data), int(cfg.get("evaluation", {}).get("max_train_samples", 200)), max(len(val_data) if val_data else 50, 1))
    rng = np.random.default_rng(seed + 7)
    train_idx = sorted(rng.choice(len(train_data), size=n_train, replace=False).tolist()) if len(train_data) else []
    keys = tuple(cfg.get("evaluation", {}).get("label_keys", ["vertex_label", "vertex_label_alt"]))

    def validate(model, step: int) -> Dict[str, float]:
        out = {}
        if train_idx:
            out.update({f"train_{k}": v for k, v in evaluate_set(model, train_data, train_idx, device, cfg, spine_weight, keys).items()})
        if val_data is not None and len(val_data):
            out.update({f"val_{k}": v for k, v in evaluate_set(model, val_data, range(len(val_data)), device, cfg, spine_weight, keys).items()})
        model.train()
        return out

    return validate


class _Cycle:
    """Iterable for the training loop: one augmented sample per item, reshuffled every pass."""

    def __init__(self, data: MeshSamples, seed: int):
        self.data, self.rng = data, np.random.default_rng(seed)

    def __iter__(self):
        for i in self.rng.permutation(len(self.data)):
            yield self.data.load(int(i))


def build(cfg: Mapping[str, Any], device):
    from .model import DiffusionNet

    seed = int(cfg["seed"])
    train_rows = select_rows(cfg, "train", seed)
    val_rows = select_rows(cfg, "val", seed) if cfg["data"].get("val") else pd.DataFrame()
    if not len(train_rows):
        raise ValueError("no training samples after the filters")
    train = MeshSamples(train_rows, cfg, augment=True, seed=seed)
    train_eval = MeshSamples(train_rows, cfg, augment=False, seed=seed)
    val = MeshSamples(val_rows, cfg, augment=False, seed=seed) if len(val_rows) else None
    m = cfg["model"]
    model = DiffusionNet(train.in_channels(), 2, width=int(m.get("width", 128)), n_blocks=int(m.get("n_blocks", 4)), dropout=float(m.get("dropout", 0.0)),
                         use_gradients=bool(m.get("use_gradients", True)))
    if m.get("init_checkpoint"):
        import torch

        state = torch.load(m["init_checkpoint"], map_location="cpu", weights_only=False)["state"]
        model.load_state_dict(state["ema"]["model"] if "ema" in state else state["model"])
    return {"model": model.to(device), "train": train, "train_eval": train_eval, "val": val, "train_rows": train_rows, "val_rows": val_rows, "cycle": _Cycle(train, seed)}


def precompute_operators(data: MeshSamples, label: str = "") -> None:
    import time

    started = time.perf_counter()
    for i in range(len(data)):
        s = load_sample(Path(data.paths[i]))
        operators_for(Path(data.paths[i]), s["vertices"], s["faces"], data.k_eig, data.cache_dir)
        if (i + 1) % max(1, len(data) // 10) == 0:
            print(f"  operators {label} {i + 1}/{len(data)} ({time.perf_counter() - started:.0f} s)", flush=True)
