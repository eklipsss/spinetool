"""Evaluation of spine segmenters on a fixed set of samples, with the neuron as the unit (pilot P1.4-P1.5).

A *predictor* gives a spine mask per sample: a trained run (``run:<dir>``; checkpoint ``latest`` by default, the rule
of the pilot) or a stored labelling (``label:<key>``, e.g. ``label:vertex_label`` = ``spines/``, ``label:vertex_label_alt``
= NEURD), so the algorithmic labellings and the models are scored by the same code against the same references:

- a labelling (``vertex_label`` / ``vertex_label_alt``): area IoU of the spine class and per-spine F1 (IoU >= 0.5);
- the VORTEX synapse points (independent, manual): recall of "spine" synapses and false rate on "shaft" synapses;
- ``points``: the labelled points of an external set (DenSpineEM ``eval_xyz`` / ``eval_label``), each taking the prediction
  of its nearest vertex: the point IoU of the spine class as reported by Gu et al. 2025.

Set-level numbers are pooled over samples (sums of areas / counts). Confidence intervals: cluster bootstrap over neurons
(all samples of a resampled neuron enter together). A pair of predictors is compared PAIRED: the same resampled neurons
for both, so the shared neuron-to-neuron variation cancels in the difference.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .metrics import evaluate_prediction, pool_scores, vertex_adjacency
from .samples import load_sample

POOLED = ("iou_spine", "inst_precision", "inst_recall", "inst_f1", "syn_recall", "syn_false_rate")


def load_run_model(run_dir: Path, checkpoint: str = "latest", device=None):
    """(model, cfg) of a segmentation run; EMA weights if present."""
    import json

    import torch

    from ..spine_generation.experiment.checkpoint import CheckpointManager
    from ..spine_generation.experiment.run import open_run
    from .model import DiffusionNet

    run = open_run(Path(run_dir))
    cfg = run.load_config()
    mc = json.loads((run.root / "model_config.json").read_text(encoding="utf-8"))
    model = DiffusionNet(**mc)
    state = CheckpointManager(run.checkpoints).load(checkpoint, restore_rng=False)["state"]
    model.load_state_dict(state["ema"]["model"] if "ema" in state else state["model"])
    return model.to(device or "cpu").eval(), cfg


def run_predictions(run_dir: Path, paths: Sequence[str], device=None, checkpoint: str = "latest", operator_cache: Optional[str] = None) -> Dict[str, np.ndarray]:
    import torch

    from .train import MeshSamples, forward

    model, cfg = load_run_model(run_dir, checkpoint, device)
    if operator_cache is not None:
        cfg = {**cfg, "data": {**cfg["data"], "operator_cache": operator_cache}}
    data = MeshSamples(pd.DataFrame({"abs_path": list(paths)}), cfg, augment=False)
    out = {}
    with torch.no_grad():
        for i, p in enumerate(paths):
            item = data.load(i)
            logits, _ = forward(model, item, device or "cpu")
            out[p] = (logits.argmax(dim=1) == 1).cpu().numpy()
    return out


def score_sample(s: Mapping, pred: np.ndarray, ref: str, mass: np.ndarray, adj, min_vertices: int = 10, iou_threshold: float = 0.5) -> Optional[Dict[str, Any]]:
    """Scores of one predicted spine mask on one sample against one reference (None: the sample has no such reference).
    ``ref``: a labelling key, ``synapse`` (the VORTEX points only) or ``points`` (labelled points of an external set)."""
    if ref == "points":  # labelled points of an external set (DenSpineEM): the point IoU of Gu et al. 2025
        if "eval_xyz" not in s:
            return None
        from scipy.spatial import cKDTree

        from .metrics import semantic_scores

        _, nearest = cKDTree(np.asarray(s["vertices"], float)).query(np.asarray(s["eval_xyz"], float))
        return semantic_scores(np.asarray(pred, bool)[nearest], np.asarray(s["eval_label"]) > 0, np.ones(len(nearest)))
    if ref == "synapse":
        if "synapse_xyz" not in s:
            return None
        r = evaluate_prediction(pred, {**s, "vertex_label": np.zeros(len(pred), int)}, mass, adjacency=adj, min_vertices=min_vertices)
        return {k: v for k, v in r.items() if k.startswith(("n_syn", "syn_"))}
    if ref in s:
        return evaluate_prediction(pred, {k: v for k, v in s.items() if not k.startswith("synapse")}, mass, label_key=ref, adjacency=adj,
                                   min_vertices=min_vertices, iou_threshold=iou_threshold)
    return None


def per_sample_rows(paths: Sequence[str], neurons: Sequence[str], predictions: Mapping[str, Mapping[str, np.ndarray]], references: Sequence[str],
                    operator_cache: Optional[str] = None, k_eig: int = 128, min_vertices: int = 10, iou_threshold: float = 0.5) -> pd.DataFrame:
    """One row per (sample, predictor, reference); reference ``synapse`` = the VORTEX points only."""
    rows = []
    for path, neuron in zip(paths, neurons):
        s = load_sample(Path(path))
        mass = vertex_areas(s["vertices"], s["faces"])  # the same weights for every predictor (no eigen solve needed)
        adj = vertex_adjacency(len(s["vertices"]), s["faces"])
        for name, preds in predictions.items():
            for ref in references:
                r = score_sample(s, preds[path], ref, mass, adj, min_vertices, iou_threshold)
                if r is not None:
                    rows.append({"path": path, "neuron_id": str(neuron), "predictor": name, "reference": ref, **r})
    return pd.DataFrame(rows)


def vertex_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Barycentric lumped vertex areas (one third of the incident face areas), nm^2."""
    v, f = np.asarray(vertices, float), np.asarray(faces, np.int64)
    a = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    out = np.zeros(len(v))
    for k in range(3):
        np.add.at(out, f[:, k], a / 3.0)
    return out


def label_predictions(paths: Sequence[str], key: str) -> Dict[str, np.ndarray]:
    out = {}
    for p in paths:
        s = load_sample(Path(p))
        if key not in s:
            raise KeyError(f"{p}: no {key}")
        out[p] = np.asarray(s[key]) > 0
    return out


def border_delta(value: str, base: str) -> float:
    """delta (nm) of a border shift: a number, or ``chosen.json`` of ``calibrate_spine_border.py`` (the delta chosen on
    all its neurons for predictor ``base``; ``<file>#<name>`` takes another predictor of that file)."""
    try:
        return float(value)
    except ValueError:
        pass
    import json

    file, _, key = value.partition("#")
    chosen = json.loads(Path(file).read_text(encoding="utf-8"))["chosen"]
    key = key or base
    if key not in chosen:
        raise KeyError(f"{file}: no predictor {key!r} (has {sorted(chosen)})")
    return float(chosen[key]["delta_all"])


def shifted_predictions(paths: Sequence[str], preds: Mapping[str, np.ndarray], delta_nm: float) -> Dict[str, np.ndarray]:
    """The predicted masks with their spine border moved by ``delta_nm`` along the mesh (``boundary.shift_border``:
    > 0 towards the head, < 0 into the shaft), as a new predictor scored by the same code."""
    from .boundary import edge_graph, shift_border, signed_border_distance

    out = {}
    for p in paths:
        s = load_sample(Path(p))
        pred = np.asarray(preds[p], bool)
        graph = edge_graph(np.asarray(s["vertices"], float), np.asarray(s["faces"], np.int64))
        out[p] = shift_border(pred, signed_border_distance(graph, pred), float(delta_nm))
    return out


def _pooled(t: pd.DataFrame) -> Dict[str, float]:
    """Pooled metrics of the rows; columns that are empty for these rows (another reference) are dropped first."""
    if not len(t):
        return {}
    t = t.dropna(axis=1, how="all")
    return {k: v for k, v in pool_scores(t.to_dict(orient="records")).items() if k in POOLED}


def bootstrap_summary(rows: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Pooled metrics per (predictor, reference) with a 95 % cluster-bootstrap interval over neurons."""
    rng = np.random.default_rng(seed)
    out = []
    for (pred, ref), g in rows.groupby(["predictor", "reference"]):
        neurons = np.array(sorted(g["neuron_id"].unique()))
        by = {n: gg for n, gg in g.groupby("neuron_id")}
        point = _pooled(g)
        boots = {k: [] for k in point}
        for _ in range(n_boot):
            pick = rng.choice(neurons, size=len(neurons), replace=True)
            b = _pooled(pd.concat([by[n] for n in pick], ignore_index=True))
            for k in point:
                boots[k].append(b.get(k, np.nan))
        for k, v in point.items():
            arr = np.asarray(boots[k], float)
            lo, hi = (np.nanpercentile(arr, [2.5, 97.5]) if np.isfinite(arr).any() else (np.nan, np.nan))
            out.append({"predictor": pred, "reference": ref, "metric": k, "value": v, "lo": float(lo), "hi": float(hi), "n_neurons": len(neurons), "n_samples": int(g["path"].nunique())})
    return pd.DataFrame(out)


def paired_difference(rows: pd.DataFrame, a: str, b: str, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """a - b of every pooled metric per reference, on the samples both scored, paired cluster bootstrap over neurons."""
    rng = np.random.default_rng(seed)
    out = []
    for ref, g in rows.groupby("reference"):
        ga, gb = g[g["predictor"] == a], g[g["predictor"] == b]
        common = sorted(set(ga["path"]) & set(gb["path"]))
        ga, gb = ga[ga["path"].isin(common)], gb[gb["path"].isin(common)]
        if not len(ga):
            continue
        neurons = np.array(sorted(ga["neuron_id"].unique()))
        bya, byb = {n: x for n, x in ga.groupby("neuron_id")}, {n: x for n, x in gb.groupby("neuron_id")}
        pa, pb = _pooled(ga), _pooled(gb)
        diffs = {k: [] for k in pa if k in pb}
        for _ in range(n_boot):
            pick = rng.choice(neurons, size=len(neurons), replace=True)
            qa = _pooled(pd.concat([bya[n] for n in pick], ignore_index=True))
            qb = _pooled(pd.concat([byb[n] for n in pick], ignore_index=True))
            for k in diffs:
                diffs[k].append(qa.get(k, np.nan) - qb.get(k, np.nan))
        for k, v in diffs.items():
            arr = np.asarray(v, float)
            lo, hi = np.nanpercentile(arr, [2.5, 97.5]) if np.isfinite(arr).any() else (np.nan, np.nan)
            p = float(2 * min((arr <= 0).mean(), (arr >= 0).mean())) if np.isfinite(arr).any() else np.nan
            out.append({"a": a, "b": b, "reference": ref, "metric": k, "diff": pa[k] - pb[k], "lo": float(lo), "hi": float(hi), "p_boot": min(p, 1.0),
                        "n_neurons": len(neurons), "n_samples": len(common)})
    return pd.DataFrame(out)


def summary_markdown(summary: pd.DataFrame, pairs: Optional[pd.DataFrame] = None) -> str:
    lines = ["# Сегментация шипиков: оценка на общей выборке", "",
             "Интервалы — 95 % кластерный бутстрэп по нейронам. Эталоны: `vertex_label` (`spines/`), `vertex_label_alt` (NEURD), `synapse` (VORTEX, ручная разметка синапсов).", ""]
    for ref, g in summary.groupby("reference"):
        lines += [f"## Эталон `{ref}`", "", "| предсказатель | " + " | ".join(m for m in POOLED if m in set(g["metric"])) + " |",
                  "|---|" + "---|" * len([m for m in POOLED if m in set(g["metric"])])]
        for pred, gg in g.groupby("predictor"):
            cells = []
            for m in POOLED:
                r = gg[gg["metric"] == m]
                if len(r):
                    r = r.iloc[0]
                    cells.append(f"{r['value']:.3f} [{r['lo']:.3f}; {r['hi']:.3f}]")
            lines.append(f"| {pred} | " + " | ".join(cells) + " |")
        lines.append("")
    if pairs is not None and len(pairs):
        lines += ["## Парные разности", "", "| a − b | эталон | метрика | разность [95 %] | p |", "|---|---|---|---|---|"]
        for _, r in pairs.iterrows():
            lines.append(f"| {r['a']} − {r['b']} | {r['reference']} | {r['metric']} | {r['diff']:+.3f} [{r['lo']:+.3f}; {r['hi']:+.3f}] | {r['p_boot']:.3f} |")
    return "\n".join(lines) + "\n"
