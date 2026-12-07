"""Moving the predicted spine-shaft border by a fixed geodesic distance, with the distance chosen on held-out data.

Motivation (pilot AX, step AX8): the model trained on synthetic branches only (S) finds almost every manually labelled
spine of DenSpineEM, but continues the spine into the shaft (48 % of the shaft area within 100 nm of a spine, 16 % at
100-200 nm labelled spine). The models trained on ``spines/`` (R10) set the base too high (Minnie65: base covered 0.61,
the rest 0.90). Both are systematic offsets of the border along the mesh, which a post-processing step can remove:
``shift_border`` moves the border of every predicted spine by delta nm (delta > 0 towards the head, < 0 into the shaft).

delta is a free parameter, so it must not be chosen on the data that score it. Rule (fixed before the run):
* the neurons / dendrites are split into K folds (fixed seed); for every fold the delta of the grid maximising the
  selection metric (default: point IoU of DenSpineEM, the AX7 metric) on the OTHER folds is applied to this fold
  (ties: the smaller |delta|);
* the cross-fitted score pools the held-out folds, each at its own delta, and is compared with delta = 0 on the same
  samples (paired cluster bootstrap over neurons);
* the delta for use elsewhere (transfer to Minnie65) is the one chosen on ALL neurons by the same rule.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .boundary import edge_graph, shift_border, signed_border_distance
from .evaluate import _pooled, score_sample, vertex_areas
from .metrics import vertex_adjacency
from .samples import load_sample

DEFAULT_DELTAS = (-150.0, -100.0, -50.0, 0.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0)


def border_rows(paths: Sequence[str], neurons: Sequence[str], predictions: Mapping[str, Mapping[str, np.ndarray]], references: Sequence[str],
                deltas: Sequence[float] = DEFAULT_DELTAS, min_vertices: int = 10, iou_threshold: float = 0.5, progress=None) -> pd.DataFrame:
    """One row per (sample, predictor, delta, reference) with the per-sample scores of the shifted mask."""
    rows = []
    for k, (path, neuron) in enumerate(zip(paths, neurons), 1):
        s = load_sample(Path(path))
        v, f = np.asarray(s["vertices"], float), np.asarray(s["faces"], np.int64)
        mass, adj, graph = vertex_areas(v, f), vertex_adjacency(len(v), f), edge_graph(v, f)
        for name, preds in predictions.items():
            pred = np.asarray(preds[path], bool)
            sd = signed_border_distance(graph, pred)
            for delta in deltas:
                q = shift_border(pred, sd, float(delta))
                for ref in references:
                    r = score_sample(s, q, ref, mass, adj, min_vertices, iou_threshold)
                    if r is not None:
                        rows.append({"path": path, "neuron_id": str(neuron), "predictor": name, "delta_nm": float(delta), "reference": ref,
                                     "spine_area_share": float(mass[q].sum() / mass.sum()) if mass.sum() > 0 else np.nan, **r})
        if progress is not None and k % 100 == 0:
            progress(f"  {k}/{len(paths)}")
    return pd.DataFrame(rows)


def curve(rows: pd.DataFrame) -> pd.DataFrame:
    """Pooled metrics per (predictor, reference, delta) over all samples (descriptive)."""
    out = []
    for (pred, ref, d), g in rows.groupby(["predictor", "reference", "delta_nm"]):
        out.append({"predictor": pred, "reference": ref, "delta_nm": d, "n_samples": g["path"].nunique(), **_pooled(g)})
    return pd.DataFrame(out)


def choose_delta(rows: pd.DataFrame, predictor: str, reference: str, metric: str, neurons: Optional[set] = None, maximise: bool = True) -> float:
    """delta of the grid with the best pooled ``metric`` on these neurons (ties: smaller |delta|)."""
    g = rows[(rows["predictor"] == predictor) & (rows["reference"] == reference)]
    if neurons is not None:
        g = g[g["neuron_id"].isin(neurons)]
    best, best_val = 0.0, None
    for d in sorted(g["delta_nm"].unique(), key=lambda x: (abs(x), x)):
        val = _pooled(g[g["delta_nm"] == d]).get(metric, np.nan)
        if not np.isfinite(val):
            continue
        if best_val is None or (val > best_val + 1e-12 if maximise else val < best_val - 1e-12):
            best, best_val = float(d), val
    return best


def fold_of(neurons: Sequence[str], k: int, seed: int) -> Dict[str, int]:
    names = np.array(sorted(set(neurons)))
    perm = np.random.default_rng(seed).permutation(len(names))
    return {str(names[i]): int(j % k) for j, i in enumerate(perm)}


def cross_fit(rows: pd.DataFrame, predictor: str, select_ref: str, select_metric: str, k: int = 2, seed: int = 0, maximise: bool = True) -> Dict[str, object]:
    """Per fold the delta chosen on the other folds; returns the chosen deltas, the delta on all neurons and the
    cross-fitted rows (every held-out sample at the delta of its fold, all references)."""
    g = rows[rows["predictor"] == predictor]
    folds = fold_of(g["neuron_id"].tolist(), k, seed)
    chosen, parts = {}, []
    for j in range(k):
        train = {n for n, f in folds.items() if f != j}
        held = {n for n, f in folds.items() if f == j}
        d = choose_delta(g, predictor, select_ref, select_metric, train, maximise)
        chosen[j] = d
        parts.append(g[g["neuron_id"].isin(held) & (g["delta_nm"] == d)])
    return {"fold_deltas": chosen, "delta_all": choose_delta(g, predictor, select_ref, select_metric, None, maximise),
            "crossfit_rows": pd.concat(parts, ignore_index=True) if parts else g.iloc[:0], "folds": folds}


def paired_against_zero(fitted: pd.DataFrame, rows: pd.DataFrame, predictor: str, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Pooled metric of the cross-fitted (or fixed-delta) rows minus delta = 0 on the same samples, per reference, with a
    paired 95 % cluster bootstrap over neurons."""
    zero = rows[(rows["predictor"] == predictor) & (rows["delta_nm"] == 0.0)]
    rng = np.random.default_rng(seed)
    out = []
    for ref, a in fitted.groupby("reference"):
        b = zero[(zero["reference"] == ref) & zero["path"].isin(set(a["path"]))]
        if not len(b):
            continue
        neurons = np.array(sorted(a["neuron_id"].unique()))
        bya, byb = {n: x for n, x in a.groupby("neuron_id")}, {n: x for n, x in b.groupby("neuron_id")}
        pa, pb = _pooled(a), _pooled(b)
        diffs: Dict[str, List[float]] = {m: [] for m in pa if m in pb}
        for _ in range(n_boot):
            pick = rng.choice(neurons, len(neurons))
            qa = _pooled(pd.concat([bya[n] for n in pick], ignore_index=True))
            qb = _pooled(pd.concat([byb[n] for n in pick if n in byb], ignore_index=True)) if any(n in byb for n in pick) else {}
            for m in diffs:
                diffs[m].append(qa.get(m, np.nan) - qb.get(m, np.nan))
        for m, v in diffs.items():
            arr = np.asarray(v, float)
            lo, hi = np.nanpercentile(arr, [2.5, 97.5]) if np.isfinite(arr).any() else (np.nan, np.nan)
            out.append({"predictor": predictor, "reference": ref, "metric": m, "value": pa[m], "value_zero": pb[m], "diff": pa[m] - pb[m],
                        "lo": float(lo), "hi": float(hi), "n_neurons": len(neurons), "n_samples": int(a["path"].nunique())})
    return pd.DataFrame(out)
