"""Metrics of spine segmentation on a mesh (the protocol of ``applied-tasks-review.md`` section 2.3).

- area-weighted IoU / Dice of the spine class (vertex weight = lumped vertex area, so a fine and a coarse mesh of the
  same surface give the same number);
- per-spine detection: predicted instances = connected components of predicted spine vertices on the mesh graph (at
  least ``min_vertices``); ground-truth instances = labels > 0; IoU by vertex area; one-to-one Hungarian matching; a
  match with IoU >= ``iou_threshold`` (0.5, as in VSOT and SpineTool2) is a true positive -> precision, recall, F1;
- synapse points (VORTEX): recall = share of "spine" synapses whose nearest vertex is predicted spine, false rate =
  share of "shaft" synapses on predicted spine (independent of any algorithmic labelling).
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import scipy.sparse as sp


def vertex_adjacency(n_vertices: int, faces: np.ndarray):
    f = np.asarray(faces, dtype=np.int64)
    i = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    j = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    a = sp.coo_matrix((np.ones(len(i), dtype=np.int8), (i, j)), shape=(n_vertices, n_vertices)).tocsr()
    return (a + a.T).tocsr()


def instances_from_mask(mask: np.ndarray, adjacency, min_vertices: int = 10) -> np.ndarray:
    """Connected components of the masked vertices (0 = background, 1..K = components of >= ``min_vertices``)."""
    from scipy.sparse.csgraph import connected_components

    mask = np.asarray(mask, bool)
    out = np.zeros(len(mask), dtype=np.int32)
    idx = np.flatnonzero(mask)
    if not len(idx):
        return out
    sub = adjacency[idx][:, idx]
    _, comp = connected_components(sub, directed=False)
    sizes = np.bincount(comp)
    keep = np.flatnonzero(sizes >= min_vertices)
    remap = np.zeros(len(sizes), dtype=np.int32)
    remap[keep] = np.arange(1, len(keep) + 1)
    out[idx] = remap[comp]
    return out


def semantic_scores(pred_spine: np.ndarray, true_spine: np.ndarray, weights: np.ndarray, valid: Optional[np.ndarray] = None) -> Dict[str, float]:
    p, t, w = np.asarray(pred_spine, bool), np.asarray(true_spine, bool), np.asarray(weights, float)
    if valid is not None:
        p, t, w = p[valid], t[valid], w[valid]
    inter, union = float(w[p & t].sum()), float(w[p | t].sum())
    tp, fp, fn = inter, float(w[p & ~t].sum()), float(w[~p & t].sum())
    return {"iou_spine": inter / union if union > 0 else float("nan"), "dice_spine": 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) > 0 else float("nan"),
            "area_true": float(w[t].sum()), "area_pred": float(w[p].sum()), "area_inter": inter, "area_union": union}


def instance_scores(pred_inst: np.ndarray, true_inst: np.ndarray, weights: np.ndarray, iou_threshold: float = 0.5) -> Dict[str, float]:
    from scipy.optimize import linear_sum_assignment

    w = np.asarray(weights, float)
    pi, ti = np.asarray(pred_inst), np.asarray(true_inst)
    p_ids, t_ids = np.unique(pi[pi > 0]), np.unique(ti[ti > 0])
    n_p, n_t = len(p_ids), len(t_ids)
    tp = 0
    matched_iou = []
    if n_p and n_t:
        both = (pi > 0) & (ti > 0)
        pj = np.searchsorted(p_ids, pi[both])
        tj = np.searchsorted(t_ids, ti[both])
        inter = np.zeros((n_p, n_t))
        np.add.at(inter, (pj, tj), w[both])
        ap = np.array([w[pi == k].sum() for k in p_ids])
        at = np.array([w[ti == k].sum() for k in t_ids])
        iou = inter / (ap[:, None] + at[None, :] - inter)
        r, c = linear_sum_assignment(-iou)
        good = iou[r, c] >= iou_threshold
        tp = int(good.sum())
        matched_iou = iou[r, c][good].tolist()
    prec = tp / n_p if n_p else float("nan")
    rec = tp / n_t if n_t else float("nan")
    f1 = 2 * tp / (n_p + n_t) if (n_p + n_t) else float("nan")
    return {"n_pred": n_p, "n_true": n_t, "tp": tp, "precision": prec, "recall": rec, "f1": f1,
            "mean_matched_iou": float(np.mean(matched_iou)) if matched_iou else float("nan")}


def synapse_scores(pred_spine: np.ndarray, vertices: np.ndarray, synapse_xyz: np.ndarray, synapse_spine: np.ndarray) -> Dict[str, float]:
    from scipy.spatial import cKDTree

    if synapse_xyz is None or not len(synapse_xyz):
        return {"n_syn_spine": 0, "n_syn_shaft": 0, "syn_spine_hit": 0, "syn_shaft_hit": 0}
    _, idx = cKDTree(np.asarray(vertices, float)).query(np.asarray(synapse_xyz, float))
    on_spine = np.asarray(pred_spine, bool)[idx]
    s = np.asarray(synapse_spine).astype(bool)
    return {"n_syn_spine": int(s.sum()), "n_syn_shaft": int((~s).sum()), "syn_spine_hit": int((on_spine & s).sum()), "syn_shaft_hit": int((on_spine & ~s).sum())}


def evaluate_prediction(pred_spine: np.ndarray, sample: Dict, weights: np.ndarray, *, label_key: str = "vertex_label", min_vertices: int = 10,
                        iou_threshold: float = 0.5, adjacency=None) -> Dict[str, float]:
    """All metrics of one sample against ``label_key`` (instances) plus the synapse points if the sample has them.
    Vertices with an unknown label (-1) are excluded from the semantic scores."""
    labels = np.asarray(sample[label_key])
    valid = labels >= 0
    adj = adjacency if adjacency is not None else vertex_adjacency(len(labels), sample["faces"])
    out = semantic_scores(pred_spine, labels > 0, weights, valid)
    inst = instance_scores(instances_from_mask(np.asarray(pred_spine, bool) & valid, adj, min_vertices), np.where(valid, labels, 0), weights, iou_threshold)
    out.update({f"inst_{k}": v for k, v in inst.items()})
    if "synapse_xyz" in sample:
        out.update(synapse_scores(pred_spine, sample["vertices"], sample["synapse_xyz"], sample["synapse_spine"]))
    return out


def pool_scores(rows) -> Dict[str, float]:
    """Pool per-sample rows (sums of areas, counts) into set-level numbers (IoU = sum inter / sum union, F1 over all
    instances, synapse recall / false rate over all points)."""
    import pandas as pd

    t = pd.DataFrame(rows)
    out = {}
    if "area_union" in t:
        out["iou_spine"] = float(t["area_inter"].sum() / t["area_union"].sum()) if t["area_union"].sum() > 0 else float("nan")
    if "inst_tp" in t:
        tp, n_p, n_t = t["inst_tp"].sum(), t["inst_n_pred"].sum(), t["inst_n_true"].sum()
        out.update(inst_precision=float(tp / n_p) if n_p else float("nan"), inst_recall=float(tp / n_t) if n_t else float("nan"),
                   inst_f1=float(2 * tp / (n_p + n_t)) if (n_p + n_t) else float("nan"))
    if "n_syn_spine" in t and t["n_syn_spine"].sum() + t["n_syn_shaft"].sum() > 0:
        out.update(syn_recall=float(t["syn_spine_hit"].sum() / max(t["n_syn_spine"].sum(), 1)),
                   syn_false_rate=float(t["syn_shaft_hit"].sum() / max(t["n_syn_shaft"].sum(), 1)),
                   n_syn=int(t["n_syn_spine"].sum() + t["n_syn_shaft"].sum()))
    return out
