"""Where do two spine segmenters disagree with a reference: at the spine-shaft border or on whole spines?

Motivation (pilot AX, 2026-12-06): on Minnie65 against ``spines/`` the model trained on real labels (R10) beats the model
trained on synthetic branches only (S), on the manual DenSpineEM labels S beats R10 by +0.36 point IoU. Two explanations
predict different error geometry:

* the reference convention: R10 learnt the ``spines/`` border, which may sit at another height on the neck than a manual
  border. Then the errors of R10 against DenSpineEM sit NEAR the reference border (missed necks / bases, small depth),
  and the same shift shows up for S against ``spines/`` on Minnie65 with the opposite sign;
* a data shift (other volumes, other meshing): then the errors are not tied to the border: whole spines missed or
  spurious spine patches far from any reference spine.

Every vertex gets the signed geodesic distance to the reference border along the mesh edges: the depth inside a
reference spine (> 0) or the distance into the shaft (< 0). Errors are profiled over it, and per reference spine
instance the coverage is split into base (depth below ``base_nm``) and the rest. All lengths in nm, areas in nm^2.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp

DEPTH_BINS = (0.0, 100.0, 200.0, 400.0, 800.0, np.inf)       # inside a reference spine
SHAFT_BINS = (0.0, 100.0, 200.0, 400.0, 800.0, np.inf)       # distance from a reference spine into the shaft


def edge_graph(vertices: np.ndarray, faces: np.ndarray) -> sp.csr_matrix:
    """Symmetric sparse graph of the mesh edges weighted by their length (nm)."""
    v, f = np.asarray(vertices, float), np.asarray(faces, np.int64)
    i = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    j = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    w = np.linalg.norm(v[i] - v[j], axis=1)
    g = sp.coo_matrix((w, (i, j)), shape=(len(v), len(v))).tocsr()
    g = g.maximum(g.T)
    g.eliminate_zeros()
    return g.tocsr()


def signed_border_distance(graph: sp.csr_matrix, label: np.ndarray) -> np.ndarray:
    """Geodesic distance (along edges) to the nearest vertex of the other class: + inside the labelled class, - outside.

    The border is midway between neighbouring vertices of different classes, so half of the crossing edge is
    subtracted (a vertex next to the border gets about half an edge, not a full one). NaN where the other class is
    absent from the mesh (component without any spine, or all spine)."""
    from scipy.sparse.csgraph import dijkstra

    lab = np.asarray(label, bool)
    out = np.full(len(lab), np.nan)
    for cls, sign in ((True, 1.0), (False, -1.0)):
        src = np.flatnonzero(~lab if cls else lab)   # distance of class-cls vertices to the other class
        tgt = np.flatnonzero(lab if cls else ~lab)
        if not len(src) or not len(tgt):
            continue
        d = dijkstra(graph, directed=False, indices=src, min_only=True)
        dd = d[tgt]
        # every shortest path ends with one crossing edge, half of which lies beyond the border: subtract half of the
        # median crossing edge (one constant, so the order of the distances is kept)
        cross = graph[tgt][:, src]
        half = 0.5 * float(np.median(cross.data)) if cross.nnz else 0.0
        dd = np.where(np.isfinite(dd), np.maximum(dd - half, 0.0), np.nan)
        out[tgt] = sign * dd
    return out


def binned_profile(pred: np.ndarray, true: np.ndarray, sdist: np.ndarray, mass: np.ndarray,
                   depth_bins: Sequence[float] = DEPTH_BINS, shaft_bins: Sequence[float] = SHAFT_BINS) -> pd.DataFrame:
    """Area sums per distance bin: inside reference spines (``side`` spine: true area and its part predicted spine = covered)
    and in the reference shaft (``side`` shaft: area and its part predicted spine = false)."""
    p, t, m, d = np.asarray(pred, bool), np.asarray(true, bool), np.asarray(mass, float), np.asarray(sdist, float)
    ok = np.isfinite(d)
    rows = []
    for side, mask, bins, val in (("spine", t & ok, depth_bins, d), ("shaft", ~t & ok, shaft_bins, -d)):
        for lo, hi in zip(bins[:-1], bins[1:]):
            sel = mask & (val >= lo) & (val < hi)
            rows.append({"side": side, "lo_nm": lo, "hi_nm": hi, "area": float(m[sel].sum()), "area_pred": float(m[sel & p].sum())})
    return pd.DataFrame(rows)


def instance_table(pred: np.ndarray, true: np.ndarray, sdist: np.ndarray, mass: np.ndarray, adjacency, *,
                   base_nm: float = 200.0, min_vertices: int = 10) -> Dict[str, pd.DataFrame]:
    """Per reference spine: area, depth reach, coverage (all / base / beyond the base); per predicted spine: area, share
    overlapping reference spines, median distance into the reference shaft of its non-overlapping part."""
    from .metrics import instances_from_mask

    p, t, m, d = np.asarray(pred, bool), np.asarray(true, bool), np.asarray(mass, float), np.asarray(sdist, float)
    ti = instances_from_mask(t, adjacency, min_vertices)
    pi = instances_from_mask(p, adjacency, min_vertices)
    trows, prows = [], []
    for k in range(1, int(ti.max()) + 1):
        sel = ti == k
        a = float(m[sel].sum())
        base = sel & (d < base_nm)
        rest = sel & (d >= base_nm)
        trows.append({"area": a, "depth_max_nm": float(np.nanmax(d[sel])) if np.isfinite(d[sel]).any() else np.nan,
                      "coverage": float(m[sel & p].sum()) / a if a > 0 else np.nan,
                      "area_base": float(m[base].sum()), "covered_base": float(m[base & p].sum()),
                      "area_rest": float(m[rest].sum()), "covered_rest": float(m[rest & p].sum())})
    for k in range(1, int(pi.max()) + 1):
        sel = pi == k
        a = float(m[sel].sum())
        out = sel & ~t
        prows.append({"area": a, "overlap": float(m[sel & t].sum()) / a if a > 0 else np.nan,
                      "outside_median_nm": float(np.nanmedian(-d[out])) if out.any() and np.isfinite(d[out]).any() else 0.0})
    return {"true": pd.DataFrame(trows), "pred": pd.DataFrame(prows)}


def sample_diagnostics(sample: Mapping, preds: Mapping[str, np.ndarray], *, label_key: str = "vertex_label",
                       base_nm: float = 200.0, min_vertices: int = 10) -> Dict[str, pd.DataFrame]:
    """Profiles and instance tables of every predictor on one sample (columns ``predictor``)."""
    from .evaluate import vertex_areas
    from .metrics import vertex_adjacency

    v, f = np.asarray(sample["vertices"], float), np.asarray(sample["faces"], np.int64)
    true = np.asarray(sample[label_key]) > 0
    mass = vertex_areas(v, f)
    sd = signed_border_distance(edge_graph(v, f), true)
    adj = vertex_adjacency(len(v), f)
    prof, tins, pins = [], [], []
    for name, pred in preds.items():
        prof.append(binned_profile(pred, true, sd, mass).assign(predictor=name))
        it = instance_table(pred, true, sd, mass, adj, base_nm=base_nm, min_vertices=min_vertices)
        tins.append(it["true"].assign(predictor=name))
        pins.append(it["pred"].assign(predictor=name))
    cat = lambda xs: pd.concat(xs, ignore_index=True) if xs else pd.DataFrame()  # noqa: E731
    return {"profile": cat(prof), "true_instances": cat(tins), "pred_instances": cat(pins),
            "totals": pd.DataFrame([{"area_total": float(mass.sum()), "area_true": float(mass[true].sum())}])}


# ---------------------------------------------------------------- set-level summaries (neuron = unit)
def summarise(profile: pd.DataFrame, true_instances: pd.DataFrame, pred_instances: pd.DataFrame, totals: pd.DataFrame, *,
              missed_below: float = 0.2, false_overlap_below: float = 0.1) -> pd.DataFrame:
    """Pooled numbers per predictor (rows of all samples; every frame carries ``neuron_id`` and ``predictor``):

    * ``cover_<lo>_<hi>``: share of reference spine area at that depth predicted spine;
    * ``false_<lo>_<hi>``: share of reference shaft area at that distance from a spine predicted spine;
    * ``cover_base`` / ``cover_rest``: coverage of the base (depth < base_nm) and of the rest of the reference spines;
    * ``missed_share``: share of reference spines covered below ``missed_below``; ``missed_area_share``: their area share;
    * ``false_inst_per_um2``: predicted spines overlapping reference spines below ``false_overlap_below`` per um^2 of mesh;
    * ``near_error_share``: share of the error area (missed + false) within 200 nm of the reference border."""
    rows = []
    for name, pr in profile.groupby("predictor", sort=False):
        r = {"predictor": name}
        for side, key in (("spine", "cover"), ("shaft", "false")):
            s = pr[pr["side"] == side].groupby(["lo_nm", "hi_nm"])[["area", "area_pred"]].sum().reset_index()
            for x in s.itertuples():
                hi = "inf" if not np.isfinite(x.hi_nm) else f"{x.hi_nm:g}"
                r[f"{key}_{x.lo_nm:g}_{hi}"] = x.area_pred / x.area if x.area > 0 else np.nan
        sp_ = pr[pr["side"] == "spine"]
        sh = pr[pr["side"] == "shaft"]
        miss = (sp_["area"] - sp_["area_pred"])
        fals = sh["area_pred"]
        near_miss = miss[sp_["hi_nm"] <= 200].sum()
        near_false = fals[sh["hi_nm"] <= 200].sum()
        err = miss.sum() + fals.sum()
        r["near_error_share"] = (near_miss + near_false) / err if err > 0 else np.nan
        r["missed_area_frac"] = miss.sum() / sp_["area"].sum() if sp_["area"].sum() > 0 else np.nan
        r["false_area_frac"] = fals.sum() / sh["area"].sum() if sh["area"].sum() > 0 else np.nan
        ti = true_instances[true_instances["predictor"] == name]
        if len(ti):
            r["cover_base"] = ti["covered_base"].sum() / ti["area_base"].sum() if ti["area_base"].sum() > 0 else np.nan
            r["cover_rest"] = ti["covered_rest"].sum() / ti["area_rest"].sum() if ti["area_rest"].sum() > 0 else np.nan
            missed = ti["coverage"] < missed_below
            r["missed_share"] = float(missed.mean())
            r["missed_area_share"] = float(ti.loc[missed, "area"].sum() / ti["area"].sum())
            r["n_true_spines"] = int(len(ti))
        pi = pred_instances[pred_instances["predictor"] == name]
        area_um2 = totals.drop_duplicates("path")["area_total"].sum() * 1e-6 if "path" in totals.columns else totals["area_total"].sum() * 1e-6
        if len(pi) and area_um2 > 0:
            r["false_inst_per_100um2"] = 100.0 * float((pi["overlap"] < false_overlap_below).sum()) / area_um2
            r["n_pred_spines"] = int(len(pi))
        rows.append(r)
    return pd.DataFrame(rows)


def bootstrap(frames: Dict[str, pd.DataFrame], n_boot: int = 1000, seed: int = 0, pairs: Sequence[tuple] = ()) -> Dict[str, pd.DataFrame]:
    """Point summary, 95 % cluster-bootstrap intervals over neurons and paired differences (same resampled neurons)."""
    rng = np.random.default_rng(seed)
    point = summarise(**frames)
    neurons = np.array(sorted(frames["profile"]["neuron_id"].unique()))
    by = {k: {n: g for n, g in f.groupby("neuron_id")} for k, f in frames.items()}
    reps: List[pd.DataFrame] = []
    for b in range(n_boot):
        draw = rng.choice(neurons, len(neurons))
        fb = {}
        for k in frames:
            parts = []
            for j, n in enumerate(draw):
                g = by[k].get(n)
                if g is not None:
                    parts.append(g.assign(path=g["path"] + f"#{j}") if "path" in g.columns else g)
            fb[k] = pd.concat(parts, ignore_index=True) if parts else frames[k].iloc[:0]
        reps.append(summarise(**fb).assign(rep=b))
    rep = pd.concat(reps, ignore_index=True)
    cols = [c for c in point.columns if c != "predictor" and not c.startswith("n_")]
    ci = []
    for name in point["predictor"]:
        rr = rep[rep["predictor"] == name]
        row = {"predictor": name}
        for c in cols:
            row[c] = point.loc[point["predictor"] == name, c].iloc[0]
            row[c + "_lo"], row[c + "_hi"] = np.nanquantile(rr[c], [0.025, 0.975]) if c in rr else (np.nan, np.nan)
        ci.append(row)
    prow = []
    for a, b in pairs:
        ra, rb = rep[rep["predictor"] == a].set_index("rep"), rep[rep["predictor"] == b].set_index("rep")
        pa, pb = point.set_index("predictor").loc[a], point.set_index("predictor").loc[b]
        for c in cols:
            if c not in ra or c not in rb:
                continue
            dlt = (ra[c] - rb[c]).to_numpy(float)
            lo, hi = np.nanquantile(dlt, [0.025, 0.975])
            prow.append({"a": a, "b": b, "metric": c, "diff": float(pa[c] - pb[c]), "lo": lo, "hi": hi})
    return {"summary": pd.DataFrame(ci), "pairs": pd.DataFrame(prow)}


# ---------------------------------------------------------------- moving the predicted border (post-processing)
def shift_border(pred: np.ndarray, sdist_pred: np.ndarray, delta_nm: float) -> np.ndarray:
    """Predicted spine mask with its border moved by ``delta_nm`` along the mesh: ``delta`` > 0 moves it INTO the spine
    (vertices of a predicted spine closer than ``delta`` to the shaft become shaft: a spine is a protrusion, its only
    border with the shaft is at the base, so the base moves up the neck; a predicted spine shallower than ``delta`` is
    removed), ``delta`` < 0 moves it into the shaft (shaft vertices closer than ``|delta|`` to a predicted spine become
    spine). ``sdist_pred`` = ``signed_border_distance(graph, pred)``; where it is NaN (one class only) the mask is kept."""
    p = np.asarray(pred, bool)
    d = np.asarray(sdist_pred, float)
    ok = np.isfinite(d)
    out = p.copy()
    out[ok] = np.where(p[ok], d[ok] >= delta_nm, d[ok] > delta_nm)
    return out
