"""Spine "twins" for stage 4 of the evaluation protocol v2 (docs/neuron-model/specs/evaluation-protocol-v2-draft.md, section 4).

For every evaluation neuron a FIXED list of up to ``per_neuron`` of its real spines is drawn (seeded per neuron, so the list of a
neuron does not depend on the other neurons). Every listed spine gets a generated twin with the conditions of its neuron (dataset,
binary and detailed cell type, compartment of its limb) and the SAME neuron id: the generated side has the composition of the real
side by neuron and type, the same size, and the neuron is the unit on both sides (as for T and P, where a generated branch has a
source branch).

Two generators are evaluated from one generation run: ``mogen`` = candidate 0 of every twin; ``mogen_drs`` = the first of the
``n_candidates`` candidates accepted by density-ratio rejection (fitted on the TRAIN part only, see ``choose_accepted``). A twin with
no accepted candidate is kept as missing and counted (``n_without_accepted``): dropping it silently would change the composition.

Noise: candidate k of twin t uses the noise index ``t * n_candidates + k`` of ``generate_point_clouds``, so a twin's samples do not
depend on how the list is cut into calls, and ``mogen`` of K = 1 and K = 4 runs is the same spine.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

TWIN_COLUMNS = ["twin_id", "dataset", "neuron_id", "raw_neuron_id", "limb_id", "branch_id", "spine_id", "cell_type", "cell_type_binary",
                "compartment"]
SPECIES = {"minnie65": "mouse", "labid": "mouse", "h01": "human"}
MICROSCOPY = {"minnie65": "electron", "h01": "electron", "labid": "confocal"}


def _neuron_seed(seed: int, neuron: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}/{neuron}".encode("utf-8")).digest()[:8], "little")


def make_twin_list(spines: pd.DataFrame, neurons: Sequence[str], *, per_neuron: int = 30, seed: int = 0) -> pd.DataFrame:
    """``spines``: tidy spine frame (``global_report.datasets.load_spine_frame``: ``neuron_id`` = ``<dataset>:<raw id>``, limb, branch,
    spine, cell types, compartment). ``neurons``: raw ids of the evaluation part. Up to ``per_neuron`` spines per neuron, all of a
    neuron with fewer; neurons sorted, spines sorted by key inside a neuron, ``twin_id`` = row number."""
    s = spines.copy()
    s["raw_neuron_id"] = s["neuron_id"].astype(str).str.split(":", n=1).str[1]
    s = s[s["raw_neuron_id"].isin({str(n) for n in neurons})]
    parts = []
    for neuron, g in sorted(s.groupby("neuron_id", sort=False), key=lambda kv: str(kv[0])):
        g = g.sort_values(["limb_id", "branch_id", "spine_id"]).reset_index(drop=True)
        if len(g) > per_neuron:
            rng = np.random.default_rng(_neuron_seed(seed, str(neuron)))
            g = g.iloc[np.sort(rng.choice(len(g), per_neuron, replace=False))]
        parts.append(g)
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=TWIN_COLUMNS)
    out["twin_id"] = np.arange(len(out))
    return out[[c for c in TWIN_COLUMNS if c in out.columns]]


def twin_conditions(twins: pd.DataFrame, blocks: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """One column per condition block of ``conditioning.DEFAULT_BLOCKS`` (values of the twin's neuron); blocks not in ``blocks``
    (None = all) are left unknown."""
    kind = twins["dataset"].astype(str)
    cond = pd.DataFrame({"species": kind.map(SPECIES), "source": kind, "microscopy": kind.map(MICROSCOPY), "health": "healthy",
                         "cell_type_binary": twins["cell_type_binary"], "compartment": twins["compartment"], "cell_type": twins["cell_type"]},
                        index=twins.index)
    if blocks is not None:
        cond = cond[[c for c in cond.columns if c in set(blocks)]]
    return cond


def noise_index(twin_id: np.ndarray, candidate: np.ndarray, n_candidates: int) -> np.ndarray:
    return np.asarray(twin_id, dtype=np.int64) * int(n_candidates) + np.asarray(candidate, dtype=np.int64)


def choose_accepted(candidates: pd.DataFrame, accept_prob: np.ndarray, *, seed: int = 0) -> pd.DataFrame:
    """``candidates``: one row per (``twin_id``, ``candidate``); ``accept_prob``: the selector's acceptance probability of every row
    (NaN = metrics missing, never accepted). Per twin the FIRST candidate (by ``candidate``) with u < a, u ~ U(0, 1) drawn from
    (seed, twin, candidate) - a fixed sequence of trials, as sequential rejection sampling would make. Returns one row per twin:
    ``chosen_candidate`` (NaN = none accepted), ``n_tried``."""
    c = candidates[["twin_id", "candidate"]].copy()
    c["a"] = np.asarray(accept_prob, dtype=float)
    c["u"] = [np.random.default_rng([int(seed), int(t), int(k)]).random() for t, k in zip(c["twin_id"], c["candidate"])]
    c["ok"] = np.isfinite(c["a"]) & (c["u"] < c["a"])
    rows = []
    for t, g in c.sort_values(["twin_id", "candidate"]).groupby("twin_id", sort=True):
        hit = g[g["ok"]]
        if len(hit):
            k = int(hit["candidate"].iloc[0])
            rows.append({"twin_id": int(t), "chosen_candidate": k, "n_tried": int((g["candidate"] <= k).sum())})
        else:
            rows.append({"twin_id": int(t), "chosen_candidate": np.nan, "n_tried": int(len(g))})
    return pd.DataFrame(rows)


def fit_selectors(real: pd.DataFrame, generated: pd.DataFrame, *, by: Optional[str] = None, metrics: Optional[Sequence[str]] = None,
                  seed: int = 0, min_rows: int = 200) -> Dict[Any, Any]:
    """Density-ratio selectors (``evaluation.density_ratio.DensityRatioSelector``): one pooled (``by`` None) or one per value of
    ``by`` (e.g. ``cell_type_binary``: the ratio p_real(x | c) / p_gen(x | c) of a conditional generator; a pooled selector would
    correct toward the marginal and could erase the difference between the types). A value with fewer than ``min_rows`` rows on
    either side falls back to the pooled selector (key None)."""
    from .evaluation.density_ratio import METRICS, DensityRatioSelector

    metrics = list(metrics or METRICS)
    out = {None: DensityRatioSelector(metrics=metrics, seed=seed).fit(real, generated)}
    if by is not None:
        for value in sorted(set(real[by].dropna().astype(str)) & set(generated[by].dropna().astype(str))):
            r, g = real[real[by].astype(str) == value], generated[generated[by].astype(str) == value]
            if len(r) >= min_rows and len(g) >= min_rows:
                out[value] = DensityRatioSelector(metrics=metrics, seed=seed).fit(r, g)
    return out


def score_with(selectors: Mapping[Any, Any], frame: pd.DataFrame, by: Optional[str] = None) -> np.ndarray:
    """Acceptance probability of every row with the selector of its ``by`` value (pooled when that value has none). A row whose
    metrics cannot be scored (no mesh, no attachment found) gets the selector's mean acceptance, as ``DensityRatioSelector.accept``
    does: failures stay in the selected set at the rate the selection keeps samples, they are not silently dropped."""
    out = np.full(len(frame), np.nan)
    keys = frame[by].astype(str).to_numpy() if by is not None else np.array([None] * len(frame), dtype=object)
    for key in set(keys.tolist()):
        mask = keys == key
        sel = selectors.get(key, selectors[None])
        a = sel.score(frame[mask])
        out[mask] = np.where(np.isfinite(a), a, sel.mean_accept_)
    return out


__all__ = ["TWIN_COLUMNS", "choose_accepted", "fit_selectors", "make_twin_list", "noise_index", "score_with", "twin_conditions"]
