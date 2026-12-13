"""Spine "twins" for stage 4 of the evaluation protocol v2 (docs/neuron-model/specs/evaluation-protocol-v2-draft.md, section 4).

For every evaluation neuron a FIXED list of up to ``per_neuron`` of its real spines is drawn (seeded per neuron, so the list of a
neuron does not depend on the other neurons). Every listed spine gets a generated twin with the conditions of its neuron (dataset,
binary and detailed cell type, compartment of its limb) and the SAME neuron id: the generated side has the composition of the real
side by neuron and type, the same size, and the neuron is the unit on both sides (as for T and P, where a generated branch has a
source branch).

Two generators are evaluated from one generation run: ``mogen`` = candidate 0 of every twin; ``mogen_drs`` = the first of the
``n_candidates`` candidates accepted by density-ratio rejection (fitted on the TRAIN part only, see ``choose_accepted``). A twin with
no accepted candidate is kept as missing and counted (``n_without_accepted``): dropping it silently would change the composition.

Noise: candidate k of twin t uses the noise index ``k * CANDIDATE_STRIDE + t`` of ``generate_point_clouds``. A twin's samples do
not depend on how the list is cut into calls, and they do not depend on K: ``mogen`` (candidate 0) is the same spine for every
K, and raising K later only ADDS candidates K..K'-1 (the generation resumes, nothing is redrawn; the acceptance draw u of
``choose_accepted`` is per (seed, twin, candidate), so the first accepted among the old candidates stays the first). Until
2026-12-08 the index was ``t * K + k``, which changed every sample when K changed (no twins had been generated then).
Indices stay below 1 000 003, the seed multiplier of ``generate_point_clouds`` (``seed * 1 000 003 + index``), so two seeds
never share a noise.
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


CANDIDATE_STRIDE = 100_000   # more twins than any list (Minnie65 + H01 train, 30 per neuron: ~20 000)
MAX_CANDIDATES = 10          # 10 * 100 000 = 1 000 000 < 1 000 003


def noise_index(twin_id: np.ndarray, candidate: np.ndarray, n_candidates: Optional[int] = None) -> np.ndarray:
    """Noise index of candidate ``candidate`` of twin ``twin_id``; independent of the number of candidates (the argument is
    only checked)."""
    t = np.asarray(twin_id, dtype=np.int64)
    k = np.asarray(candidate, dtype=np.int64)
    if t.size and (t.min() < 0 or t.max() >= CANDIDATE_STRIDE):
        raise ValueError(f"twin ids must lie in [0, {CANDIDATE_STRIDE})")
    top = max(int(k.max()) + 1 if k.size else 0, int(n_candidates or 0))
    if top > MAX_CANDIDATES or (k.size and k.min() < 0):
        raise ValueError(f"at most {MAX_CANDIDATES} candidates per twin")
    return k * CANDIDATE_STRIDE + t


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


def _digits(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values.astype(str).str.extract(r"(\d+)")[0], errors="coerce").fillna(-1).astype(np.int64).astype(str)


def twin_spine_key(dataset: pd.Series, neuron: pd.Series, limb: pd.Series, branch: pd.Series, spine: pd.Series) -> pd.Series:
    """Format-free key of a spine: dataset kind / raw neuron id / limb, branch and spine NUMBERS. The twin list (stage-8 tables:
    limb as a number, branch maybe a float) and a preprocessing manifest (``limb_003``, ``branch_012``, ``spine_007``) name the
    same spine differently."""
    from ..metadata import dataset_kind

    kind = dataset.astype(str).map(dataset_kind)
    return kind + "/" + neuron.astype(str) + "/" + _digits(limb) + "/" + _digits(branch) + "/" + _digits(spine)


def match_manifest(twins: pd.DataFrame, manifest: pd.DataFrame,
                   columns: Sequence[str] = ("spine_key", "local_sealed_mesh_path", "pointcloud_8192_path")) -> pd.DataFrame:
    """Twin list + the manifest paths of its real spines (left join: a listed spine absent from the manifest keeps NaN paths and is
    reported by the caller, never silently dropped)."""
    t = twins.assign(_k=twin_spine_key(twins["dataset"], twins["raw_neuron_id"], twins["limb_id"], twins["branch_id"], twins["spine_id"]))
    m = manifest.assign(_k=twin_spine_key(manifest["dataset"], manifest["neuron_id"], manifest["limb_id"], manifest["branch_id"], manifest["spine_id"]))
    m = m[["_k", *[c for c in columns if c in m.columns]]].drop_duplicates("_k")
    return t.merge(m, on="_k", how="left").drop(columns="_k")


def twin_morphometrics(folder, workers: int = 1) -> pd.DataFrame:
    """Every sample listed in ``<folder>/twins.parquet`` with the morphometrics of its postprocessed mesh (base found by
    ``DownFacingCapFinder``, as ``evaluate_generators.py``; cached next to the meshes), ``valid`` and ``mesh_present``. Used for the
    generated candidates (select_spine_twins.py) and for the reconstruction floor (make_twin_floor.py), so both sides are measured
    by the same code."""
    from pathlib import Path

    from .evaluation.attachment import DownFacingCapFinder
    from .evaluation.inputs import load_generated_set
    from .evaluation.morphometrics import cached_generated_morphometrics

    folder = Path(folder)
    table = pd.read_parquet(folder / "twins.parquet")
    meshes, reports, ids = load_generated_set(folder, "postprocessed")
    m = cached_generated_morphometrics(folder, "postprocessed", meshes, ids, attachment_finder=DownFacingCapFinder(), compute_chords=False,
                                       workers=workers)
    m["valid"] = [bool(r.get("is_valid")) for r in reports]
    m["sample_index"] = [int(str(i).split("_")[-1]) for i in m["sample_id"]]
    out = table.merge(m, on="sample_index", how="left")
    out["mesh_present"] = out["mesh_present"].fillna(False).astype(bool)
    missing = int((~out["sample_index"].isin(m["sample_index"])).sum())
    if missing:
        print(f"  {folder.name}: {missing} listed samples have no folder yet (generation not finished?)", flush=True)
    return out


__all__ = ["CANDIDATE_STRIDE", "MAX_CANDIDATES", "TWIN_COLUMNS", "choose_accepted", "fit_selectors", "make_twin_list", "match_manifest", "noise_index", "score_with", "twin_conditions", "twin_morphometrics", "twin_spine_key"]


# ---- integrity of a generated sample folder (2026-12-13: the Windows machine lost power in the middle of chain BE) ----
# write_mogen_sample writes the postprocessed mesh, then mesh_validation_postprocessed.json; each file through .tmp + replace,
# but after a power loss NTFS can keep a renamed file whose data never reached the disk (zero length or zeros).
SAMPLE_REQUIRED = ("generated_pointcloud.ply", "generated_mesh_postprocessed.off", "mesh_validation_postprocessed.json")


def sample_complete(folder) -> bool:
    """Cheap resume test: every file of SAMPLE_REQUIRED exists and is not empty."""
    from pathlib import Path
    d = Path(folder)
    for name in SAMPLE_REQUIRED:
        p = d / name
        try:
            if p.stat().st_size <= 0:
                return False
        except OSError:
            return False
    return True


def _check_ply(path) -> Optional[str]:
    data = path.read_bytes()
    end = data.find(b"end_header\n")
    if not data.startswith(b"ply\n") or end < 0:
        return "ply header"
    header = data[:end].decode("ascii", "replace").split("\n")
    n = next((int(line.split()[2]) for line in header if line.startswith("element vertex")), None)
    n_props = sum(1 for line in header if line.startswith("property float"))
    if n is None or n_props == 0:
        return "ply header"
    if len(data) - (end + len(b"end_header\n")) != n * n_props * 4:
        return "ply length"
    body = np.frombuffer(data, dtype="<f4", offset=end + len(b"end_header\n"))
    if not np.isfinite(body).all():
        return "ply values"
    return None


def _check_off(path) -> Optional[str]:
    text = path.read_bytes()
    if b"\x00" in text:
        return "off zeros"
    lines = [line for line in text.decode("utf-8", "replace").splitlines() if line.strip() and not line.startswith("#")]
    if not lines or not lines[0].strip().startswith("OFF"):
        return "off header"
    head = lines[0].split()[1:] or lines[1].split()
    start = 1 if len(lines[0].split()) > 1 else 2
    try:
        nv, nf = int(head[0]), int(head[1])
    except (IndexError, ValueError):
        return "off counts"
    if nv <= 0 or nf <= 0 or len(lines) < start + nv + nf:
        return "off truncated"
    last = lines[start + nv + nf - 1].split()
    if len(last) < 4 or int(last[0]) != len(last) - 1:
        return "off last face"
    return None


def check_sample(folder) -> Optional[str]:
    """Deep test of one sample folder: None if intact, else the reason (missing / empty file, truncated mesh or point cloud,
    unreadable JSON)."""
    import json
    from pathlib import Path
    d = Path(folder)
    for name in SAMPLE_REQUIRED:
        p = d / name
        if not p.exists():
            return f"missing {name}"
        if p.stat().st_size <= 0:
            return f"empty {name}"
    try:
        for p in d.glob("*.json"):
            json.loads(p.read_text(encoding="utf-8"))
        reason = _check_ply(d / "generated_pointcloud.ply") or _check_off(d / "generated_mesh_postprocessed.off")
        if reason is None and (d / "generated_mesh_raw.off").exists():
            reason = _check_off(d / "generated_mesh_raw.off")
    except (ValueError, UnicodeDecodeError, OSError) as exc:
        return f"unreadable: {type(exc).__name__}: {exc}"[:200]
    return reason
