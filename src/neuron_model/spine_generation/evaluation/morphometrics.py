"""Morphometric tables for evaluation: real spines (from preprocessing) and generated meshes.

Both go through ``src/neuron_model/spine_morphometrics.py`` - the very code preprocessing
stage 8 uses - as the spec requires ("теми же метриками, что и для реальных данных").

Generated meshes have no stage-1 attachment region. ``attachment_finder(mesh)`` (step E,
``attachment.DownFacingCapFinder``) returns an ``AttachmentRegion`` (centre, cap area,
loop area) or ``None``; without it the 8 attachment-dependent metrics are NaN and only
Volume / ConvexHullVolume / ConvexHullRatio / OldChordDistribution are computed.

:func:`finder_bias` runs the same finder on REAL meshes and compares with their stage-1
attachment region - how much of a real-vs-generated gap in junction metrics could be an
artefact of the finder rather than of the generator.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np
import pandas as pd

from ...spine_morphometrics import ALL_METRICS, JUNCTION_METRICS, AttachmentRegion, compute_chord_distribution, compute_scalar_metrics
from ..data.index import SpineIndex
from .inputs import load_generated_set, threaded_map

AttachmentFinder = Callable[[Any], Optional[AttachmentRegion]]


def _read_stage_table(path: Path) -> pd.DataFrame:
    """A preprocessing stage table: main file + leftover ``<table>.parts/*.parquet`` (latest row wins)."""
    path = Path(path)
    frames = [pd.read_parquet(path)] if path.exists() else []
    parts = path.with_name(path.name + ".parts")
    if parts.is_dir():
        frames.extend(pd.read_parquet(part) for part in sorted(parts.glob("*.parquet")))
    if not frames:
        raise FileNotFoundError(f"morphometrics table {path} not found")
    frame = pd.concat(frames, ignore_index=True)
    keys = ["dataset", "neuron_id", "limb_id", "branch_id", "spine_id"]
    frame["spine_key"] = frame[keys].astype(str).agg("/".join, axis=1)
    return frame.drop_duplicates("spine_key", keep="last")


def _metrics_from_json(path: Any) -> Dict[str, Any]:
    if path is None or (isinstance(path, float) and pd.isna(path)):
        return {}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    return {m: data.get(m) for m in ALL_METRICS}


def real_morphometrics(index: SpineIndex, *, table: Optional[Path] = None, threads: int = 32, label: str = "") -> pd.DataFrame:
    """One row per indexed spine (``spine_key`` + the 12 metrics).

    ``table`` = the stage-8 ``morphometrics.parquet`` (same values as the per-spine JSON, one
    file read instead of one NAS round trip per spine); spines missing from it, or no table,
    -> ``morphometrics.json`` read in threads."""
    keys = list(index.frame["spine_key"])
    by_key: Dict[str, Dict[str, Any]] = {}
    if table is not None:
        frame = _read_stage_table(table)
        frame = frame[frame["spine_key"].isin(set(keys))]
        columns = [m for m in ALL_METRICS if m in frame.columns]
        by_key = {row["spine_key"]: {m: row[m] for m in columns} for row in frame[["spine_key", *columns]].to_dict(orient="records")}
    todo = [(k, p) for k, p in zip(keys, index.frame["morphometrics_path"]) if k not in by_key]
    if todo:
        for (key, _), values in zip(todo, threaded_map(lambda kp: _metrics_from_json(kp[1]), todo, threads=threads,
                                                        label=f"{label} morphometrics json".strip())):
            by_key[key] = values
    frame = pd.DataFrame([{"spine_key": k, **by_key.get(k, {})} for k in keys])
    for metric in ALL_METRICS:
        if metric not in frame.columns:
            frame[metric] = None
    return frame


def _generated_row(task) -> Dict[str, Any]:
    """One generated sample -> its row (top level: picklable for worker processes)."""
    sample_id, mesh, attachment_finder, compute_chords = task
    if isinstance(mesh, tuple):  # (vertices, faces) sent to a worker: a fresh mesh (see generated_morphometrics)
        import trimesh

        mesh = trimesh.Trimesh(vertices=mesh[0], faces=mesh[1], process=False)
    row = {"sample_id": sample_id, "mesh_present": mesh is not None, "attachment_found": False, "attachment_method": None}
    row.update({m: np.nan for m in ALL_METRICS})
    if mesh is not None:
        region = attachment_finder(mesh) if attachment_finder is not None else None
        row["attachment_found"] = region is not None
        row["attachment_method"] = None if region is None else region.method
        row.update({k: (np.nan if v is None else v) for k, v in compute_scalar_metrics(mesh, region).items()})
        row["OldChordDistribution"] = compute_chord_distribution(mesh, region) if compute_chords else None
    return row


def generated_morphometrics(
    meshes: Sequence[Optional[Any]],
    *,
    attachment_finder: Optional[AttachmentFinder] = None,
    compute_chords: bool = True,
    sample_ids: Optional[Sequence[Any]] = None,
    workers: int = 1,
) -> pd.DataFrame:
    """One row per generated sample; ``mesh=None`` (no surface extracted) -> all metrics NaN.

    ``attachment_found`` records whether the finder returned a region, so a model whose
    meshes often lack a recognisable base is visible in the table (not silently dropped).
    ``workers`` > 1: samples in worker processes (each mesh builds a CGAL polyhedron in its own subprocess, ~1-5 s per
    mesh; serially this was most of the 13.5 h of the evaluation in chain AQ). The rows are the same as with 1 worker
    (except OldChordDistribution, random in the reference implementation).
    """
    ids = list(sample_ids) if sample_ids is not None else list(range(len(meshes)))
    tasks = [(sample_id, mesh, attachment_finder, compute_chords) for sample_id, mesh in zip(ids, meshes)]
    if workers <= 1 or len(tasks) < 2:
        rows = [_generated_row(t) for t in tasks]
    else:
        from concurrent.futures import ProcessPoolExecutor

        # meshes travel as (vertices, faces) and are rebuilt in the worker: a PICKLED trimesh loses its ray index (the
        # +y axis ray finds no face, and DownFacingCapFinder silently falls back to the lowest face - checked 2026-12-01)
        tasks = [(i, None if m is None else (np.asarray(m.vertices), np.asarray(m.faces)), f, c) for i, m, f, c in tasks]
        with ProcessPoolExecutor(max_workers=min(int(workers), len(tasks))) as pool:
            rows = list(pool.map(_generated_row, tasks, chunksize=max(1, len(tasks) // (4 * int(workers)))))
    return pd.DataFrame(rows)


MORPH_CACHE_VERSION = 1  # bump when the metric code or the row layout changes


def _mesh_fingerprint(seed_dir: Path, mesh_kind: str) -> list:
    out = []
    for sample_dir in sorted(Path(seed_dir).glob("sample_*")):
        f = sample_dir / f"generated_mesh_{mesh_kind}.off"
        st = f.stat() if f.exists() else None
        out.append([sample_dir.name, None if st is None else st.st_size, None if st is None else st.st_mtime_ns])
    return out


def cached_generated_morphometrics(seed_dir: Path, mesh_kind: str, meshes, ids, *, attachment_finder=None, compute_chords: bool = True,
                                   workers: int = 1, use_cache: bool = True) -> pd.DataFrame:
    """``generated_morphometrics`` of one generated set, cached next to it (``<seed_dir>/morphometrics_<kind>.cache.parquet``
    + ``.json``). The cache is used only if the mesh files (name, size, modification time), the finder settings, the chord
    flag and ``MORPH_CACHE_VERSION`` are the same; otherwise the table is recomputed and the cache rewritten. Sets that
    appear in many evaluations (A, real_poisson) are measured once. OldChordDistribution is the snapshot of that run."""
    seed_dir = Path(seed_dir)
    table_path = seed_dir / f"morphometrics_{mesh_kind}.cache.parquet"
    meta_path = seed_dir / f"morphometrics_{mesh_kind}.cache.json"
    key = {"version": MORPH_CACHE_VERSION, "finder": repr(attachment_finder), "chords": bool(compute_chords),
           "meshes": _mesh_fingerprint(seed_dir, mesh_kind)}
    if use_cache and table_path.exists() and meta_path.exists():
        try:
            if json.loads(meta_path.read_text(encoding="utf-8")) == key:
                table = pd.read_parquet(table_path)
                if list(table["sample_id"].astype(str)) == [str(i) for i in ids]:
                    print(f"  morphometrics from cache: {table_path}", flush=True)
                    return table
        except Exception as exc:  # a broken cache is recomputed, never trusted
            print(f"  morphometrics cache unreadable ({exc}); recomputing", flush=True)
    table = generated_morphometrics(meshes, attachment_finder=attachment_finder, compute_chords=compute_chords, sample_ids=ids, workers=workers)
    if use_cache:
        try:
            table.to_parquet(table_path, index=False)
            meta_path.write_text(json.dumps(key), encoding="utf-8")
        except Exception as exc:  # read-only set: evaluate without caching
            print(f"  morphometrics cache not written ({exc})", flush=True)
    return table


def generated_set_metrics(folder: Path, mesh_kind: str = "postprocessed", *, attachment_finder: Optional[AttachmentFinder] = None) -> pd.DataFrame:
    """Metrics of every sample of one generated set (folder of ``sample_*``): ``generated_morphometrics`` with the base found by
    ``DownFacingCapFinder`` (as in evaluate_generators.py) + ``valid`` (the mesh validation report). Samples without a mesh stay
    in the table (``mesh_present`` False)."""
    from .attachment import DownFacingCapFinder

    meshes, reports, ids = load_generated_set(Path(folder), mesh_kind)
    table = generated_morphometrics(meshes, attachment_finder=attachment_finder or DownFacingCapFinder(), compute_chords=False, sample_ids=ids)
    table["valid"] = [bool(r.get("is_valid")) for r in reports]
    return table


def finder_bias(
    index: SpineIndex,
    attachment_finder: AttachmentFinder,
    *,
    max_spines: Optional[int] = 500,
    seed: int = 0,
) -> Dict[str, Any]:
    """Finder vs stage-1 attachment on real ``local_sealed`` meshes (a random subset of ``index``).

    Per junction metric: median / 5% / 95% of the relative error ``(finder - truth) / |truth|``;
    plus how often the finder found a base and by which method.
    """
    from ...spine_geometry import load_trimesh

    frame = index.frame
    if max_spines is not None and len(frame) > max_spines:
        frame = frame.sample(n=max_spines, random_state=seed)
    errors: Dict[str, list] = {m: [] for m in JUNCTION_METRICS}
    methods: Dict[str, int] = {}
    n_found = 0
    for mesh_path, morph_path in zip(frame["local_sealed_mesh_path"], frame["morphometrics_path"]):
        truth = json.loads(Path(morph_path).read_text(encoding="utf-8"))
        mesh = load_trimesh(Path(mesh_path), process=False)
        region = attachment_finder(mesh)
        if region is None:
            continue
        n_found += 1
        methods[str(region.method)] = methods.get(str(region.method), 0) + 1
        values = compute_scalar_metrics(mesh, region)
        for metric in JUNCTION_METRICS:
            t, v = truth.get(metric), values.get(metric)
            if t is not None and v is not None and t != 0:
                errors[metric].append((v - t) / abs(t))
    per_metric = {}
    for metric, values in errors.items():
        e = np.asarray(values, dtype=float)
        if len(e):
            per_metric[metric] = {
                "median_rel_error": float(np.median(e)),
                "q05_rel_error": float(np.quantile(e, 0.05)),
                "q95_rel_error": float(np.quantile(e, 0.95)),
                "median_abs_rel_error": float(np.median(np.abs(e))),
            }
    return {"n_spines": int(len(frame)), "found_rate": n_found / max(len(frame), 1), "methods": methods, "per_metric": per_metric}


def sample_clouds(meshes: Sequence[Optional[Any]], n_points: int, *, seed: int = 0) -> np.ndarray:
    """``[n_present, n_points, 3]`` surface samples (area-weighted, same sampler as preprocessing);
    meshes that are ``None`` are skipped - keep track of which were present yourself."""
    from .geometry_metrics import sample_surface

    clouds = [sample_surface(mesh, n_points, seed=seed + i) for i, mesh in enumerate(meshes) if mesh is not None]
    return np.stack(clouds).astype(np.float32) if clouds else np.empty((0, n_points, 3), dtype=np.float32)
