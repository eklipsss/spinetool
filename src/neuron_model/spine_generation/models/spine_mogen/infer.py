"""MoGen inference: noise -> Flow Matching ODE -> point cloud -> normals -> Screened Poisson -> mesh.

Every stage is saved separately (spec: raw generator output, raw extracted
mesh, postprocessed mesh, configs, seed, checkpoint id) so generator errors can
be told apart from reconstruction/postprocessing errors.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Mapping, Optional

import numpy as np

from ...experiment.artifacts import SampleWriter, write_json, write_mesh_off, write_pointcloud_ply
from ...reconstruction.estimate_normals import estimate_normals
from ...reconstruction.mesh_validation import validate_mesh
from ...reconstruction.postprocess import postprocess_mesh
from ...reconstruction.screened_poisson import PoissonParams, screened_poisson


def generate_point_clouds(
    model,
    *,
    n_samples: int,
    n_points: int,
    coord_scale: float,
    n_steps: int,
    schedule: str,
    seed: int,
    device,
    batch_size: int = 8,
    cond=None,
    guidance: float = 1.0,
    log=None,
    noise_scale: float = 1.0,
    sample_indices=None,
) -> np.ndarray:
    """``[n_samples, n_points, 3]`` in PHYSICAL units (model output / coord_scale).

    Noise for sample ``i`` depends only on ``(seed, i)`` - the same seed gives
    the same samples regardless of ``batch_size`` (and of the condition: the same
    noise under two conditions = the swap test of the conditional evaluation).
    ``cond``: one condition vector [cond_dim] for every sample (conditioning.py), or None;
    ``guidance``: classifier-free guidance weight (1 = plain conditional sampling).
    ``noise_scale``: standard deviation of the starting noise (1 = as in training; < 1 = "temperature" below one, a
    diagnostic of whether the spread of the samples comes from the start of the flow).
    ``cond`` may also be [n_samples, cond_dim]: one condition per sample (spine twins, one condition per real spine).
    ``sample_indices``: the noise index of every sample (default 0..n-1); twins use their global index, so a twin's noise does
    not depend on how the list is cut into calls.
    """
    import torch

    from .flow import sample_midpoint  # here, not at the top: reconstruction workers import this module without torch

    out = []
    model.eval()
    noise_ids = list(range(n_samples)) if sample_indices is None else [int(i) for i in sample_indices]
    if len(noise_ids) != n_samples:
        raise ValueError("sample_indices must have n_samples entries")
    cond_arr = None if cond is None else np.asarray(cond, dtype=np.float32)
    if cond_arr is not None and cond_arr.ndim == 2 and len(cond_arr) != n_samples:
        raise ValueError("a per-sample cond needs n_samples rows")
    for start in range(0, n_samples, batch_size):
        idx = range(start, min(start + batch_size, n_samples))
        noise = torch.stack([torch.randn(n_points, 3, generator=torch.Generator().manual_seed(seed * 1_000_003 + noise_ids[i])) for i in idx]).to(device) * float(noise_scale)
        batch_cond = None
        if cond_arr is not None:
            if cond_arr.ndim == 2:
                batch_cond = torch.as_tensor(cond_arr[idx.start:idx.stop]).to(device)
            else:
                vec = torch.as_tensor(cond_arr).reshape(1, -1).to(device)
                batch_cond = vec.expand(len(idx), -1).contiguous()
        points = sample_midpoint(model, noise, n_steps=n_steps, schedule=schedule, cond=batch_cond, guidance=guidance)
        out.append((points / coord_scale).cpu().numpy())
        if log is not None:
            log(f"point clouds {idx.stop}/{n_samples}")
    return np.concatenate(out, axis=0)


def pointcloud_to_mesh(
    points: np.ndarray,
    *,
    k_normal: int,
    poisson: PoissonParams,
    postprocess_cfg: Mapping[str, Any],
    bbox=None,
    check_self_intersections: bool = True,
) -> Dict[str, Any]:
    """Normals -> Poisson -> raw mesh -> light postprocessing, with validity reports for both meshes."""
    started = time.perf_counter()
    normals, normal_diag = estimate_normals(points, k=k_normal)
    raw = screened_poisson(points, normals, poisson)
    post, post_changes = postprocess_mesh(raw, **dict(postprocess_cfg))
    return {
        "normals": normals,
        "normal_diagnostics": normal_diag,
        "mesh_raw": raw,
        "mesh_postprocessed": post,
        "postprocess_changes": post_changes,
        "validation_raw": validate_mesh(raw, bbox=bbox, check_self_intersections=check_self_intersections),
        "validation_postprocessed": validate_mesh(post, bbox=bbox, check_self_intersections=check_self_intersections),
        "reconstruction_seconds": time.perf_counter() - started,
    }


def write_mogen_sample(
    writer: SampleWriter,
    tag: str,
    index: int,
    points: np.ndarray,
    reconstruction: Optional[Dict[str, Any]],
    *,
    seed: int,
    checkpoint_id: str,
    inference_config: Mapping[str, Any],
    poisson: PoissonParams,
    k_normal: int,
) -> None:
    d = writer.sample_dir(tag, index)
    write_pointcloud_ply(d / "generated_pointcloud.ply", points)
    write_json(d / "flow_inference_config.json", inference_config)
    writer.write_metadata(tag, index, seed=seed, checkpoint_id=checkpoint_id, generation_config=inference_config, extra={"model": "mogen"})
    if reconstruction is None:
        return
    write_pointcloud_ply(d / "estimated_normals.ply", points, reconstruction["normals"])
    write_json(d / "poisson_config.json", {**poisson.to_dict(), "k_normal": int(k_normal), "normal_diagnostics": reconstruction["normal_diagnostics"]})
    write_mesh_off(d / "generated_mesh_raw.off", reconstruction["mesh_raw"])
    write_mesh_off(d / "generated_mesh_postprocessed.off", reconstruction["mesh_postprocessed"])
    write_json(d / "mesh_validation_raw.json", reconstruction["validation_raw"])
    write_json(d / "mesh_validation_postprocessed.json", {**reconstruction["validation_postprocessed"], "postprocess_changes": reconstruction["postprocess_changes"]})


def reconstruct_and_write_sample(job: Mapping[str, Any]) -> int:
    """One sample in a reconstruction worker process (generate_spine_twins.py --workers, 2026-12-13): normals -> Poisson ->
    postprocessing -> files, exactly as the serial path. ``job`` holds only picklable plain data (the point array, not a trimesh:
    a trimesh loses its ray index through pickling); returns the sample index."""
    reconstruction = pointcloud_to_mesh(job["points"], k_normal=int(job["k_normal"]), poisson=job["poisson"],
                                        postprocess_cfg=job["postprocess_cfg"])
    write_mogen_sample(SampleWriter(job["root"]), job["tag"], int(job["index"]), job["points"], reconstruction, seed=int(job["seed"]),
                       checkpoint_id=job["checkpoint_id"], inference_config=job["inference_config"], poisson=job["poisson"],
                       k_normal=int(job["k_normal"]))
    return int(job["index"])
