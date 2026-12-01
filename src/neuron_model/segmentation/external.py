"""External test set DenSpineEM (Gu et al. 2025, IEEE TMI; huggingface.co/datasets/pytc/DenSpineEM, MIT) as segmentation
samples (``samples.py`` format).

What the files are (checked 2026-12-01 on ``mouse_1000000_10000/0.npz``): one crop = a 10 um path along the skeleton of one
manually proofread dendrite; ``pc`` [1 000 000, 3] int = a random subset of the dendrite's VOXELS (a solid cloud, not a
surface), in nm, axis order (z, y, x) (z multiples of 30 nm, in-plane spacing 8 nm; the trunk radius then comes out
286-563 nm, 10-90 %); ``label`` = 0 trunk, spine instance id otherwise; ``trunk_pc`` = the ordered skeleton (nm);
``trunk_id`` = the dendrite. Parts: ``seg_den`` (M50, Kasthuri 2015, mouse S1), ``mouse`` (M10, an early MICrONS volume,
mouse V1 L2/3), ``human`` (H10, cut from H01 - the dataset of this project, so NOT external for models trained on H01).

Conversion: the points are binned on a grid of ``bin_xy`` x ``bin_xy`` x ``bin_z`` nm (24 x 24 x 30: with a third of the
voxels sampled every bin is almost surely hit), closed morphologically, holes filled, surface by Marching Cubes;
vertex label = label of the nearest point (unknown, -1, if farther than ``max_label_dist_nm``); optional isotropic
remeshing to the EM edge length of the training meshes. ``eval_xyz`` / ``eval_label`` keep a random subset of the
original labelled points, so the point IoU of Gu et al. can be computed (the vertex prediction is carried to each
point by its nearest vertex).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


def solid_points_to_mesh(points_nm: np.ndarray, bin_xy: float = 24.0, bin_z: float = 30.0, closing_iterations: int = 1):
    """Binary occupancy of the points on a (bin_xy, bin_xy, bin_z) grid -> closed, hole-filled -> Marching Cubes (nm)."""
    from scipy import ndimage
    from skimage.measure import marching_cubes

    p = np.asarray(points_nm, dtype=np.float64)
    step = np.array([bin_xy, bin_xy, bin_z], dtype=np.float64)
    origin = p.min(axis=0) - 2 * step
    idx = np.floor((p - origin) / step).astype(np.int64)
    shape = idx.max(axis=0) + 3
    grid = np.zeros(shape, dtype=bool)
    grid[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    if closing_iterations > 0:
        grid = ndimage.binary_closing(grid, structure=np.ones((3, 3, 3), bool), iterations=closing_iterations)
    grid = ndimage.binary_fill_holes(grid)
    verts, faces, _, _ = marching_cubes(grid.astype(np.float32), level=0.5, spacing=tuple(step), gradient_direction="descent")
    verts, faces = verts + origin + 0.5 * step, faces.astype(np.int64)
    # occupancy (1 inside) gives inward faces with this convention: orient outward by the sign of the enclosed volume
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:
        faces = faces[:, ::-1].copy()
    return verts, faces


def denspine_crop_sample(npz_path: Path, part: str, *, bin_xy: float = 24.0, bin_z: float = 30.0, closing_iterations: int = 1,
                         max_label_dist_nm: float = 120.0, remesh_edge_nm: Optional[float] = None, n_eval_points: int = 100_000,
                         seed: int = 0) -> Dict[str, Any]:
    from scipy.spatial import cKDTree

    with np.load(npz_path, allow_pickle=True) as z:
        pc = np.asarray(z["pc"], dtype=np.float64)[:, ::-1]  # (z, y, x) -> (x, y, z)
        label = np.asarray(z["label"]).astype(np.int64)
        trunk_id = int(z["trunk_id"])
        skeleton = np.asarray(z["trunk_pc"], dtype=np.float64)[:, ::-1]
    verts, faces = solid_points_to_mesh(pc, bin_xy, bin_z, closing_iterations)
    n_mc = len(verts)
    if remesh_edge_nm:
        from .samples import remesh_isotropic

        verts, faces = remesh_isotropic(verts, faces, remesh_edge_nm)
    tree = cKDTree(pc)
    d, i = tree.query(verts)
    vlab = np.where(d <= max_label_dist_nm, label[i], -1).astype(np.int32)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(pc), size=min(int(n_eval_points), len(pc)), replace=False)
    meta = {"source": f"denspine_{part}", "neuron_id": f"denspine_{part}_{trunk_id}", "branch": Path(npz_path).stem, "split": "test",
            "label_source": "denspine_manual", "trunk_id": trunk_id, "bin_xy_nm": bin_xy, "bin_z_nm": bin_z, "n_vertices_marching_cubes": int(n_mc),
            "remesh_edge_nm": remesh_edge_nm, "n_spines": int(len(np.unique(label[label > 0])))}
    return {"vertices": verts, "faces": faces, "vertex_label": vlab, "eval_xyz": pc[pick], "eval_label": label[pick].astype(np.int32),
            "skeleton": skeleton, "meta": meta}
