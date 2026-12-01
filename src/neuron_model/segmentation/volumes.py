"""Synthetic labelled VOLUMES for stage 4 of the laboratory's SpineTool2 (pilot P1.7, ``applied-tasks-review.md`` section 2.0).

Stage 4 of SpineTool2 (``plugins/ai_segmentation``) is a 3D U-Net that splits a BINARY dendrite volume (the output of its
stage 3) into shaft and spines; its inputs are the VSOT labels and two distance maps computed from that binary volume by
its own scripts (``stage4_sceleton.py``, ``stage4_vsot.py``, ``stage4_distance.py``), its target the shaft / spine masks.
A training item is a JSON entry with ``scale`` [z, y, x] in um and paths of TIFF volumes in (z, y, x) order.

For an assembled synthetic branch (exact face labels, ``branch_assembly``) this module writes the volumes of such an item:

- ``stage3_mask`` / ``general_mask``: the binary dendrite as stage 3 would give it, two modes:
  ``exact`` - the true occupancy at the voxel centres (like the EM volumes of the VSOT data set the laboratory also trains
  on, scale 0.03 x 0.024 x 0.024 um); ``confocal`` - occupancy -> PSF blur -> threshold (``confocal_imaging`` physics;
  thin necks fade as in real stacks; the laboratory's in vitro scale 0.1 x 0.022 x 0.022 um);
- ``shaft_mask`` / ``spine_mask``: the TRUE shaft and spines (occupied voxels labelled by the nearest face of the exact
  labelled mesh) - always from the true geometry, also in the confocal mode;
- ``image``: the blurred intensity (8 bit) in the confocal mode, the mask x 255 in the exact mode.

Geometry: the branch is rotated so that it lies in the imaging plane (principal axis -> x, second -> y, thinnest -> z =
optical axis), as dendrites in the laboratory's stacks do, with a random roll about its axis.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

SCALES_UM = {"exact": (0.03, 0.024, 0.024), "confocal": (0.1, 0.022, 0.022)}  # [z, y, x] of the laboratory's stage-4 data


def microscope_frame(vertices: np.ndarray, rng: np.random.Generator, roll: bool = True) -> np.ndarray:
    """Rotation (rows = new x, y, z axes) putting the branch in the imaging plane: PCA axes, a random roll about the first."""
    c = vertices - vertices.mean(axis=0)
    _, _, vt = np.linalg.svd(c[:: max(1, len(c) // 20000)], full_matrices=False)
    r = vt.copy()
    if np.linalg.det(r) < 0:
        r[2] *= -1
    if roll:
        a = rng.uniform(0, 2 * np.pi)
        ca, sa = np.cos(a), np.sin(a)
        r = np.stack([r[0], ca * r[1] + sa * r[2], -sa * r[1] + ca * r[2]])
    return r


def labelled_volumes(vertices: np.ndarray, faces: np.ndarray, face_labels: np.ndarray, *, mode: str = "exact",
                     scale_um: Optional[Sequence[float]] = None, work_nm: Optional[float] = None, margin_nm: float = 600.0,
                     sigma_xy_nm: float = 90.0, sigma_z_nm: float = 270.0, threshold: float = 0.15, noise_sd: float = 0.0,
                     seed: int = 0) -> Dict[str, Any]:
    """Volumes (z, y, x) of one labelled closed mesh (nm): mask (stage-3-like), shaft, spine, image, and the scale (um)."""
    from scipy import ndimage
    from scipy.spatial import cKDTree

    from ..confocal_imaging import occupancy_grid

    rng = np.random.default_rng(seed)
    scale = np.asarray(scale_um or SCALES_UM[mode], dtype=float) * 1000.0  # nm, [z, y, x]
    vox = scale[::-1]  # nm along (x, y, z)
    rot = microscope_frame(np.asarray(vertices, float), rng)
    v = (np.asarray(vertices, float) - np.asarray(vertices, float).mean(axis=0)) @ rot.T
    work = float(work_nm or min(vox))
    lo = v.min(axis=0) - margin_nm
    hi = v.max(axis=0) + margin_nm
    shape = tuple(int(np.ceil((hi[k] - lo[k]) / work)) for k in range(3))
    occ = occupancy_grid(v, faces, lo, work, shape).astype(np.float32)  # inside on the isotropic work grid
    axes = [np.arange(lo[k] + 0.5 * vox[k], hi[k], vox[k]) for k in range(3)]
    gi = np.meshgrid(*[(a - lo[k]) / work - 0.5 for k, a in enumerate(axes)], indexing="ij")
    truth = ndimage.map_coordinates(occ, gi, order=1, mode="constant", cval=0.0) >= 0.5  # exact occupancy at the voxel centres
    if mode == "exact":
        mask = truth
        image = (truth * 255).astype(np.uint8)
    elif mode == "confocal":
        blurred = ndimage.gaussian_filter(occ, sigma=np.array([sigma_xy_nm, sigma_xy_nm, sigma_z_nm]) / work, mode="constant", truncate=4.0)
        inten = ndimage.map_coordinates(blurred, gi, order=1, mode="constant", cval=0.0)
        if noise_sd > 0:
            inten = inten + rng.normal(0.0, noise_sd, inten.shape)
        mask = inten >= threshold
        image = np.clip(np.round(inten * 255), 0, 255).astype(np.uint8)
    else:
        raise ValueError("mode must be exact or confocal")
    # true shaft / spine: occupied voxels take the label of the nearest face of the exact mesh
    centres = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=1)
    inside = truth.ravel()
    cent = v[np.asarray(faces)].mean(axis=1)
    _, nearest = cKDTree(cent).query(centres[inside])
    lab = np.zeros(truth.size, dtype=np.int32)
    lab[inside] = np.asarray(face_labels)[nearest]
    lab = lab.reshape(truth.shape)
    spine = truth & (lab > 0)
    shaft = truth & (lab == 0)

    def zyx(a):
        return np.ascontiguousarray(np.transpose(a, (2, 1, 0)))

    return {"mask": zyx(mask).astype(np.uint8), "shaft": zyx(shaft).astype(np.uint8), "spine": zyx(spine).astype(np.uint8),
            "image": zyx(image), "instances": zyx(np.where(truth, lab, 0)).astype(np.uint16), "scale_um": [float(s) / 1000.0 for s in scale],
            "rotation": rot.tolist(), "mode": mode}


def write_item(vol: Dict[str, Any], folder: Path, name: str) -> Dict[str, Any]:
    """TIFF files + the JSON entry of SpineTool2 stage 4 (absolute paths; the derived channels are written by its scripts)."""
    from tifffile import imwrite

    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    files = {"image": "image.tif", "stage3_mask": "mask.tif", "shaft_mask": "shaft.tif", "spine_mask": "spines.tif", "instances": "spine_instances.tif"}
    imwrite(folder / files["image"], vol["image"], photometric="minisblack")
    imwrite(folder / files["stage3_mask"], vol["mask"] * 255, photometric="minisblack")
    imwrite(folder / files["shaft_mask"], vol["shaft"] * 255, photometric="minisblack")
    imwrite(folder / files["spine_mask"], vol["spine"] * 255, photometric="minisblack")
    imwrite(folder / files["instances"], vol["instances"], photometric="minisblack")
    entry = {"name": name, "scale": vol["scale_um"], "image": str(folder / files["image"]), "stage3_mask": str(folder / files["stage3_mask"]),
             "general_mask": str(folder / files["stage3_mask"]), "shaft_mask": str(folder / files["shaft_mask"]), "spine_mask": str(folder / files["spine_mask"]),
             # written by the laboratory's own scripts (stage4_sceleton.py, stage4_vsot.py, stage4_distance.py):
             "skeleton": str(folder / "ds_skeleton.tif"), "segments_mask": str(folder / "segments.tif"), "shaft_vsot": str(folder / "vsot_dendrite.tif"),
             "spine_vsot": str(folder / "vsot_spines.tif"), "shaft_dist": str(folder / "shaft_dist_gt.tif"), "spine_dist": str(folder / "spine_dist_gt.tif"),
             "synthetic": {"mode": vol["mode"], "instances": str(folder / files["instances"]), "rotation": vol["rotation"]}}
    (folder / "item.json").write_text(json.dumps(entry, indent=1), encoding="utf-8")
    return entry
