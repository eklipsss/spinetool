"""Parametric spines for the generator ablation G0 of the segmentation pilot (``applied-tasks-review.md``, section 2.3).

A spine = a cylindrical neck + a spherical head in the local spine frame of the project (+y from the base to the head;
the base is a flat cap facing -y at y = -base_sink, as ``branch_assembly`` and ``DownFacingCapFinder`` expect). The sizes
are drawn from REAL stage-8 morphometrics, one real spine per parametric spine, so the size distribution is the real one
and only the shape is simplified:

- neck radius r_n = sqrt(JunctionArea / pi) (the base area), clipped to [min_neck_nm, max_neck_nm];
- head radius r_h from the volume: pi r_n^2 (L - 2 r_h) + 4/3 pi r_h^3 = V with L = Length, solved on r_n <= r_h <= L / 2
  (bisection on the monotone part; outside the feasible range r_h is clipped to it).
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def head_radius(length_nm: float, volume_nm3: float, neck_r_nm: float) -> float:
    lo, hi = float(neck_r_nm), max(float(length_nm) / 2.0, float(neck_r_nm))

    def vol(rh):
        return np.pi * neck_r_nm ** 2 * max(length_nm - 2 * rh, 0.0) + 4.0 / 3.0 * np.pi * rh ** 3

    if vol(hi) <= volume_nm3:
        return hi
    if vol(lo) >= volume_nm3:
        return lo
    for _ in range(60):  # vol is increasing on [lo, hi] when r_h >= r_n (d/dr: 4 pi r^2 - 2 pi r_n^2 > 0)
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if vol(mid) < volume_nm3 else (lo, mid)
    return 0.5 * (lo + hi)


def parametric_spine(length_nm: float, volume_nm3: float, junction_area_nm2: float, *, base_sink_nm: float = 20.0, sections: int = 24,
                     subdivisions: int = 2, min_neck_nm: float = 30.0, max_neck_nm: float = 300.0):
    """Closed mesh (trimesh) of one parametric spine and its parameters."""
    import manifold3d as m3d
    import trimesh

    r_n = float(np.clip(np.sqrt(max(junction_area_nm2, 1.0) / np.pi), min_neck_nm, max_neck_nm))
    r_h = head_radius(length_nm, volume_nm3, r_n)
    neck_len = max(float(length_nm) - 2 * r_h, 0.0) + r_h  # the neck reaches the head centre (the union is clean)

    def mf(m):
        return m3d.Manifold(m3d.Mesh64(vert_properties=np.asarray(m.vertices, float), tri_verts=np.asarray(m.faces, np.uint64)))

    neck = trimesh.creation.cylinder(radius=r_n, height=neck_len + base_sink_nm, sections=sections)
    neck.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))  # cylinder axis z -> y
    neck.apply_translation([0, (neck_len + base_sink_nm) / 2 - base_sink_nm, 0])
    head = trimesh.creation.icosphere(subdivisions, r_h)
    head.apply_translation([0, float(length_nm) - base_sink_nm - r_h, 0])
    out = (mf(neck) + mf(head)).to_mesh64()
    mesh = trimesh.Trimesh(np.asarray(out.vert_properties)[:, :3], np.asarray(out.tri_verts), process=True)
    return mesh, {"neck_radius_nm": r_n, "head_radius_nm": r_h, "length_nm": float(length_nm), "volume_target_nm3": float(volume_nm3),
                  "volume_mesh_nm3": float(mesh.volume)}


def sample_parametric_pool(morphometrics, n: int, seed: int = 0, length_range=(200.0, 6000.0)) -> list:
    """``n`` parametric spines from random rows of a morphometrics table (columns Length, Volume, JunctionArea, nm units)."""
    import pandas as pd

    t = pd.DataFrame(morphometrics)[["Length", "Volume", "JunctionArea"]].dropna()
    t = t[(t["Length"] >= length_range[0]) & (t["Length"] <= length_range[1]) & (t["Volume"] > 0) & (t["JunctionArea"] > 0)]
    rows = t.sample(n=min(int(n), len(t)), random_state=seed)
    return [parametric_spine(r.Length, r.Volume, r.JunctionArea) for r in rows.itertuples(index=False)]
