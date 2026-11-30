"""Assemble(T, P, S): trunk tube + spine meshes -> one closed branch surface (module-interfaces-spec.md, section 8).

For every placement (s_i, theta_i) of P:

1. anchor a_i = gamma(s_i) + r(s_i) n_i, n_i = cos(theta_i) e1 + sin(theta_i) e2; tangent t'_i = t(s_i) orthogonalised to
   n_i; rotation R_i with rows [t'_i; n_i; t'_i x n_i] (local x -> tangent, y -> outward normal, z -> t' x n);
2. spine vertices p = R_i^T (p_loc - c_i) + a_i - delta_i n_i, c_i = attachment centre of the spine mesh;
   delta_i >= 0 = the smallest sink along -n_i that puts the base (vertices < ``base_band_nm`` above c_i) inside the
   trunk by ``base_margin_nm`` (bisection on the tube SDF); more than ``max_immersion_fraction`` of the spine height ->
   the spine is rejected (``base_not_immersed``: e.g. a base wider than a thin trunk);
3. checks before the union: the spine body (vertices higher than delta_i + base band above c_i) must not enter the
   trunk (``penetrates_trunk``), and a spine must not overlap an already placed one by more than
   ``collision_volume_nm3`` (``collides``; Manifold intersection, only for overlapping bounding boxes). A rejected
   placement is retried with another pool spine (``on_failure: resample``, up to ``max_tries``) or dropped (``drop``);
4. the trunk and all accepted spines are united by one Manifold boolean (manifold3d): the immersed bases vanish inside
   the union, no explicit stitching of boundary loops;
5. detached pieces of the union smaller than ``sliver_max_area_nm2`` (boolean debris near spine bases) are removed;
6. the result is checked: closed, consistently wound, one component, no degenerate faces, positive volume (Manifold
   output is free of self-intersections by construction).

The seam is not remeshed (spec 8.1 step 6 is not implemented in this version): the junction keeps the triangles the
boolean cut out of both surfaces. All coordinates are shifted by the trunk centroid inside the computation and back on
output (float64 throughout). Units: nm.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .selection import SpineChooser
from .spines import PoolSpine, SpinePool
from .trunk import DenseTrunk, densify, trunk_mesh


@dataclass
class AssemblyConfig:
    trunk_step_nm: float = 100.0          # dense centreline step of the tube
    trunk_n_theta: int = 32               # vertices per tube ring
    base_band_nm: float = 30.0            # spine base = vertices up to this height above the attachment centre
    base_margin_nm: float = 10.0          # the base ends up at least this deep inside the trunk
    base_inside_quantile: float = 1.0     # share of base vertices that must be inside (1 = all)
    max_immersion_fraction: float = 0.5   # delta <= this * spine height
    penetration_tol_nm: float = 20.0      # body vertex deeper than this inside the trunk -> penetrates_trunk
    max_penetration_fraction: float = 0.0
    collision_volume_nm3: float = 1000.0  # overlap of two spines above this -> collides (10 nm cube)
    simplify_tolerance_nm: float = 0.1    # degenerate (zero-area) triangles after the union -> Manifold.simplify with this tolerance
    sliver_max_area_nm2: float = 10000.0  # detached pieces of the union smaller than this (0.01 um^2) are boolean debris -> removed; 0 = keep
    on_failure: str = "resample"          # resample | drop
    max_tries: int = 5
    seed: int = 0

    @classmethod
    def from_mapping(cls, values: Optional[Dict[str, Any]]) -> "AssemblyConfig":
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in (values or {}).items() if k in known})


@dataclass
class AssemblyResult:
    vertices: Optional[np.ndarray]
    faces: Optional[np.ndarray]
    branch: Dict[str, Any]
    spines: List[Dict[str, Any]] = field(default_factory=list)
    # per face of ``faces``: 0 = trunk, k = spine of placement k - 1 (``spines[k - 1]``), -1 = unknown origin; exact, from
    # the triangle provenance Manifold keeps through the boolean union and the simplification (2026-12-01: labels for
    # training spine segmentation on synthetic branches)
    face_labels: Optional[np.ndarray] = None


def _manifold(vertices: np.ndarray, faces: np.ndarray):
    import manifold3d as m3d

    mf = m3d.Manifold(m3d.Mesh64(vert_properties=np.ascontiguousarray(vertices, dtype=np.float64), tri_verts=np.ascontiguousarray(faces, dtype=np.uint64)))
    return mf, str(mf.status()).split(".")[-1]


def provenance_labels(mesh_gl, n_faces: int, label_of_id: Dict[int, int]) -> np.ndarray:
    """Per-face label from Manifold's triangle provenance: the triangles of run r (``run_index[r]:run_index[r + 1]``,
    in units of ``tri_verts`` entries, 3 per triangle) come from the input mesh with ``run_original_id[r]``; an id not in
    ``label_of_id`` -> -1. Edge flips (``flip_needles``) rewrite faces in place, so face positions keep their labels."""
    labels = np.full(int(n_faces), -1, dtype=np.int32)
    run_index = np.asarray(mesh_gl.run_index, dtype=np.int64)
    run_ids = np.asarray(mesh_gl.run_original_id, dtype=np.int64)
    if len(run_index) < 2:
        return labels
    per = 3 if run_index[-1] == 3 * n_faces else 1
    for a, b, oid in zip(run_index[:-1], run_index[1:], run_ids):
        labels[a // per:b // per] = label_of_id.get(int(oid), -1)
    return labels


def rotation(tangent: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Rows [t'; n; t' x n], t' = tangent orthogonalised to the normal (same convention as ``local_to_global``)."""
    n = normal / np.linalg.norm(normal)
    t = tangent - (tangent @ n) * n
    t /= np.linalg.norm(t)
    return np.stack([t, n, np.cross(t, n)])


def place(spine: PoolSpine, trunk: DenseTrunk, s: float, theta: float, cfg: AssemblyConfig) -> Dict[str, Any]:
    """Pose of one spine on the trunk: vertices in the trunk frame + immersion depth, or a failure reason."""
    f = trunk.surface_frame(np.array([s]), np.array([theta]))
    a, n, t, r = f["anchor"][0], f["normal"][0], f["tangent"][0], float(f["radius"][0])
    R = rotation(t, n)
    v0 = (spine.vertices - spine.center) @ R + a  # R^T (p - c) + a for row vectors
    base0 = v0[spine.base_mask]
    q = cfg.base_inside_quantile

    def excess(delta: float) -> float:  # > 0: the base is not deep enough
        return float(np.quantile(trunk.signed_distance(base0 - delta * n), q)) + cfg.base_margin_nm

    # the base must not pass the axis (deeper than r it comes out on the other side: excess is not monotonic)
    delta_max = min(cfg.max_immersion_fraction * spine.height, r)
    out: Dict[str, Any] = {"anchor": a, "normal": n, "radius_at_s": r, "delta_nm": None, "status": "ok", "reason": None}
    grid = np.linspace(0.0, delta_max, 33)
    hit = next((k for k, d in enumerate(grid) if excess(float(d)) <= 0), None)
    if hit is None:
        out.update(status="rejected", reason="base_not_immersed")
        return out
    delta = float(grid[hit])
    if hit > 0:  # refine between the last failing and the first passing grid depth
        lo, hi = float(grid[hit - 1]), delta
        while hi - lo > 0.5:
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if excess(mid) <= 0 else (mid, hi)
        delta = hi
    v = v0 - delta * n
    out.update(delta_nm=float(delta), vertices=v)
    body = (spine.vertices[:, 1] - spine.center[1]) > delta + cfg.base_band_nm + cfg.penetration_tol_nm
    if body.any():
        deep = trunk.signed_distance(v[body]) < -cfg.penetration_tol_nm
        out["penetration_fraction"] = float(deep.mean())
        if deep.mean() > cfg.max_penetration_fraction:
            out.update(status="rejected", reason="penetrates_trunk")
    return out


def flip_needles(vertices: np.ndarray, faces: np.ndarray, area_eps: float = 1e-6, passes: int = 3) -> Tuple[np.ndarray, int]:
    """Remove zero-area "needle" triangles (a vertex lying on the opposite edge: all edges long, so edge collapse does
    not touch them) by flipping their longest edge: (a,b,c) + neighbour (b,a,d) -> (a,d,c) + (d,b,c). A flip is skipped
    when the edge c-d already exists (it would make the mesh non-manifold). Returns (faces, number of flips)."""
    faces = np.asarray(faces, dtype=np.int64).copy()
    v = np.asarray(vertices, dtype=float)
    flips = 0
    for _ in range(passes):
        tri = v[faces]
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        bad = np.flatnonzero(area < area_eps)
        if not len(bad):
            break
        edge_face = {}
        for fi, (x, y, z) in enumerate(faces):
            edge_face[(x, y)] = fi
            edge_face[(y, z)] = fi
            edge_face[(z, x)] = fi
        changed = False
        for fi in bad:
            f = faces[fi]
            lengths = [np.linalg.norm(v[f[(k + 1) % 3]] - v[f[k]]) for k in range(3)]
            k = int(np.argmax(lengths))
            a, b, c = f[k], f[(k + 1) % 3], f[(k + 2) % 3]
            gi = edge_face.get((b, a))
            if gi is None or gi == fi:
                continue
            g = list(faces[gi])
            d = g[(g.index(a) + 1) % 3]  # g = (b, a, d) up to rotation
            if d in (a, b, c) or (c, d) in edge_face or (d, c) in edge_face:
                continue
            faces[fi] = (a, d, c)
            faces[gi] = (d, b, c)
            for e in ((a, b), (b, c), (c, a), (b, a), (a, d), (d, b)):
                edge_face.pop(e, None)
            for nf, (x, y, z) in ((fi, (a, d, c)), (gi, (d, b, c))):
                edge_face[(x, y)] = nf
                edge_face[(y, z)] = nf
                edge_face[(z, x)] = nf
            flips += 1
            changed = True
        if not changed:
            break
    return faces, flips


def component_report(mesh, spine_rows: Sequence[Dict[str, Any]], max_components: int = 10) -> List[Dict[str, Any]]:
    """Why a branch has several components: every component except the largest (faces), with its size and the placed
    spine whose anchor is nearest to its centroid (global coordinates; ``spine_rows`` carry ``anchor_x/y/z``)."""
    parts = sorted(mesh.split(only_watertight=False), key=lambda m: -len(m.faces))
    anchors = [(r["spine_index"], r.get("spine_key"), r.get("base_radius_nm"), np.array([r["anchor_x"], r["anchor_y"], r["anchor_z"]], dtype=float))
               for r in spine_rows if r.get("status") == "placed"]
    out = []
    for comp in parts[1:max_components + 1]:
        c = np.asarray(comp.vertices).mean(axis=0)
        row = {"n_faces": int(len(comp.faces)), "area_nm2": float(comp.area), "volume_nm3": float(comp.volume) if comp.is_watertight else None,
               "watertight": bool(comp.is_watertight), "extent_nm": float(np.ptp(np.asarray(comp.vertices), axis=0).max())}
        if anchors:
            dist = [float(np.linalg.norm(c - a[3])) for a in anchors]
            k = int(np.argmin(dist))
            row.update(nearest_spine_index=int(anchors[k][0]), nearest_spine_key=anchors[k][1], nearest_spine_base_radius_nm=anchors[k][2], nearest_spine_distance_nm=dist[k])
        out.append(row)
    return out


def drop_slivers(union, max_area_nm2: float) -> Tuple[Any, Dict[str, Any]]:
    """Remove detached pieces of the boolean union smaller than ``max_area_nm2`` (debris where a spine surface nearly
    touches the trunk or another spine: on real assemblies 4-60 faces, < 3000 nm^2, < 50 nm). The piece of largest
    volume is always kept; larger detached pieces (a whole spine that does not touch the trunk) are kept as well, so the
    branch still fails ``several_components``. Returns (manifold, info)."""
    import manifold3d as m3d

    info: Dict[str, Any] = {"n_slivers_removed": 0, "sliver_area_removed_nm2": 0.0}
    if max_area_nm2 <= 0:
        return union, info
    parts = union.decompose()
    if len(parts) < 2:
        return union, info
    main = int(np.argmax([abs(p.volume()) for p in parts]))
    keep, removed_area = [], []
    for k, p in enumerate(parts):
        area = float(p.surface_area())
        if k == main or area >= max_area_nm2:
            keep.append(p)
        else:
            removed_area.append(area)
    if not removed_area:
        return union, info
    info.update(n_slivers_removed=len(removed_area), sliver_area_removed_nm2=float(sum(removed_area)))
    return (m3d.Manifold.compose(keep) if len(keep) > 1 else keep[0]), info


def _boxes_overlap(a, b) -> bool:
    return all(a[k] <= b[k + 3] and b[k] <= a[k + 3] for k in range(3))


def assemble_branch(trunk_record: Dict[str, Any], s: Sequence[float], theta: Sequence[float], pool: SpinePool, cfg: AssemblyConfig,
                    rng: Optional[np.random.Generator] = None, chooser: Optional[SpineChooser] = None) -> AssemblyResult:
    """``chooser``: how the pool spine of a placement is drawn (default uniform; ``SpineChooser(pool, ContextSelector)``
    matches the base size to the trunk radius at the placement)."""
    import manifold3d as m3d
    import trimesh

    rng = rng or np.random.default_rng(cfg.seed)
    chooser = chooser or SpineChooser(pool)
    trunk = densify(trunk_record, cfg.trunk_step_nm)
    origin = trunk.gamma.mean(axis=0)
    trunk.gamma = trunk.gamma - origin  # work near 0, shift back on output
    tv, tf = trunk_mesh(trunk, cfg.trunk_n_theta)
    trunk_mf, status = _manifold(tv, tf)
    trunk_mf = trunk_mf.as_original()  # a unique original id: its triangles stay identifiable after the union
    label_of_id = {int(trunk_mf.original_id()): 0}
    branch: Dict[str, Any] = {"length_nm": trunk.length, "n_placements": int(len(s)), "trunk_status": status, "seam_remesh": "none"}
    if status != "NoError":
        branch.update(status="failed", reason=f"trunk_mesh:{status}")
        return AssemblyResult(None, None, branch)

    accepted: List[Any] = []  # (manifold, bbox)
    spine_rows: List[Dict[str, Any]] = []
    for i, (s_i, th_i) in enumerate(zip(s, theta)):
        tries = cfg.max_tries if cfg.on_failure == "resample" else 1
        row: Dict[str, Any] = {"spine_index": i, "s": float(s_i), "theta": float(th_i)}
        reasons = []
        r_here = float(trunk.surface_frame(np.array([float(s_i)]), np.array([float(th_i)]))["radius"][0])
        for attempt in range(tries):
            sp = pool.spines[chooser.choose(rng, r_here)]
            pose = place(sp, trunk, float(s_i), float(th_i), cfg)
            reason = pose["reason"]
            mf = None
            if reason is None:
                mf, st = _manifold(pose["vertices"], sp.faces)
                if st != "NoError":
                    reason = f"spine_mesh:{st}"
            if reason is None:
                box = mf.bounding_box()
                for other, obox in accepted:
                    if _boxes_overlap(box, obox) and (mf ^ other).volume() > cfg.collision_volume_nm3:
                        reason = "collides"
                        break
            if reason is None:
                mf = mf.as_original()
                label_of_id[int(mf.original_id())] = i + 1
                accepted.append((mf, box))
                row.update(status="placed", spine_key=sp.key, attachment_method=sp.attachment_method, base_radius_nm=sp.base_radius_nm, delta_nm=pose["delta_nm"], attempts=attempt + 1,
                           radius_at_s=pose["radius_at_s"], penetration_fraction=pose.get("penetration_fraction", 0.0),
                           anchor_x=pose["anchor"][0] + origin[0], anchor_y=pose["anchor"][1] + origin[1], anchor_z=pose["anchor"][2] + origin[2])
                break
            reasons.append(reason)
        else:
            row.update(status="dropped", attempts=tries)
        row["failure_reasons"] = ";".join(reasons) if reasons else None
        spine_rows.append(row)

    union = m3d.Manifold.batch_boolean([trunk_mf] + [m for m, _ in accepted], m3d.OpType.Add) if accepted else trunk_mf
    union, sliver_info = drop_slivers(union, cfg.sliver_max_area_nm2)
    branch.update(sliver_info)

    face_labels = None

    def export(mf):
        nonlocal face_labels
        out = mf.to_mesh64()
        v = np.asarray(out.vert_properties, dtype=np.float64)[:, :3] + origin
        f = np.asarray(out.tri_verts, dtype=np.int64)
        face_labels = provenance_labels(out, len(f), label_of_id)
        return v, f, trimesh.Trimesh(v, f, process=False)

    verts, faces, mesh = export(union)
    areas = mesh.area_faces
    n_degenerate_raw = int((areas < 1e-6).sum())
    used_tol = 0.0
    if n_degenerate_raw and cfg.simplify_tolerance_nm > 0:
        # slivers where two surfaces nearly touch: collapse edges shorter than the tolerance (keeps the mesh manifold);
        # escalate x10, x50 if needed (the mesh edges are ~10-50 nm, a few nm do not change the geometry)
        for factor in (1.0, 10.0, 50.0):
            used_tol = float(cfg.simplify_tolerance_nm) * factor
            union = union.simplify(used_tol)
            verts, faces, mesh = export(union)
            areas = mesh.area_faces
            if not (areas < 1e-6).any():
                break
        # edge collapse pinches off new debris (chain Y, pw8 spine pool: 1153 of 1154 extra components were < 10000 nm^2,
        # 6-16 faces, almost all at tolerance 5 nm) -> remove the slivers once more on the simplified mesh
        union, after = drop_slivers(union, cfg.sliver_max_area_nm2)
        branch["n_slivers_removed_after_simplify"] = after["n_slivers_removed"]
        if after["n_slivers_removed"]:
            branch["n_slivers_removed"] += after["n_slivers_removed"]
            branch["sliver_area_removed_nm2"] += after["sliver_area_removed_nm2"]
            verts, faces, mesh = export(union)
            areas = mesh.area_faces
    n_flips = 0
    if (areas < 1e-6).any():
        # needles survive edge collapse: flip their longest edge (topology-preserving, keeps the surface closed)
        faces, n_flips = flip_needles(verts, faces)
        mesh = trimesh.Trimesh(verts, faces, process=False)
        areas = mesh.area_faces
    if face_labels is not None:
        branch["n_faces_spine"] = int((face_labels > 0).sum())
        branch["n_faces_unknown_origin"] = int((face_labels < 0).sum())
    branch["n_degenerate_faces_before_simplify"] = n_degenerate_raw
    branch["simplify_tolerance_used_nm"] = used_tol
    branch["n_needle_flips"] = int(n_flips)
    n_placed = sum(r["status"] == "placed" for r in spine_rows)
    branch.update(
        status="ok", reason=None, n_spines_placed=int(n_placed), n_spines_dropped=int(len(spine_rows) - n_placed),
        union_status=str(union.status()).split(".")[-1], n_vertices=int(len(verts)), n_faces=int(len(faces)),
        watertight=bool(mesh.is_watertight), winding_consistent=bool(mesh.is_winding_consistent),
        n_components=int(len(mesh.split(only_watertight=False))) if len(faces) else 0,
        n_degenerate_faces=int((areas < 1e-6).sum()), volume_nm3=float(mesh.volume), area_nm2=float(areas.sum()), genus=int(union.genus()),
        volume_trunk_nm3=float(trunk_mf.volume()),
    )
    problems = [name for name, bad in (("not_watertight", not branch["watertight"]), ("inconsistent_winding", not branch["winding_consistent"]),
                                       ("several_components", branch["n_components"] != 1), ("degenerate_faces", branch["n_degenerate_faces"] > 0),
                                       ("non_positive_volume", branch["volume_nm3"] <= 0)) if bad]
    if problems:
        branch.update(status="invalid", reason=";".join(problems))
    if branch["n_components"] > 1:
        import json

        branch["components_json"] = json.dumps(component_report(mesh, spine_rows), default=float)
    return AssemblyResult(verts, faces, branch, spine_rows, face_labels)


def config_dict(cfg: AssemblyConfig) -> Dict[str, Any]:
    return asdict(cfg)
