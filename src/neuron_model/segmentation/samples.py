"""One sample format for spine segmentation of dendrite branch meshes.

A sample is an ``.npz`` file:

- ``vertices`` [V, 3] float64, nm (the source frame: assembly frame for synthetic, EM frame for real);
- ``faces`` [F, 3] int64;
- ``vertex_label`` [V] int32: 0 trunk, k > 0 spine instance k, -1 unknown;
- ``vertex_label_alt`` [V] int32 (optional): a second labelling of the same vertices (real Minnie65: NEURD
  ``spines_neurd/`` when the primary is ``spines/``);
- ``synapse_xyz`` [S, 3] float64 nm and ``synapse_spine`` [S] int8 (optional): VORTEX postsynaptic points whose nearest
  vertex of the neuron lies on this branch, 1 = tagged "spine", 0 = tagged "shaft" (an independent, manual reference);
- ``meta``: JSON string (source, neuron_id, branch, label_source, ...).

Synthetic labels are exact (face provenance of the boolean union, ``branch_assembly.assemble``); a vertex on the seam
takes the label of the larger incident area. Real labels: the spine meshes of the dataset are sub-meshes of
``branch_mesh.off`` (checked on 3 Minnie65 neurons: every spine vertex matches a branch vertex after rounding to 1e-3 nm).
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np


def face_to_vertex_labels(n_vertices: int, faces: np.ndarray, face_labels: np.ndarray, face_areas: Optional[np.ndarray] = None) -> np.ndarray:
    """Vertex label = the label with the largest incident face area (unknown faces, -1, are ignored; a vertex with only
    unknown faces stays -1)."""
    faces = np.asarray(faces, dtype=np.int64)
    face_labels = np.asarray(face_labels, dtype=np.int64)
    w = np.ones(len(faces)) if face_areas is None else np.asarray(face_areas, dtype=float)
    keep = face_labels >= 0
    vert = faces[keep].ravel()
    lab = np.repeat(face_labels[keep], 3)
    weight = np.repeat(w[keep], 3)
    out = np.full(int(n_vertices), -1, dtype=np.int32)
    if not len(vert):
        return out
    # sum the incident area per (vertex, label), then take the arg-max label per vertex
    key = vert * (int(lab.max()) + 1) + lab
    uniq, inv = np.unique(key, return_inverse=True)
    total = np.bincount(inv, weights=weight)
    uv, ul = uniq // (int(lab.max()) + 1), uniq % (int(lab.max()) + 1)
    order = np.lexsort((-total, uv))  # by vertex, largest area first
    first = np.r_[True, uv[order][1:] != uv[order][:-1]]
    out[uv[order][first]] = ul[order][first]
    return out


def save_sample(path: Path, vertices, faces, vertex_label, meta: Dict[str, Any], **extra) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"vertices": np.asarray(vertices, dtype=np.float64), "faces": np.asarray(faces, dtype=np.int64),
              "vertex_label": np.asarray(vertex_label, dtype=np.int32), "meta": np.array(json.dumps(meta, default=str))}
    arrays.update({k: np.asarray(v) for k, v in extra.items() if v is not None})
    np.savez_compressed(path, **arrays)
    return path


def load_sample(path: Path) -> Dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    out["meta"] = json.loads(str(out["meta"]))
    m = out["meta"]
    # real branches exported before 2026-12-02 have no vertex_label_alt where spines_neurd/ is absent (= NEURD found no
    # spines there): read it as an empty labelling. The alt labelling was requested for every real Minnie65 export
    # (label_source spines, default --alt spines_neurd); synthetic / DenSpineEM samples have no second labelling.
    if "vertex_label_alt" not in out and m.get("alt_requested", m.get("label_source") == "spines"):
        out["vertex_label_alt"] = np.zeros(len(out["vertices"]), dtype=np.int32)
        m["alt_label_empty_folder"] = True
    return out


def index_row(path: Path, out: Path, s: Dict[str, Any]) -> Dict[str, Any]:
    """Row of an ``index_*.parquet``: relative path, source, neuron, split, sizes, spine counts, synapse / point counts."""
    vl = np.asarray(s["vertex_label"])
    m = s["meta"]
    row = {"path": str(Path(path).relative_to(out)), "source": m.get("source"), "neuron_id": m.get("neuron_id"), "branch": m.get("branch"),
           "split": m.get("split"), "n_vertices": int(len(s["vertices"])), "n_faces": int(len(s["faces"])),
           "n_spines": int(len(np.unique(vl[vl > 0]))), "spine_vertex_fraction": float((vl > 0).mean())}
    if "vertex_label_alt" in s:
        alt = np.asarray(s["vertex_label_alt"])
        row.update(n_spines_alt=int(len(np.unique(alt[alt > 0]))), spine_vertex_fraction_alt=float((alt > 0).mean()))
    if "synapse_spine" in s:
        row.update(n_synapse_spine=int((np.asarray(s["synapse_spine"]) == 1).sum()), n_synapse_shaft=int((np.asarray(s["synapse_spine"]) == 0).sum()))
    if "eval_label" in s:
        row.update(n_eval_points=int(len(s["eval_label"])))
    return row


# ---------------------------------------------------------------------------------------------------------------------
# synthetic branches (assemble_branches.py output with labels/)
# ---------------------------------------------------------------------------------------------------------------------


def remesh_isotropic(vertices: np.ndarray, faces: np.ndarray, edge_nm: float, iterations: int = 5):
    """Isotropic remeshing to a target edge length (pymeshlab ``meshing_isotropic_explicit_remeshing``; Windows - pymeshlab
    does not load in the mac environment). Why: the Minnie65 EM branch meshes are near-uniform with a median edge of
    ~95 nm (~140 vertices / um^2), the assembled synthetic branches have ~10 nm edges on the Poisson spines; without
    remeshing the mesh density alone would separate the domains and the operators would be ~100x larger."""
    import pymeshlab

    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(vertices, dtype=np.float64), face_matrix=np.asarray(faces, dtype=np.int32)))
    absolute = getattr(pymeshlab, "PureValue", None) or getattr(pymeshlab, "AbsoluteValue")  # renamed in pymeshlab 2023.12
    ms.meshing_isotropic_explicit_remeshing(targetlen=absolute(float(edge_nm)), iterations=int(iterations))
    m = ms.current_mesh()
    return np.asarray(m.vertex_matrix(), dtype=np.float64), np.asarray(m.face_matrix(), dtype=np.int64)


def transfer_face_labels(src_vertices: np.ndarray, src_faces: np.ndarray, src_face_labels: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Label of the nearest source face (by face centroid) for each point. Exact enough when the source mesh is much finer
    than the target (assembled branches: ~10 nm edges against ~95 nm after remeshing): the error is confined to the seam."""
    from scipy.spatial import cKDTree

    centroids = np.asarray(src_vertices, dtype=np.float64)[np.asarray(src_faces)].mean(axis=1)
    _, idx = cKDTree(centroids).query(np.asarray(points, dtype=np.float64))
    return np.asarray(src_face_labels)[idx].astype(np.int32)


def synthetic_sample(assembly_dir: Path, branch_index: int, meta: Optional[Dict[str, Any]] = None, remesh_edge_nm: Optional[float] = None) -> Dict[str, Any]:
    """Vertices, faces and exact vertex labels of one assembled branch (``meshes/branch_<i>.ply`` + ``labels/branch_<i>.npz``).
    ``remesh_edge_nm``: isotropic remeshing first (``remesh_isotropic``); the labels of the new faces come from the
    nearest face of the fine assembled mesh (``transfer_face_labels``, at the new face centroids)."""
    import trimesh

    assembly_dir = Path(assembly_dir)
    mesh = trimesh.load(assembly_dir / "meshes" / f"branch_{branch_index:05d}.ply", process=False, force="mesh")
    with np.load(assembly_dir / "labels" / f"branch_{branch_index:05d}.npz") as z:
        face_label = z["face_label"]
    if len(face_label) != len(mesh.faces):
        raise ValueError(f"branch {branch_index}: {len(face_label)} labels for {len(mesh.faces)} faces")
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    extra = {}
    if remesh_edge_nm:
        v2, f2 = remesh_isotropic(v, f, remesh_edge_nm)
        face_label = transfer_face_labels(v, f, face_label, v2[f2].mean(axis=1))
        extra = {"remesh_edge_nm": float(remesh_edge_nm), "n_vertices_before_remesh": int(len(v))}
        v, f = v2, f2
        mesh = trimesh.Trimesh(v, f, process=False)
    vl = face_to_vertex_labels(len(v), f, face_label, mesh.area_faces)
    return {"vertices": v, "faces": f, "vertex_label": vl,
            "meta": {"source": "synthetic", "assembly": str(assembly_dir), "branch_index": int(branch_index), "label_source": "provenance", **extra, **(meta or {})}}


# ---------------------------------------------------------------------------------------------------------------------
# real branches (raw layout <dataset>/<neuron>/limb_*/branch_*/{branch_mesh.off, spines/, spines_neurd/})
# ---------------------------------------------------------------------------------------------------------------------


def submesh_vertex_labels(vertices: np.ndarray, spine_files: Sequence[Path], decimals: int = 3) -> Dict[str, Any]:
    """Instance label per branch vertex from spine meshes that are sub-meshes of the branch mesh (vertex coordinates
    matched after rounding). A vertex claimed by two spine files keeps the first; unmatched spine vertices are counted."""
    from ..spine_geometry import load_trimesh

    key = {tuple(v): i for i, v in enumerate(np.round(np.asarray(vertices, dtype=np.float64), decimals))}
    labels = np.zeros(len(vertices), dtype=np.int32)
    n_unmatched = n_conflict = 0
    for k, f in enumerate(spine_files, start=1):
        for v in np.round(np.asarray(load_trimesh(f, process=False).vertices, dtype=np.float64), decimals):
            i = key.get(tuple(v))
            if i is None:
                n_unmatched += 1
            elif labels[i] == 0:
                labels[i] = k
            elif labels[i] != k:
                n_conflict += 1
    return {"labels": labels, "n_spines": len(spine_files), "n_unmatched": n_unmatched, "n_conflict": n_conflict}


def real_branch_sample(branch_dir: Path, *, primary: str = "spines", alt: Optional[str] = "spines_neurd", meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    from ..spine_geometry import load_trimesh

    branch_dir = Path(branch_dir)
    mesh = load_trimesh(branch_dir / "branch_mesh.off", process=False)
    v = np.asarray(mesh.vertices, dtype=np.float64)
    a = submesh_vertex_labels(v, sorted(Path(p) for p in glob.glob(str(branch_dir / primary / "*.off"))))
    out = {"vertices": v, "faces": np.asarray(mesh.faces, dtype=np.int64), "vertex_label": a["labels"],
           "meta": {"label_source": primary, "n_spines": a["n_spines"], "n_unmatched_spine_vertices": a["n_unmatched"],
                    "n_conflict_vertices": a["n_conflict"], **(meta or {})}}
    if alt:
        # no <alt>/ folder = the second segmentation found no spines on this branch (the folders exist only where there are
        # spines, as for spines/): an EMPTY labelling, not a missing one (2026-12-02: chain AX4 failed on such branches)
        b = submesh_vertex_labels(v, sorted(Path(p) for p in glob.glob(str(branch_dir / alt / "*.off"))))
        out["vertex_label_alt"] = b["labels"]
        out["meta"].update(alt_label_source=alt, n_spines_alt=b["n_spines"], alt_requested=True)
    else:
        out["meta"]["alt_requested"] = False
    return out


def attach_synapses(samples: List[Dict[str, Any]], xyz: np.ndarray, is_spine: np.ndarray, max_dist_nm: float = 300.0) -> List[int]:
    """Give every sample of ONE neuron the synapse points whose nearest vertex over all its branches lies on it (within
    ``max_dist_nm``; VORTEX points are ~70 nm from the mesh, p90 ~190 nm on 3 Minnie65 neurons). Returns per-sample counts."""
    from scipy.spatial import cKDTree

    counts = [0] * len(samples)
    if not len(samples):
        return counts
    if not len(xyz):
        for s in samples:
            s["synapse_xyz"], s["synapse_spine"] = np.zeros((0, 3)), np.zeros(0, dtype=np.int8)
        return counts
    owner = np.concatenate([np.full(len(s["vertices"]), k) for k, s in enumerate(samples)])
    tree = cKDTree(np.concatenate([s["vertices"] for s in samples]))
    d, idx = tree.query(np.asarray(xyz, dtype=float))
    for k, s in enumerate(samples):
        m = (owner[idx] == k) & (d <= max_dist_nm)
        s["synapse_xyz"] = np.asarray(xyz, dtype=float)[m]
        s["synapse_spine"] = np.asarray(is_spine, dtype=np.int8)[m]
        counts[k] = int(m.sum())
    return counts


def vortex_points(metadata_dir: Path, neuron_ids: Iterable[int]) -> Dict[int, Dict[str, np.ndarray]]:
    """VORTEX postsynaptic points tagged spine / shaft per neuron (nm), via ``axon_validation.load_synapse_points``."""
    from ..axon_validation import load_synapse_points

    pts = load_synapse_points(Path(metadata_dir), [int(n) for n in neuron_ids])
    pts = pts[pts["kind"].isin(["post_spine", "post_shaft"])]
    out = {}
    for n, g in pts.groupby("neuron_id"):
        out[int(n)] = {"xyz": g[["x", "y", "z"]].to_numpy(float), "is_spine": (g["kind"] == "post_spine").to_numpy(np.int8)}
    return out
