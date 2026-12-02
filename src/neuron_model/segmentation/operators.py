"""Mesh operators for DiffusionNet (Sharp, Attaiki, Crane, Ovsjanikov 2022, ACM TOG 41(3)), written from the paper.

For a mesh with vertices X (um, one global scale for every mesh: no per-shape normalisation, so a spine keeps its
physical size whatever the branch length) the precomputation gives

- the lumped mass M (vertex areas) and the cotangent Laplacian L (``robust_laplacian`` if installed: intrinsic
  Delaunay, robust on non-manifold EM meshes; else the plain cotangent formula with non-negative clamping);
- the first k eigenpairs of the generalised problem L phi = lambda M phi (spectral basis of the heat diffusion);
- the tangent-plane gradient operators G_x, G_y [V, V] (least squares over the 1-ring, in a per-vertex frame built from
  the area-weighted normal), used by the spatial-gradient features.

Everything is float32 numpy / scipy sparse; ``cache_path`` stores it next to the sample (the eigen solve dominates:
seconds for 10^4 vertices, about a minute for 10^5).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import scipy.sparse as sp

OPERATOR_VERSION = 2  # 2: eigenvectors stored as float16 (half the disk; ~1e-3 relative precision)
UNIT_NM = 1000.0  # positions are passed in um


def vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])  # area-weighted (twice the area)
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    bad = norm[:, 0] < 1e-12
    n[bad] = [0.0, 0.0, 1.0]
    norm[bad] = 1.0
    return n / norm


def cotangent_laplacian(v: np.ndarray, f: np.ndarray):
    """(L, M): cotangent stiffness (positive semi-definite, negative off-diagonal weights clamped to 0) and the
    barycentric lumped mass (one third of the incident face areas)."""
    n = len(v)
    rows, cols, vals = [], [], []
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        u = v[f[:, a]] - v[f[:, c]]
        w = v[f[:, b]] - v[f[:, c]]
        cot = np.einsum("ij,ij->i", u, w) / np.maximum(np.linalg.norm(np.cross(u, w), axis=1), 1e-12)
        cot = np.maximum(cot, 0.0) * 0.5
        rows += [f[:, a], f[:, b]]
        cols += [f[:, b], f[:, a]]
        vals += [-cot, -cot]
    w = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    lap = w - sp.diags(np.asarray(w.sum(axis=1)).ravel())
    area = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    mass = np.zeros(n)
    for k in range(3):
        np.add.at(mass, f[:, k], area / 3.0)
    return lap.tocsr(), sp.diags(mass).tocsr()


def laplacian(v: np.ndarray, f: np.ndarray, backend: str = "auto"):
    if backend in ("auto", "robust"):
        try:
            import robust_laplacian

            L, M = robust_laplacian.mesh_laplacian(np.asarray(v, dtype=np.float64), np.asarray(f, dtype=np.int64))
            return sp.csr_matrix(L), sp.csr_matrix(M), "robust"
        except ImportError:
            if backend == "robust":
                raise
    L, M = cotangent_laplacian(v, f)
    return L, M, "cotangent"


def spectral_basis(L, M, k: int):
    """First k eigenpairs of L phi = lambda M phi (shift-invert around 0; a tiny diagonal shift makes L definite)."""
    from scipy.sparse.linalg import eigsh

    n = L.shape[0]
    k = int(min(k, n - 2))
    mass = M.diagonal()
    eps = 1e-8 * max(float(mass.mean()), 1e-12)
    for attempt in range(4):
        try:
            evals, evecs = eigsh(L + eps * M, k=k, M=M, sigma=-eps, which="LM")
            break
        except Exception:
            eps *= 100.0
    else:
        raise RuntimeError("eigen decomposition failed")
    order = np.argsort(evals)
    evals = np.clip(evals[order], 0.0, None)
    return evals.astype(np.float32), evecs[:, order].astype(np.float32)


def gradient_operators(v: np.ndarray, f: np.ndarray, normals: np.ndarray):
    """G_x, G_y: for each vertex i the least-squares gradient over its 1-ring in a tangent frame (e1, e2) of the vertex
    normal: rows of D = edge vectors projected to the frame, grad f_i = (D^T W D + eps I)^-1 D^T W (f_j - f_i), W =
    inverse squared edge length (closer neighbours count more)."""
    n = len(v)
    edges = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)
    i = np.concatenate([edges[:, 0], edges[:, 1]])
    j = np.concatenate([edges[:, 1], edges[:, 0]])
    ref = np.where(np.abs(normals[:, 0:1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    e1 = ref - np.einsum("ij,ij->i", ref, normals)[:, None] * normals
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(normals, e1)
    d = v[j] - v[i]
    dx = np.einsum("ij,ij->i", d, e1[i])
    dy = np.einsum("ij,ij->i", d, e2[i])
    w = 1.0 / np.maximum(dx * dx + dy * dy, 1e-12)
    a11 = np.bincount(i, w * dx * dx, n)
    a12 = np.bincount(i, w * dx * dy, n)
    a22 = np.bincount(i, w * dy * dy, n)
    reg = 1e-6 * (a11 + a22 + 1e-12)
    a11, a22 = a11 + reg, a22 + reg
    det = a11 * a22 - a12 * a12
    inv11, inv12, inv22 = a22 / det, -a12 / det, a11 / det
    # grad_x(i) = sum_j [inv11 w dx + inv12 w dy](f_j - f_i), same for y
    cx = (inv11[i] * dx + inv12[i] * dy) * w
    cy = (inv12[i] * dx + inv22[i] * dy) * w
    gx = sp.coo_matrix((cx, (i, j)), shape=(n, n)).tocsr()
    gy = sp.coo_matrix((cy, (i, j)), shape=(n, n)).tocsr()
    gx = gx - sp.diags(np.asarray(gx.sum(axis=1)).ravel())
    gy = gy - sp.diags(np.asarray(gy.sum(axis=1)).ravel())
    return gx.astype(np.float32).tocsr(), gy.astype(np.float32).tocsr()


def compute_operators(vertices_nm: np.ndarray, faces: np.ndarray, k_eig: int = 128, backend: str = "auto") -> Dict[str, Any]:
    v = np.asarray(vertices_nm, dtype=np.float64) / UNIT_NM
    f = np.asarray(faces, dtype=np.int64)
    L, M, used = laplacian(v, f, backend)
    evals, evecs = spectral_basis(L, M, k_eig)
    normals = vertex_normals(v, f)
    gx, gy = gradient_operators(v, f, normals)
    return {"mass": M.diagonal().astype(np.float32), "evals": evals, "evecs": evecs, "gradX": gx, "gradY": gy,
            "laplacian_backend": used, "k_eig": int(len(evals)), "version": OPERATOR_VERSION}


def hks(evals: np.ndarray, evecs: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Heat kernel signature HKS_t(x) = sum_k exp(-lambda_k t) phi_k(x)^2 for times in um^2, each scale divided by its
    mean over the vertices (the usual scale normalisation, Sun et al. 2009)."""
    h = (evecs[:, :, None] ** 2 * np.exp(-evals[None, :, None] * times[None, None, :])).sum(axis=1)
    return (h / np.maximum(h.mean(axis=0, keepdims=True), 1e-12)).astype(np.float32)


def save_operators(path: Path, ops: Dict[str, Any]) -> None:
    """Only the spectral part (mass, eigenvalues, float16 eigenvectors) is stored: the gradient operators are ~40 % of
    the file and cost ~0.05 s per 18 000 vertices to rebuild (2026-12-03: the full cache of chain AX filled the disk).
    Written to a temporary name and renamed, so an interrupted write never leaves a truncated cache file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, mass=ops["mass"], evals=ops["evals"], evecs=np.asarray(ops["evecs"], dtype=np.float16),
                        n=np.array(len(ops["mass"])), version=np.array(ops["version"]), backend=np.array(ops["laplacian_backend"]))
    tmp.replace(path)


def load_operators(path: Path, vertices_nm=None, faces=None) -> Dict[str, Any]:
    """Spectral part from the file; the gradients are rebuilt from the mesh (``vertices_nm``, ``faces``) when given."""
    with np.load(path) as z:
        ops = {"mass": z["mass"], "evals": z["evals"], "evecs": z["evecs"].astype(np.float32), "n": int(z["n"]),
               "version": int(z["version"]), "laplacian_backend": str(z["backend"]), "k_eig": int(len(z["evals"]))}
        if "gx_row" in z.files:  # caches written before 2026-12-03 stored the gradients
            n = ops["n"]
            ops["gradX"] = sp.coo_matrix((z["gx_val"], (z["gx_row"], z["gx_col"])), shape=(n, n)).tocsr()
            ops["gradY"] = sp.coo_matrix((z["gy_val"], (z["gy_row"], z["gy_col"])), shape=(n, n)).tocsr()
    if "gradX" not in ops and vertices_nm is not None:
        v = np.asarray(vertices_nm, dtype=np.float64) / UNIT_NM
        f = np.asarray(faces, dtype=np.int64)
        ops["gradX"], ops["gradY"] = gradient_operators(v, f, vertex_normals(v, f))
    return ops


def cache_key(sample_path: Path) -> str:
    """Unique cache name of a sample: ``<parent>__<stem>_<hash of the full path>``. Before 2026-12-03 the key was the stem
    alone, and in a flat cache folder the real samples of different neurons (all named ``limb_XXX__branch_YYY``) shared
    one file: training read the operators of another mesh (chain AX5a: mask of 38 270 vertices against 26 147)."""
    import hashlib

    sample_path = Path(sample_path)
    h = hashlib.sha1(str(sample_path.resolve()).encode("utf-8")).hexdigest()[:10]
    return f"{sample_path.parent.name}__{sample_path.stem}_{h}"


def operators_for(sample_path: Path, vertices_nm, faces, k_eig: int = 128, cache_dir: Optional[Path] = None, backend: str = "auto") -> Dict[str, Any]:
    """Cached operators: ``<cache_dir or sample dir>/<cache_key>.ops_k<k>.npz``; recomputed when missing, of another
    version or of another number of vertices than the mesh."""
    sample_path = Path(sample_path)
    n_vertices = len(vertices_nm)
    cache = (Path(cache_dir) if cache_dir else sample_path.parent) / f"{cache_key(sample_path)}.ops_k{k_eig}.npz"
    if cache.exists():
        try:
            ops = load_operators(cache, vertices_nm, faces)
            if ops["version"] == OPERATOR_VERSION and ops["n"] == n_vertices:
                return ops
        except Exception:
            pass
    ops = compute_operators(vertices_nm, faces, k_eig, backend)
    cache.parent.mkdir(parents=True, exist_ok=True)
    save_operators(cache, ops)
    return ops
