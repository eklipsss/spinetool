"""Integrity check of generated twin samples, and comparison of two generations of the same samples (2026-12-13).

Check (after a power loss or a killed run): the newest ``--newest`` sample folders of every ``--dir`` (by the time of their last
written file) are read in full (twins.check_sample: point cloud length, mesh counts and last face, JSON); broken folders are MOVED
to ``<repo>/trash/<time>_<tag>_<sample>`` (never deleted), so that generate_spine_twins.py regenerates them on resume:

    python scripts\\neuron_model\\check_twin_samples.py --dir <run>\\meshes\\twins_v3_val_seed1 <run>\\meshes\\twins_v3_val_seed2 --newest 600

Compare (the generation speed-up of 2026-12-13 against the samples of the old code): samples present in both folders are compared
file by file (SHA-256) and by the largest coordinate difference of the point clouds; exit code 1 if that difference exceeds
``--tol-nm`` (point clouds are written in nm):

    python scripts\\neuron_model\\check_twin_samples.py --compare <run>\\meshes\\speedcheck_seed1 <run>\\meshes\\twins_v3_val_seed1
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from src.neuron_model.spine_generation.twins import check_sample, sample_complete  # noqa: E402

COMPARED = ("generated_pointcloud.ply", "generated_mesh_raw.off", "generated_mesh_postprocessed.off")


def _last_write(d: Path) -> float:
    times = [p.stat().st_mtime for p in d.iterdir() if p.is_file()]
    return max(times) if times else d.stat().st_mtime


def _read_ply_points(path: Path) -> np.ndarray:
    data = path.read_bytes()
    end = data.find(b"end_header\n") + len(b"end_header\n")
    header = data[:end].decode("ascii").split("\n")
    n_props = sum(1 for line in header if line.startswith("property float"))
    return np.frombuffer(data, dtype="<f4", offset=end).reshape(-1, n_props)[:, :3].astype(np.float64)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(dirs, newest: int, trash_root: Path) -> int:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    n_broken = 0
    for root in dirs:
        root = Path(root)
        if not root.exists():
            print(f"{root}: no folder, skipped")
            continue
        samples = [d for d in root.iterdir() if d.is_dir() and d.name.startswith("sample_")]
        samples.sort(key=_last_write, reverse=True)
        checked = samples[:newest] if newest > 0 else samples
        broken = [(d, r) for d in checked if (r := check_sample(d)) is not None]
        incomplete_old = sum(1 for d in samples[len(checked):] if not sample_complete(d))
        print(f"{root.name}: {len(samples)} sample folders, newest {len(checked)} read in full, broken {len(broken)}; "
              f"older folders without all files (regenerated on resume anyway) {incomplete_old}")
        for d, reason in broken:
            target = trash_root / f"{stamp}_{root.name}_{d.name}"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(d), str(target))
            print(f"  {d.name}: {reason} -> {target}")
        n_broken += len(broken)
    return n_broken


def compare(new: Path, old: Path, tol_nm: float) -> int:
    names = sorted(d.name for d in new.iterdir() if d.is_dir() and sample_complete(d) and sample_complete(old / d.name))
    if not names:
        print(f"no complete samples common to {new} and {old}")
        return 1
    same = {f: 0 for f in COMPARED}
    max_diff = 0.0
    for name in names:
        for f in COMPARED:
            a, b = new / name / f, old / name / f
            if a.exists() and b.exists() and _sha(a) == _sha(b):
                same[f] += 1
        pa, pb = _read_ply_points(new / name / COMPARED[0]), _read_ply_points(old / name / COMPARED[0])
        max_diff = max(max_diff, float(np.abs(pa - pb).max()) if pa.shape == pb.shape else float("inf"))
    print(f"{len(names)} samples in both folders")
    for f in COMPARED:
        print(f"  {f}: identical in {same[f]} of {len(names)}")
    print(f"  largest point-cloud coordinate difference {max_diff:.3g} nm (tolerance {tol_nm} nm)")
    ok = max_diff <= tol_nm
    print("EQUIVALENT" if ok else "DIFFERENT: keep the old code for the rest of this generation")
    return 0 if ok else 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", nargs="+", type=Path, help="sample folders <run>/meshes/<tag> to check")
    ap.add_argument("--newest", type=int, default=600, help="read in full only the N most recently written samples (0 = all)")
    ap.add_argument("--trash-root", type=Path, default=REPO_ROOT / "trash")
    ap.add_argument("--compare", nargs=2, type=Path, metavar=("NEW", "OLD"))
    ap.add_argument("--tol-nm", type=float, default=1.0)
    args = ap.parse_args()
    if args.compare:
        sys.exit(compare(args.compare[0], args.compare[1], args.tol_nm))
    if not args.dir:
        ap.error("--dir or --compare")
    n = check(args.dir, args.newest, args.trash_root)
    print(f"broken samples moved to {args.trash_root}: {n}")


if __name__ == "__main__":
    main()
