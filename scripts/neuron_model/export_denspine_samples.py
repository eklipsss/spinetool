"""DenSpineEM (external test, manual spine labels) -> spine-segmentation samples (``src/neuron_model/segmentation/external.py``).

Download (public, MIT, huggingface.co/datasets/pytc/DenSpineEM): the folders ``seg_den_1000000_10000`` (M50, Kasthuri),
``mouse_1000000_10000`` (M10) and, only for models NOT trained on H01, ``human_1000000_10000`` (H10 is cut from H01):
    python scripts/neuron_model/export_denspine_samples.py --download --root <dir> --parts seg_den mouse
Export (Windows: --remesh-edge-nm 95 = the edge of the training meshes; pymeshlab):
    python scripts/neuron_model/export_denspine_samples.py --root <dir> --parts seg_den mouse --remesh-edge-nm 95 --out <samples>

Writes ``<out>/denspine_<part>/<crop>.npz`` (vertices nm, faces, manual vertex labels, ``eval_xyz`` / ``eval_label``
labelled points, skeleton) and ``<out>/index_denspine.parquet`` (split ``test``; the grouping unit ``neuron_id`` = the
dendrite). Evaluate with ``evaluate_spine_segmentation.py --split test --reference vertex_label points``.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.neuron_model.segmentation.external import denspine_crop_sample  # noqa: E402
from src.neuron_model.segmentation.samples import index_row, save_sample  # noqa: E402

HF = "https://huggingface.co/datasets/pytc/DenSpineEM"


def download(root: Path, parts) -> None:
    for part in parts:
        folder = f"{part}_1000000_10000"
        with urllib.request.urlopen(f"https://huggingface.co/api/datasets/pytc/DenSpineEM/tree/main/{folder}") as r:
            files = [x["path"] for x in json.loads(r.read()) if x.get("type") == "file"]
        (root / folder).mkdir(parents=True, exist_ok=True)
        for k, f in enumerate(files, 1):
            target = root / f
            if target.exists():
                try:  # a truncated file of an interrupted download (2026-12-02: full disk) is fetched again
                    import zipfile

                    if not target.suffix == ".npz" or zipfile.is_zipfile(target):
                        continue
                except OSError:
                    pass
            tmp = target.with_name(target.name + ".part")
            urllib.request.urlretrieve(f"{HF}/resolve/main/{f}", tmp)
            tmp.replace(target)
            print(f"{part}: {k}/{len(files)} {f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="folder with <part>_1000000_10000/")
    ap.add_argument("--parts", nargs="+", default=["seg_den", "mouse"], choices=["seg_den", "mouse", "human"])
    ap.add_argument("--download", action="store_true", help="download the point-cloud folders of --parts into --root and stop")
    ap.add_argument("--remesh-edge-nm", type=float, default=0.0)
    ap.add_argument("--bin-xy", type=float, default=24.0)
    ap.add_argument("--bin-z", type=float, default=30.0)
    ap.add_argument("--n-eval-points", type=int, default=100_000)
    ap.add_argument("--limit", type=int, default=0, help="first N crops per part (smoke tests)")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.download:
        download(args.root, args.parts)
        return
    if args.out is None:
        ap.error("--out is required for the export")
    rows = []
    for part in args.parts:
        # spanning_paths.npz is the index of the crops, not a crop; filter BEFORE sorting by number (int and str do not compare)
        files = sorted((f for f in (args.root / f"{part}_1000000_10000").glob("*.npz") if f.stem.isdigit()), key=lambda p: int(p.stem))
        if not files:
            raise SystemExit(f"no crops in {args.root / f'{part}_1000000_10000'}")
        if args.limit:
            files = files[: args.limit]
        for f in files:
            try:
                s = denspine_crop_sample(f, part, bin_xy=args.bin_xy, bin_z=args.bin_z, remesh_edge_nm=args.remesh_edge_nm or None,
                                         n_eval_points=args.n_eval_points, seed=int(f.stem))
            except Exception as exc:  # one broken crop must not stop the export
                print(f"{part}/{f.name}: {exc!r}", flush=True)
                continue
            path = save_sample(args.out / f"denspine_{part}" / f"{f.stem}.npz", s["vertices"], s["faces"], s["vertex_label"], s["meta"],
                               eval_xyz=s["eval_xyz"], eval_label=s["eval_label"], skeleton=s["skeleton"])
            rows.append(index_row(path, args.out, {**s, "meta": s["meta"]}))
        print(f"{part}: {sum(r['source'] == f'denspine_{part}' for r in rows)} crops", flush=True)
    idx = pd.DataFrame(rows)
    if idx.empty:  # an empty index would make the next run skip the export (2026-12-05)
        raise SystemExit("no crop could be exported: index not written")
    args.out.mkdir(parents=True, exist_ok=True)
    idx.to_parquet(args.out / "index_denspine.parquet", index=False)
    print(f"{len(idx)} DenSpineEM samples ({idx['neuron_id'].nunique() if len(idx) else 0} dendrites) -> {args.out / 'index_denspine.parquet'}")


if __name__ == "__main__":
    main()
