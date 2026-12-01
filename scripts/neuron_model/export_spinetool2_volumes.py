"""Synthetic training volumes for stage 4 of SpineTool2 from assembled branches with exact labels
(``src/neuron_model/segmentation/volumes.py``; pilot P1.7).

    python scripts/neuron_model/export_spinetool2_volumes.py --assembly <tp-dir>/assembly_seg --mode confocal --n 200 \
        --out <dir>/spinetool2_confocal [--threshold 0.15 --sigma-xy-nm 90 --sigma-z-nm 270]

Writes ``<out>/<name>/{image,mask,shaft,spines,spine_instances}.tif`` (z, y, x) and ``<out>/description_stage4_synthetic.json``
in the format of ``plugins/ai_segmentation/data_preprocessing/CVstage4/*.json`` (absolute paths). Then, in the SpineTool2
environment, its own scripts add the skeleton, segments, VSOT labels and distance maps:
    stage4_sceleton.py (json) -> stage4_vsot.py -> stage4_distance.py --json_path ... -> stage4.py --json_path ... --mode train
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.neuron_model.segmentation.volumes import labelled_volumes, write_item  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assembly", type=Path, required=True)
    ap.add_argument("--mode", choices=["exact", "confocal"], default="confocal")
    ap.add_argument("--scale-um", type=float, nargs=3, help="[z y x] um (default: exact 0.03 0.024 0.024, confocal 0.1 0.022 0.022)")
    ap.add_argument("--threshold", type=float, default=0.15, help="confocal: fraction of the full-fill intensity")
    ap.add_argument("--sigma-xy-nm", type=float, default=90.0)
    ap.add_argument("--sigma-z-nm", type=float, default=270.0)
    ap.add_argument("--noise-sd", type=float, default=0.0)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    import trimesh

    table = pd.read_parquet(args.assembly / "assembly_branches.parquet")
    table = table[(table["status"] == "ok") & table.get("labels_path", pd.Series(index=table.index, dtype=object)).notna()]
    table = table.sample(n=min(args.n, len(table)), random_state=args.seed).sort_values("branch_index")
    entries = []
    for _, r in table.iterrows():
        i = int(r["branch_index"])
        mesh = trimesh.load(args.assembly / "meshes" / f"branch_{i:05d}.ply", process=False, force="mesh")
        with np.load(args.assembly / "labels" / f"branch_{i:05d}.npz") as z:
            labels = z["face_label"]
        vol = labelled_volumes(mesh.vertices, mesh.faces, labels, mode=args.mode, scale_um=args.scale_um, threshold=args.threshold,
                               sigma_xy_nm=args.sigma_xy_nm, sigma_z_nm=args.sigma_z_nm, noise_sd=args.noise_sd, seed=args.seed * 100003 + i)
        name = f"synthetic_{args.mode}_{i:05d}"
        entries.append(write_item(vol, args.out / name, name))
        print(f"{name}: shape {vol['mask'].shape}, mask {vol['mask'].mean():.4f}, spines {vol['spine'].mean():.4f} of the volume", flush=True)
    desc = {"type": "GENERAL_MASK", "test_data": [], "validation_data": [], "data": entries,
            "synthetic_source": {"assembly": str(args.assembly.resolve()), "mode": args.mode, "threshold": args.threshold,
                                 "sigma_xy_nm": args.sigma_xy_nm, "sigma_z_nm": args.sigma_z_nm, "noise_sd": args.noise_sd}}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "description_stage4_synthetic.json").write_text(json.dumps(desc, indent=1), encoding="utf-8")
    print(f"{len(entries)} items -> {args.out / 'description_stage4_synthetic.json'}")


if __name__ == "__main__":
    main()
