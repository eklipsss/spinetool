"""Pool of parametric spines (neck cylinder + head sphere, sizes from real stage-8 morphometrics) for the generator
ablation G0 of the spine-segmentation pilot (``src/neuron_model/segmentation/parametric_spines.py``).

    python scripts/neuron_model/make_parametric_spines.py --morphometrics <morphometrics.parquet> --n 500 --seed 1 --out <dir>

Writes ``<out>/spine_<i>.off`` (local spine frame, base facing -y, usable as ``assemble_branches.py --spines <out>``) and
``<out>/parameters.csv``. Units: the morphometrics table is in nm (stage 8).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.neuron_model.segmentation.parametric_spines import sample_parametric_pool  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--morphometrics", type=Path, required=True, help="stage-8 table (Length, Volume, JunctionArea)")
    ap.add_argument("--split-table", type=Path, help="optional splits_v1: draw sizes from TRAINING spines only")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t = pd.read_parquet(args.morphometrics, columns=None)
    if args.split_table is not None and "spine_key" in t.columns:
        sp = pd.read_parquet(args.split_table, columns=["spine_key", "split"])
        t = t.merge(sp, on="spine_key", how="inner")
        t = t[t["split"] == "train"]
    pool = sample_parametric_pool(t, args.n, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (mesh, params) in enumerate(pool):
        mesh.export(args.out / f"spine_{i:05d}.off")
        rows.append({"spine": f"spine_{i:05d}", **params})
    pd.DataFrame(rows).to_csv(args.out / "parameters.csv", index=False)
    print(f"{len(rows)} parametric spines -> {args.out}")


if __name__ == "__main__":
    main()
