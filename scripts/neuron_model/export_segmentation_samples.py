"""Export dendrite branches as spine-segmentation samples (``src/neuron_model/segmentation/samples.py``).

Synthetic (an ``assemble_branches.py`` output with ``labels/``; exact labels):
    python scripts/neuron_model/export_segmentation_samples.py synthetic --assembly <tp-dir>/assembly_<date> --out <dir> [--valid-only] [--remesh-edge-nm 95]

Real (raw layout <root>/<dataset>/<neuron>/limb_*/branch_*/; labels = sub-meshes ``spines/``, second labelling
``spines_neurd/``; VORTEX spine / shaft synapse points for Minnie65 with ``--metadata-dir``):
    python scripts/neuron_model/export_segmentation_samples.py real --root datasets --dataset minnie65 \
        --metadata-dir datasets/minnie65/minnie65_metadata [--neuron-id ID ...] [--splits splits_v1.parquet] --out <dir>
    [--only-splits train val --split-fraction train=0.1 --seed 1]   (a seeded 10 % of the training neurons + all val neurons)

Writes ``<out>/<source>/<neuron or assembly>/<branch>.npz`` and ``<out>/index_<source>.parquet`` (one row per sample:
path, neuron, split, vertices, spines, labelled spine vertex fraction, synapse counts). Real branches without any
primary spine are kept (negatives / axons); filter on ``n_spines`` at training time.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.neuron_model.segmentation.samples import attach_synapses, real_branch_sample, save_sample, synthetic_sample, vortex_points  # noqa: E402


def _row(path: Path, out: Path, s: dict) -> dict:
    vl = s["vertex_label"]
    m = s["meta"]
    row = {"path": str(path.relative_to(out)), "source": m.get("source"), "neuron_id": m.get("neuron_id"), "branch": m.get("branch"),
           "split": m.get("split"), "n_vertices": int(len(s["vertices"])), "n_faces": int(len(s["faces"])),
           "n_spines": int(len(np.unique(vl[vl > 0]))), "spine_vertex_fraction": float((vl > 0).mean())}
    if "vertex_label_alt" in s:
        alt = s["vertex_label_alt"]
        row.update(n_spines_alt=int(len(np.unique(alt[alt > 0]))), spine_vertex_fraction_alt=float((alt > 0).mean()))
    if "synapse_spine" in s:
        row.update(n_synapse_spine=int((s["synapse_spine"] == 1).sum()), n_synapse_shaft=int((s["synapse_spine"] == 0).sum()))
    return row


def export_synthetic(args) -> None:
    table = pd.read_parquet(args.assembly / "assembly_branches.parquet")
    if "labels_path" not in table.columns:
        raise SystemExit(f"{args.assembly}: no labels/ (assembled before 2026-12-01: re-run assemble_branches.py)")
    if args.valid_only:
        table = table[table["status"] == "ok"]
    table = table[table["labels_path"].notna()]
    if args.limit:
        table = table.head(args.limit)
    keep = [c for c in ("species", "cell_type_binary", "cell_type", "compartment", "source_neuron_id", "neuron_id") if c in table.columns]
    rows = []
    for _, r in table.iterrows():
        i = int(r["branch_index"])
        meta = {k: (None if pd.isna(r[k]) else r[k]) for k in keep}
        meta.update(branch=f"branch_{i:05d}", neuron_id=f"synthetic_{args.assembly.name}", split="train")
        try:
            s = synthetic_sample(args.assembly, i, meta, remesh_edge_nm=args.remesh_edge_nm or None)
        except Exception as exc:  # one broken branch must not stop the export
            print(f"branch {i}: {exc!r}", flush=True)
            continue
        path = save_sample(args.out / "synthetic" / args.assembly.name / f"branch_{i:05d}.npz", s["vertices"], s["faces"], s["vertex_label"], s["meta"])
        rows.append(_row(path, args.out, s))
    idx = pd.DataFrame(rows)
    target = args.out / f"index_synthetic_{args.assembly.name}.parquet"
    idx.to_parquet(target, index=False)
    print(f"{len(idx)} synthetic samples, spines per branch median {idx['n_spines'].median() if len(idx) else 0} -> {target}")


def neuron_splits(path: Path) -> dict:
    """neuron id -> split from a spine split table (splits_v1: ``spine_key`` = dataset/neuron/limb/branch/spine) or a
    neuron table (``neuron_id`` + ``split``)."""
    sp = pd.read_parquet(path)
    if "spine_key" in sp.columns:
        sp = sp.assign(neuron_id=sp["spine_key"].astype(str).str.split("/").str[1])
    return sp.drop_duplicates("neuron_id").set_index("neuron_id")["split"].astype(str).to_dict()


def parse_fraction(text: str):
    name, _, value = text.partition("=")
    return name, float(value)


def select_neurons(split_of: dict, splits, fractions: dict, seed: int) -> list:
    """Neurons of the given splits; ``fractions`` (e.g. train=0.1) keeps a random share of a split (seeded)."""
    rng = np.random.default_rng(seed)
    out = []
    for name in splits:
        ids = sorted(n for n, s in split_of.items() if s == name)
        frac = fractions.get(name, 1.0)
        if frac < 1.0:
            ids = sorted(rng.choice(ids, size=max(1, int(round(frac * len(ids)))), replace=False).tolist())
        out += ids
    return out


def export_real(args) -> None:
    root = args.root / args.dataset
    split_of = neuron_splits(args.splits) if args.splits else {}
    if args.neuron_id:
        neurons = list(args.neuron_id)
    elif args.only_splits:
        if not split_of:
            raise SystemExit("--only-splits needs --splits")
        neurons = select_neurons(split_of, args.only_splits, dict(parse_fraction(f) for f in args.split_fraction), args.seed)
        neurons = [n for n in neurons if (root / n).is_dir()]
    else:
        neurons = sorted(p.name for p in root.iterdir() if p.is_dir() and any(p.glob("limb_*")))
    print(f"{len(neurons)} neurons to export", flush=True)
    syn = {}
    if args.metadata_dir:
        ids = [int(n) for n in neurons if str(n).isdigit()]
        syn = vortex_points(args.metadata_dir, ids)
    rows = []
    for n in neurons:
        branch_dirs = sorted(p for p in (root / n).glob("limb_*/branch_*") if (p / "branch_mesh.off").exists())
        samples = []
        for b in branch_dirs:
            meta = {"source": args.dataset, "neuron_id": str(n), "branch": f"{b.parent.name}/{b.name}", "split": split_of.get(str(n))}
            samples.append(real_branch_sample(b, primary=args.primary, alt=args.alt or None, meta=meta))
        if args.metadata_dir and str(n).isdigit():
            p = syn.get(int(n), {"xyz": np.zeros((0, 3)), "is_spine": np.zeros(0, np.int8)})
            attach_synapses(samples, p["xyz"], p["is_spine"], args.synapse_max_dist_nm)
        for s in samples:
            path = args.out / args.dataset / str(n) / (s["meta"]["branch"].replace("/", "__") + ".npz")
            extra = {k: s[k] for k in ("vertex_label_alt", "synapse_xyz", "synapse_spine") if k in s}
            save_sample(path, s["vertices"], s["faces"], s["vertex_label"], s["meta"], **extra)
            rows.append(_row(path, args.out, s))
        print(f"{n}: {len(samples)} branches", flush=True)
    idx = pd.DataFrame(rows)
    target = args.out / f"index_{args.dataset}.parquet"
    idx.to_parquet(target, index=False)
    print(f"{len(idx)} real samples ({idx['neuron_id'].nunique() if len(idx) else 0} neurons) -> {target}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("synthetic")
    a.add_argument("--assembly", type=Path, required=True)
    a.add_argument("--valid-only", action="store_true", help="only branches with status ok (closed, one component)")
    a.add_argument("--limit", type=int, default=0)
    a.add_argument("--remesh-edge-nm", type=float, default=0.0, help="isotropic remeshing to this edge length (pymeshlab, Windows); "
                   "95 = the median edge of the Minnie65 EM branch meshes; 0 = keep the assembled mesh")
    a.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("real")
    b.add_argument("--root", type=Path, required=True)
    b.add_argument("--dataset", default="minnie65")
    b.add_argument("--neuron-id", nargs="*")
    b.add_argument("--primary", default="spines")
    b.add_argument("--alt", default="spines_neurd", help="second labelling folder ('' = none)")
    b.add_argument("--metadata-dir", type=Path, help="minnie65_metadata (VORTEX synapse points)")
    b.add_argument("--synapse-max-dist-nm", type=float, default=300.0)
    b.add_argument("--splits", type=Path, help="split table: splits_v1 (per spine_key) or neuron_id + split")
    b.add_argument("--only-splits", nargs="*", help="export only neurons of these splits (e.g. train val)")
    b.add_argument("--split-fraction", nargs="*", default=[], help="NAME=FRACTION, a random share of a split's neurons (e.g. train=0.1)")
    b.add_argument("--seed", type=int, default=1)
    b.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (export_synthetic if args.cmd == "synthetic" else export_real)(args)


if __name__ == "__main__":
    main()
