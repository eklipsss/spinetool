"""Morphometrics of the spine twins and the density-ratio selection (protocol v2, stage 4; src/neuron_model/spine_generation/twins.py).
CPU (CGAL morphometrics, --workers processes); run on Windows.

    python scripts\\neuron_model\\select_spine_twins.py --freeze runs\\analysis\\neuron-model\\protocol_v2\\data_freeze_v1.json ^
        --twins-dir <run>\\meshes\\twins_twins_val_k4_g1.25_seed_1 --fit-twins-dir <run>\\meshes\\twins_twins_train_k4_g1.25_seed_2 ^
        --by cell_type_binary --workers 16

The selector is fitted ONLY on train: real spines of the train neurons (spine tables of the freeze, after the exclusion list) against
ALL candidates of the train twins (another generation seed). It is applied to the candidates of --twins-dir. ``--by``: one selector per
value of the column (the ratio of a conditional generator), pooled for values with too few rows.

Writes into --twins-dir: ``twins_morphometrics.parquet`` (every candidate: sample, twin, candidate, neuron, conditions, the 11 metrics,
``mesh_present``, ``valid``, acceptance probability), ``twins_mogen.parquet`` (candidate 0 of every twin) and ``twins_mogen_drs.parquet``
(first accepted candidate; twins with none accepted are listed with ``accepted`` False and NaN metrics), ``twins_selection.json``
(acceptance, twins without an accepted candidate per dataset x binary type). Morphometrics are cached next to the meshes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.neuron_model.global_report import protocol as pr  # noqa: E402
from src.neuron_model.global_report.datasets import load_spine_frame  # noqa: E402
from src.neuron_model.spine_generation.evaluation.attachment import DownFacingCapFinder  # noqa: E402
from src.neuron_model.spine_generation.evaluation.density_ratio import METRICS  # noqa: E402
from src.neuron_model.spine_generation.evaluation.inputs import load_generated_set  # noqa: E402
from src.neuron_model.spine_generation.evaluation.morphometrics import cached_generated_morphometrics  # noqa: E402
from src.neuron_model.spine_generation.twins import choose_accepted, fit_selectors, score_with  # noqa: E402


def twin_metrics(folder: Path, workers: int) -> pd.DataFrame:
    """Every candidate of a twins folder with its morphometrics (base found by DownFacingCapFinder, as evaluate_generators.py)."""
    table = pd.read_parquet(folder / "twins.parquet")
    meshes, reports, ids = load_generated_set(folder, "postprocessed")
    m = cached_generated_morphometrics(folder, "postprocessed", meshes, ids, attachment_finder=DownFacingCapFinder(), compute_chords=False,
                                       workers=workers)
    m["valid"] = [bool(r.get("is_valid")) for r in reports]
    m["sample_index"] = [int(str(i).split("_")[-1]) for i in m["sample_id"]]
    out = table.merge(m, on="sample_index", how="left")
    out["mesh_present"] = out["mesh_present"].fillna(False).astype(bool)
    missing = int((~out["sample_index"].isin(m["sample_index"])).sum())
    if missing:
        print(f"  {folder.name}: {missing} listed samples have no folder yet (generation not finished?)", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--freeze", type=Path, required=True)
    ap.add_argument("--twins-dir", type=Path, required=True)
    ap.add_argument("--fit-twins-dir", type=Path, required=True, help="candidates of the TRAIN twins (another seed)")
    ap.add_argument("--by", default="cell_type_binary", help="column with one selector per value; 'none' = pooled")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--metadata-root", type=Path)
    ap.add_argument("--allow-changed", action="store_true")
    args = ap.parse_args()
    by = None if args.by == "none" else args.by
    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    changed = pr.check_freeze(freeze)
    if changed and not args.allow_changed:
        raise SystemExit("inputs changed since the freeze:\n  " + "\n  ".join(changed))
    fit_info = json.loads((args.fit_twins_dir / "twins_generation.json").read_text(encoding="utf-8"))
    eval_info = json.loads((args.twins_dir / "twins_generation.json").read_text(encoding="utf-8"))
    if fit_info["generation_seed"] == eval_info["generation_seed"]:
        raise SystemExit("the fitting and the evaluated candidates have the same generation seed: use another seed for one of them")
    metadata_root = args.metadata_root or Path(freeze["metadata_root"]["path"])
    split_of = pr.split_neurons(Path(freeze["splits"]["path"]))
    train = [n for n, s in split_of.items() if s == "train"]
    comp = {k: Path(e["path"]) for k, e in freeze["compartment_tables"].items()}
    exclude = [Path(e["path"]) for e in freeze["exclude_keys"]]
    real = pd.concat([load_spine_frame(k, Path(e["path"]), metadata_root, compartment_table=comp.get(k), metrics=list(METRICS), neurons=train,
                                       exclude_keys=exclude) for k, e in freeze["spines"].items()], ignore_index=True)
    print(f"real train spines: {len(real)} of {real['neuron_id'].nunique()} neurons", flush=True)
    fit = twin_metrics(args.fit_twins_dir, args.workers)
    ev = twin_metrics(args.twins_dir, args.workers)
    if set(fit["neuron_id"]) & set(ev["neuron_id"]):
        raise SystemExit("the fitting twins share neurons with the evaluated twins")
    selectors = fit_selectors(real, fit, by=by, seed=args.seed)
    print("selectors: " + ", ".join(f"{k or 'pooled'} (M {s.M_:.2f}, acceptance {s.mean_accept_:.2f})" for k, s in selectors.items()), flush=True)
    ev["accept_prob"] = score_with(selectors, ev, by)
    chosen = choose_accepted(ev, ev["accept_prob"].to_numpy(), seed=args.seed)
    ev.to_parquet(args.twins_dir / "twins_morphometrics.parquet", index=False)
    plain = ev[ev["candidate"] == 0].copy()
    plain.to_parquet(args.twins_dir / "twins_mogen.parquet", index=False)
    drs = chosen.merge(ev, left_on=["twin_id", "chosen_candidate"], right_on=["twin_id", "candidate"], how="left")
    first = ev[ev["candidate"] == 0][["twin_id", "dataset", "neuron_id", "cell_type", "cell_type_binary", "compartment"]]
    drs = first.merge(drs.drop(columns=["dataset", "neuron_id", "cell_type", "cell_type_binary", "compartment"], errors="ignore"), on="twin_id", how="left")
    drs["accepted"] = drs["chosen_candidate"].notna()
    drs.to_parquet(args.twins_dir / "twins_mogen_drs.parquet", index=False)
    summary = drs.groupby(["dataset", "cell_type_binary"], dropna=False).agg(twins=("twin_id", "size"), without_accepted=("accepted", lambda x: int((~x).sum())),
                                                                             mean_tried=("n_tried", "mean")).reset_index()
    pr.write_json(args.twins_dir / "twins_selection.json", {
        "fit_twins_dir": str(args.fit_twins_dir), "by": by, "seed": args.seed, "freeze": str(args.freeze), "changed_inputs": changed,
        "selectors": {str(k): {"M": s.M_, "mean_accept": s.mean_accept_} for k, s in selectors.items()},
        "n_twins": int(len(drs)), "n_without_accepted": int((~drs["accepted"]).sum()), "by_group": summary.to_dict("records")})
    print(summary.to_string(index=False))
    print(f"-> {args.twins_dir}: twins_mogen.parquet, twins_mogen_drs.parquet ({int((~drs['accepted']).sum())} twins without an accepted candidate)")


if __name__ == "__main__":
    main()
