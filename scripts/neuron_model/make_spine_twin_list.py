"""Fixed list of real spines whose generated twins are evaluated (protocol v2, stage 4; src/neuron_model/spine_generation/twins.py).
CPU, minutes; run on Windows (the morphometrics tables).

    python scripts\\neuron_model\\make_spine_twin_list.py --freeze runs\\analysis\\neuron-model\\protocol_v2\\data_freeze_v1.json ^
        --part val --per-neuron 30 --out runs\\analysis\\neuron-model\\protocol_v2\\twins_val.parquet
    # the fitting set of the density-ratio selection (train part, fewer per neuron)
    python scripts\\neuron_model\\make_spine_twin_list.py --freeze ... --part train --per-neuron 10 --out ...\\twins_train.parquet

Inputs from the freeze file of stage 0 (spine tables, splits, exclusion list, compartment tables): the list is drawn only from
spines that enter the real side of the evaluation. Per neuron up to --per-neuron spines (all of a neuron with fewer), seeded per
neuron. An existing list is never overwritten. Prints the composition (neurons and twins per dataset x binary type).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.neuron_model.global_report import protocol as pr  # noqa: E402
from src.neuron_model.global_report.datasets import load_spine_frame  # noqa: E402
from src.neuron_model.spine_generation.twins import make_twin_list  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--freeze", type=Path, required=True)
    ap.add_argument("--part", required=True, help="split part: val / test / train")
    ap.add_argument("--per-neuron", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--datasets", nargs="*", help="only these datasets of the freeze (default all)")
    ap.add_argument("--metadata-root", type=Path)
    ap.add_argument("--allow-changed", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists: a twin list is never overwritten")
    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    changed = pr.check_freeze(freeze)
    if changed and not args.allow_changed:
        raise SystemExit("inputs changed since the freeze:\n  " + "\n  ".join(changed))
    metadata_root = args.metadata_root or Path(freeze["metadata_root"]["path"])
    split_of = pr.split_neurons(Path(freeze["splits"]["path"]))
    neurons = [n for n, s in split_of.items() if s == args.part]
    comp = {k: Path(e["path"]) for k, e in freeze["compartment_tables"].items()}
    exclude = [Path(e["path"]) for e in freeze["exclude_keys"]]
    kinds = [k for k in freeze["spines"] if not args.datasets or k in args.datasets]
    spines = pd.concat([load_spine_frame(k, Path(freeze["spines"][k]["path"]), metadata_root, compartment_table=comp.get(k), metrics=[],
                                         neurons=neurons, exclude_keys=exclude) for k in kinds], ignore_index=True)
    cfg = pr.load_protocol(Path(freeze["protocol"]["path"]))
    spines = pr.drop_compartments(spines, cfg)          # no twins on limbs the generator never decorates (axon_like)
    twins = make_twin_list(spines, neurons, per_neuron=args.per_neuron, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    twins.to_parquet(args.out, index=False)
    info = {"freeze": str(args.freeze), "part": args.part, "per_neuron": args.per_neuron, "seed": args.seed, "datasets": kinds,
            "exclude_compartments": list(cfg.get("exclude_compartments") or []), "n_twins": len(twins), "n_neurons": int(twins["neuron_id"].nunique()), "changed_inputs": changed}
    pr.write_json(args.out.with_suffix(".json"), info)
    comp_table = twins.groupby(["dataset", "cell_type_binary"], dropna=False).agg(neurons=("neuron_id", "nunique"), twins=("twin_id", "size"))
    print(comp_table.to_string())
    print(f"-> {args.out}: {len(twins)} twins of {info['n_neurons']} neurons")


if __name__ == "__main__":
    main()
