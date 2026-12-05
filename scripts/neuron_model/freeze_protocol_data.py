"""Stage 0 of the evaluation protocol v2: freeze the inputs and write the volume table
(src/neuron_model/global_report/protocol.py; docs/neuron-model/specs/evaluation-protocol-v2-draft.md, section 2). CPU, minutes (hashing
the morphometrics tables dominates); run on Windows.

    python scripts\\neuron_model\\freeze_protocol_data.py ^
        --spines minnie65=C:\\...\\cache\\morphometrics_minnie65_full.parquet h01=C:\\...\\h01\\preprocessed_v2\\H01_Seg\\morphometrics.parquet ^
        --branches minnie65=C:\\...\\minnie65\\preprocessed_branches h01=C:\\...\\h01\\preprocessed_branches ^
        --compartment-table minnie65=<run>\\limb_compartments_direction.parquet h01=<run>\\limb_compartments_direction.parquet ^
        --pack-dir minnie65=data\\interim\\neuron-model\\branch_pack\\minnie65 h01=data\\interim\\neuron-model\\branch_pack\\minnie65_h01 ^
        --splits data\\processed\\neuron-model\\splits\\splits_v1_h01.parquet ^
        --exclude-keys C:\\...\\h01_detached_spines.parquet ^
        --out runs\\analysis\\neuron-model\\protocol_v2\\data_freeze_v1.json

Writes ``data_freeze_v1.json`` (every input path with sha256 of its files and one digest per input; stage 1 refuses to run when a
digest changed) and next to it ``volumes.csv`` / ``volumes.md``: neurons / branches (ok, eligible for T, for P) / spines per split part
x dataset x binary type x compartment (spines of S after the exclusion list). ``--pack-dir``: the local geometry pack of the root
(the one of the T0 / P0 runs is reused; built otherwise) for the radius CV and the bending autocorrelation of stage 1 - only
recorded here. An existing freeze file is never overwritten (a new freeze = a new file name).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.neuron_model.global_report import protocol as pr  # noqa: E402
from src.neuron_model.global_report.datasets import load_spine_frame  # noqa: E402
from src.neuron_model.metadata import dataset_kind, load_metadata_tables  # noqa: E402


def pairs(items):
    out = {}
    for item in items or []:
        k, _, v = item.partition("=")
        if not v:
            raise SystemExit(f"expected <dataset>=<path>, got {item!r}")
        out[dataset_kind(k)] = Path(v)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", type=Path, default=REPO_ROOT / "configs/neuron-model/evaluation/protocol_v2.yaml")
    ap.add_argument("--spines", nargs="*", default=[], help="<dataset>=<stage-8 morphometrics table>")
    ap.add_argument("--branches", nargs="*", default=[], help="<dataset>=<branch preprocessing output root>")
    ap.add_argument("--compartment-table", nargs="*", default=[], help="<dataset>=<limb compartments parquet>")
    ap.add_argument("--pack-dir", nargs="*", default=[], help="<dataset>=<local geometry pack folder>")
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--exclude-keys", nargs="*", type=Path, default=[], help="parquet files with spine_key of spines left out of S")
    ap.add_argument("--metadata-root", type=Path, default=REPO_ROOT / "datasets")
    ap.add_argument("--out", type=Path, required=True, help="data_freeze_<version>.json")
    ap.add_argument("--no-volumes", action="store_true", help="only the fingerprints (no table reading)")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists: a freeze is never overwritten, choose a new name")
    t0 = time.time()
    spines, branches, comp, packs = pairs(args.spines), pairs(args.branches), pairs(args.compartment_table), pairs(args.pack_dir)
    for name, p in [("splits", args.splits), ("protocol", args.protocol), *[(f"exclude {x}", x) for x in args.exclude_keys],
                    *[(f"spines {k}", v) for k, v in spines.items()], *[(f"compartments {k}", v) for k, v in comp.items()],
                    *[(f"branches {k}", v / "branches.parquet") for k, v in branches.items()]]:
        if not Path(p).exists():
            raise SystemExit(f"{name}: {p} does not exist")
    print("[freeze] hashing the inputs ...", flush=True)
    rec = pr.freeze_record(spines=spines, branches=branches, compartment_tables=comp, splits=args.splits, exclude_keys=args.exclude_keys,
                           metadata_root=args.metadata_root, pack_dirs=packs, protocol=args.protocol)
    rec["created"] = time.strftime("%Y-%m-%d %H:%M")
    rec["split_part"] = pr.load_protocol(args.protocol)["split_part"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not args.no_volumes:
        split_of = pr.split_neurons(args.splits)
        sp = pd.concat([load_spine_frame(k, p, args.metadata_root, compartment_table=comp.get(k), exclude_keys=args.exclude_keys)
                        for k, p in spines.items()], ignore_index=True) if spines else None
        br = []
        for k, root in branches.items():
            meta = load_metadata_tables(args.metadata_root, comp.get(k))
            b = pd.read_parquet(root / "branches.parquet", columns=["neuron_id", "limb_id", "merged_branch_id", "status", "train_eligible_T", "train_eligible_P"])
            br.append(pr.tidy_branch_rows(b, k, meta))
        br = pd.concat(br, ignore_index=True) if br else None
        vol = pr.volume_table(sp, br, split_of)
        stem = args.out.with_suffix("")
        vol.to_csv(f"{stem}_volumes.csv", index=False)
        Path(f"{stem}_volumes.md").write_text(_volumes_md(vol), encoding="utf-8")
        rec["volumes"] = {"csv": f"{stem}_volumes.csv", "n_neurons_without_split": int(_without_split(sp, br, split_of))}
        print(vol.to_string(index=False), flush=True)
    pr.write_json(args.out, rec)
    print(f"-> {args.out} ({time.time() - t0:.0f} s)")


def _without_split(sp, br, split_of) -> int:
    ids = set()
    if sp is not None:
        ids |= set(sp["neuron_id"].astype(str).str.split(":", n=1).str[1])
    if br is not None:
        ids |= set(br["raw_neuron_id"].astype(str))
    return sum(1 for n in ids if n not in split_of)


def _volumes_md(vol: pd.DataFrame) -> str:
    cols = list(vol.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in vol.itertuples(index=False):
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
