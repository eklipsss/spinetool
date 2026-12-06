"""Stages 1 and 2 of the evaluation protocol v2: the table of REAL effects on the train part and the choice of the conditions of
every module (src/neuron_model/global_report/protocol.py; docs/neuron-model/specs/evaluation-protocol-v2-draft.md). CPU; run on
Windows (the geometry pack of --pack-dir in the freeze is needed for the radius CV and the bending autocorrelation of T).

    python scripts\\neuron_model\\build_effect_table.py --freeze runs\\analysis\\neuron-model\\protocol_v2\\data_freeze_v1.json

Reads ONLY the inputs listed in the freeze file and stops when any of them changed since the freeze (``--allow-changed`` to run
anyway, recorded in run_info.json). Every dataset is cut to the neurons of ``split_part`` of the protocol (train) before any
statistic. Tests: ``global_report.significance.run_comparisons`` (neuron = unit, permutations, bootstrap over units, MDE) for the
protocol factors; then ``protocol.apply_verdicts`` (BH within dataset x factor x module x stratum, practical thresholds, three
verdicts) and ``protocol.select_conditions``.

Output (``runs/analysis/neuron-model/<time>_effect-table``): ``effects.csv/json`` (one row per module x factor x levels x dataset x
metric), ``conditions.csv``, ``effects.md`` (the tables for the documentation), the raw engine tables (``engine_*``) and run_info.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.neuron_model.global_report import protocol as pr  # noqa: E402
from src.neuron_model.global_report.datasets import load_branch_groups, load_spine_frame  # noqa: E402
from src.neuron_model.global_report.factors import FACTORS  # noqa: E402
from src.neuron_model.global_report.significance import run_comparisons, save_tables  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--freeze", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, help="protocol config (default: the one recorded in the freeze)")
    ap.add_argument("--metadata-root", type=Path, help="default: the one recorded in the freeze")
    ap.add_argument("--modules", nargs="*", default=["S", "T", "P"])
    ap.add_argument("--allow-changed", action="store_true", help="run although inputs changed since the freeze (recorded)")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    t0 = time.time()
    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    changed = pr.check_freeze(freeze)
    if changed:
        print("[protocol] inputs changed since the freeze:\n  " + "\n  ".join(changed), flush=True)
        if not args.allow_changed:
            raise SystemExit("stop: freeze the data again (new file) or pass --allow-changed")
    protocol_path = args.protocol or Path(freeze["protocol"]["path"])
    cfg = pr.load_protocol(protocol_path)
    st = cfg["statistics"]
    metadata_root = args.metadata_root or Path(freeze["metadata_root"]["path"])
    split_of = pr.split_neurons(Path(freeze["splits"]["path"]))
    part = cfg["split_part"]
    neurons = [n for n, s in split_of.items() if s == part]
    comp = {k: Path(e["path"]) for k, e in freeze["compartment_tables"].items()}
    exclude = [Path(e["path"]) for e in freeze["exclude_keys"]]
    factors = pr.engine_factors(cfg)
    out = args.out or REPO_ROOT / "runs/analysis/neuron-model" / f"{time.strftime('%Y-%m-%d_%H%M%S')}_effect-table"
    print(f"[protocol] split part {part}: {len(neurons)} neurons; factors {[f.name for f in factors]}", flush=True)
    common = dict(factors=factors, min_neurons=int(st["min_neurons"]), n_permutations=int(st["n_permutations"]), seed=int(st["seed"]),
                  margin_rel=float(cfg["thresholds"]["relative"]), margins=dict(cfg["thresholds"].get("absolute", {})),
                  n_boot=int(st["n_boot"]), alpha=float(st["alpha"]), power=float(st["power"]))
    tables, verdicts = {}, []
    if "S" in args.modules and freeze["spines"]:
        spines = pd.concat([load_spine_frame(k, Path(e["path"]), metadata_root, compartment_table=comp.get(k), metrics=cfg["metrics"]["S"],
                                             neurons=neurons, exclude_keys=exclude) for k, e in freeze["spines"].items()], ignore_index=True)
        n_all = len(spines)
        spines = pr.drop_compartments(spines, cfg)
        print(f"[protocol] S: {len(spines)} spines of {spines['neuron_id'].nunique()} neurons ({n_all - len(spines)} on excluded "
              f"compartments {cfg.get('exclude_compartments') or []} left out)", flush=True)
        res = run_comparisons(spines, cfg["metrics"]["S"], level="spine", min_spines=int(st["min_spines"]),
                              abs_metrics=[m for m in cfg["metrics"]["S"] if pr.is_absolute(m, cfg)], **common)
        tables.update({f"engine_{k}_spine": v for k, v in res.items()})
        verdicts.append(pr.apply_verdicts(pr.protocol_factor_names(res["results"]), cfg, level="spine"))
    if ({"T", "P"} & set(args.modules)) and freeze["branches"]:
        packs = freeze.get("pack_dirs", {})
        morph = {k: Path(e["path"]) for k, e in freeze["spines"].items()}
        groups = pd.concat([load_branch_groups(k, Path(e["path"]), metadata_root, compartment_table=comp.get(k), min_branches=int(st["min_branches"]),
                                               morphometrics_table=morph.get(k), pack_dir=Path(packs[k]) if k in packs else None, neurons=neurons)
                            for k, e in freeze["branches"].items()], ignore_index=True)
        metrics = [m for mod in ("T", "P") if mod in args.modules for m in cfg["metrics"][mod]]
        print(f"[protocol] T/P: {len(groups)} (neuron, compartment) groups of {groups['neuron_id'].nunique()} neurons", flush=True)
        res = run_comparisons(groups, metrics, level="branch", min_spines=1, abs_metrics=[m for m in metrics if pr.is_absolute(m, cfg)], **common)
        tables.update({f"engine_{k}_branch": v for k, v in res.items()})
        verdicts.append(pr.apply_verdicts(pr.protocol_factor_names(res["results"]), cfg, level="branch"))
    effects = pd.concat(verdicts, ignore_index=True) if verdicts else pd.DataFrame()
    cfg_used = {**cfg, "metrics": {m: v for m, v in cfg["metrics"].items() if m in args.modules}}
    conditions = pr.select_conditions(effects, cfg_used)
    tables["effects"], tables["conditions"] = effects, conditions
    save_tables(tables, out)
    (out / "effects.md").write_text(pr.markdown_tables(effects, conditions, cfg_used), encoding="utf-8")
    pr.write_json(out / "run_info.json", {"freeze": str(args.freeze), "freeze_created": freeze.get("created"), "protocol": str(protocol_path),
                                          "changed_inputs": changed, "split_part": part, "n_neurons_part": len(neurons), "modules": args.modules,
                                          "created": time.strftime("%Y-%m-%d %H:%M"), "host": os.environ.get("COMPUTERNAME", "")})
    print(conditions[["module", "factor", "decision", "reason"]].to_string(index=False))
    print(f"-> {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
