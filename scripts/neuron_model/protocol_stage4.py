"""Stage 4 of the evaluation protocol v2: one table of real vs generated twins for T, P and S (src/neuron_model/global_report/stage4.py;
docs/neuron-model/specs/evaluation-protocol-v2-draft.md). CPU, minutes to an hour; run on Windows (T/P need the geometry pack of the
P0 run of the sets, S the twin tables of select_spine_twins.py).

    python scripts\\neuron_model\\protocol_stage4.py --freeze runs\\analysis\\neuron-model\\protocol_v2\\data_freeze_v3.json ^
        --tp minnie65=<set seed 1>+<set seed 2>@T0_P1b2 --tp h01=<set seed 1>+<set seed 2>@T0_P1b2 ^
        --twins-list runs\\analysis\\neuron-model\\protocol_v2\\twins_v3_val.parquet ^
        --twins mogen_drs=<twins dir seed 1>+<twins dir seed 2> --twins mogen=<twins dir seed 1>+<twins dir seed 2> ^
        --effects runs\\analysis\\neuron-model\\<time>_effect-table

T / P (``--tp DATASET=DIR[+DIR...][@NAME]``): ``generate_tp.py --n 0`` sets of the VALIDATION part (every eligible branch once per
seed); seeds are pooled before the group medians (``generated.load_generated_tp``), each seed is also evaluated alone for the seed
table. S (``--twins NAME=DIR[+DIR...]``): twin folders of select_spine_twins.py; NAME ``mogen`` reads ``twins_mogen.parquet`` (candidate
0), ``mogen_drs`` reads ``twins_mogen_drs.parquet`` (first accepted candidate; twins without one are counted and left out). The real
side of S is the listed real spines (``--twins-list``) with their stage-8 morphometrics from the freeze. ``--effects``: the stage-1
table (train) to show next to every factor row whether the effect exists in the data. ``--floor DIR``: the reconstruction floor of
the same list (make_twin_floor.py: the listed real spines through the twins' Poisson chain, measured by the same code); adds the rows
``floor_d8_pw8`` (floor vs real: the shift of the chain itself) and ``<generator>_vs_floor`` (generator vs floor: the chain on both
sides, column ``reference`` = floor). A generator shift that the floor has as well belongs to the chain, not to the generator.

Decisions of the protocol (2026-12-08): practical thresholds of the protocol config; H01 rows descriptive (its T / P verdicts come
from the neuron cross-validation, cv_tp_neurons.py); main S generator = mogen_drs, mogen shown next to it.

Output (``runs/analysis/neuron-model/<time>_protocol-stage4``): ``metric_shifts.csv``, ``factor_reproduction.csv``, ``seeds.csv``,
``stage4.md``, ``run_info.json`` and the page ``<date>_protocol-stage4.html`` (report_protocol_stage4.py rebuilds it).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.neuron_model.global_report import protocol as pr  # noqa: E402
from src.neuron_model.global_report import stage4 as s4  # noqa: E402
from src.neuron_model.global_report.datasets import load_spine_frame  # noqa: E402

TWIN_FILES = {"mogen": "twins_mogen.parquet", "mogen_drs": "twins_mogen_drs.parquet", "floor": "twins_floor.parquet"}
FLOOR_NAME = "floor_d8_pw8"


def parse_tp(spec: str) -> Tuple[str, List[Path], str]:
    ds, rest = spec.split("=", 1)
    name = None
    if "@" in rest:
        rest, name = rest.rsplit("@", 1)
    dirs = [Path(x) for x in rest.split("+") if x]
    return ds.strip().lower(), dirs, name or "T0_P"


def parse_twins(spec: str) -> Tuple[str, List[Path]]:
    name, rest = spec.split("=", 1)
    name = name.strip()
    if name not in TWIN_FILES or name == "floor":
        raise SystemExit(f"--twins {name}: expected one of {sorted(TWIN_FILES)}")
    return name, [Path(x) for x in rest.split("+") if x]


def _key(frame: pd.DataFrame) -> pd.Series:
    limb = pd.to_numeric(frame["limb_id"].astype(str).str.extract(r"(\d+)")[0], errors="coerce").fillna(-1).astype(int)
    branch = pd.to_numeric(frame["branch_id"].astype(str).str.extract(r"(\d+)")[0], errors="coerce").fillna(-1).astype(int)
    return frame["neuron_id"].astype(str) + "/" + limb.astype(str) + "/" + branch.astype(str) + "/" + frame["spine_id"].astype(str)


def real_twin_spines(freeze: Dict, cfg: Dict, twin_list: pd.DataFrame, metadata_root: Path) -> pd.DataFrame:
    """The listed real spines with their morphometrics (stage-8 tables of the freeze, conditions of the twin list)."""
    metrics = cfg["metrics"]["S"]
    comp = {k: Path(e["path"]) for k, e in freeze["compartment_tables"].items()}
    exclude = [Path(e["path"]) for e in freeze["exclude_keys"]]
    parts = []
    for kind, g in twin_list.groupby("dataset"):
        e = freeze["spines"].get(kind)
        if e is None:
            continue
        raw = g["raw_neuron_id"].astype(str).unique().tolist()
        f = load_spine_frame(kind, Path(e["path"]), metadata_root, compartment_table=comp.get(kind), metrics=metrics, neurons=raw, exclude_keys=exclude)
        parts.append(f.assign(_key=_key(f))[["_key", *metrics]])
    real = pd.concat(parts, ignore_index=True).drop_duplicates("_key")
    t = twin_list.assign(_key=_key(twin_list))
    out = t.merge(real, on="_key", how="left")
    missing = int(out[metrics[0]].isna().sum())
    if missing:
        print(f"[stage4] S: {missing} listed real spines without morphometrics (left out)", flush=True)
    return out.drop(columns="_key")


def s_frame(real: pd.DataFrame, generated: pd.DataFrame, metrics: List[str]) -> pd.DataFrame:
    cols = ["neuron_id", "cell_type_binary", "cell_type", "compartment", *metrics]
    r = real[["dataset", *cols]].rename(columns={"dataset": "source_dataset"}).assign(side=s4.REAL)
    g = generated[["dataset", *cols]].rename(columns={"dataset": "source_dataset"}).assign(side=s4.GENERATED)
    return pd.concat([r, g], ignore_index=True)


def load_twins(name: str, dirs: List[Path], twin_list: pd.DataFrame, metrics: List[str]) -> Tuple[pd.DataFrame, List[pd.DataFrame], Dict]:
    """Generated twins of all seeds (pooled) and per seed; conditions taken from the twin list (identical to the real side)."""
    per_seed, info = [], {"dirs": [str(d) for d in dirs], "file": TWIN_FILES[name], "per_seed": []}
    cond = twin_list[["twin_id", "dataset", "neuron_id", "cell_type_binary", "cell_type", "compartment"]]
    for d in dirs:
        t = pd.read_parquet(d / TWIN_FILES[name])
        n = len(t)
        n_missing = int((~t["accepted"].astype(bool)).sum()) if "accepted" in t.columns else 0
        n_valid = float(t["valid"].astype(float).mean()) if "valid" in t.columns else float("nan")
        t = t[[c for c in t.columns if c not in cond.columns or c == "twin_id"]].merge(cond, on="twin_id", how="inner")
        t = t[np.isfinite(t[metrics].astype(float)).any(axis=1)]
        gi = json.loads((d / "twins_generation.json").read_text(encoding="utf-8")) if (d / "twins_generation.json").exists() else {}
        info["per_seed"].append({"dir": str(d), "seed": gi.get("generation_seed"), "n_twins": n, "n_without_accepted": n_missing,
                                 "share_valid_mesh": n_valid, "n_rows_with_metrics": int(len(t))})
        per_seed.append(t)
    return pd.concat(per_seed, ignore_index=True), per_seed, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--freeze", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, help="default: the one recorded in the freeze")
    ap.add_argument("--metadata-root", type=Path)
    ap.add_argument("--tp", action="append", default=[], help="DATASET=DIR[+DIR...][@NAME], generate_tp.py --n 0 sets of the val part")
    ap.add_argument("--twins-list", type=Path, help="twin list of the evaluated part (make_spine_twin_list.py)")
    ap.add_argument("--twins", action="append", default=[], help="mogen|mogen_drs=DIR[+DIR...] (select_spine_twins.py folders)")
    ap.add_argument("--floor", type=Path, help="reconstruction floor of the twin list (make_twin_floor.py folder)")
    ap.add_argument("--effects", type=Path, help="stage-1 folder (effects.csv) to show the train verdict of every factor row")
    ap.add_argument("--descriptive", nargs="*", default=["h01"], help="datasets without verdicts (decision 4)")
    ap.add_argument("--min-units", type=int, default=5, help="neurons per level / stratum")
    ap.add_argument("--min-spines", type=int, default=10, help="spines of a neuron (S); twins are <= 30 per neuron")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--ks-splits", type=int, default=500)
    ap.add_argument("--no-seed-table", action="store_true", help="skip the per-seed evaluation (T/P sets are read once more per seed)")
    ap.add_argument("--allow-changed", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    t0 = time.time()
    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    changed = pr.check_freeze(freeze)
    if changed:
        print("[stage4] inputs changed since the freeze:\n  " + "\n  ".join(changed), flush=True)
        if not args.allow_changed:
            raise SystemExit("stop: freeze the data again (new file) or pass --allow-changed")
    protocol_path = args.protocol or Path(freeze["protocol"]["path"])
    cfg = pr.load_protocol(protocol_path)
    st = cfg["statistics"]
    alpha, seed = float(st["alpha"]), int(st["seed"])
    metadata_root = args.metadata_root or Path(freeze["metadata_root"]["path"])
    comp = {k: Path(e["path"]) for k, e in freeze["compartment_tables"].items()}
    out = args.out or REPO_ROOT / "runs/analysis/neuron-model" / f"{time.strftime('%Y-%m-%d_%H%M%S')}_protocol-stage4"
    out.mkdir(parents=True, exist_ok=True)
    common = dict(min_units=args.min_units, n_boot=args.n_boot, descriptive=args.descriptive, alpha=alpha, seed=seed)
    shifts, factors, seeds, info = [], [], {}, {"tp": [], "twins": {}}

    tp_metrics = [m for mod in ("T", "P") for m in cfg["metrics"][mod]]
    for spec in args.tp:
        from src.neuron_model.global_report.generated import load_generated_tp

        ds, dirs, name = parse_tp(spec)
        print(f"[stage4] T/P {name} ({ds}): {len(dirs)} set(s)", flush=True)
        frame, set_info = load_generated_tp(dirs, metadata_root, label=name, compartment_table=comp, min_branches=int(st["min_branches"]), seed=seed)
        frame = pr.drop_compartments(frame.rename(columns={"dataset": "side"}), cfg)
        info["tp"].append(set_info)
        shifts.append(s4.metric_shifts(frame, tp_metrics, cfg, generator=name, level="branch", ks_splits=args.ks_splits, **common))
        factors.append(s4.factor_reproduction(frame, tp_metrics, cfg, generator=name, level="branch", **common))
        if len(dirs) > 1 and not args.no_seed_table:
            for d in dirs:
                f1, _ = load_generated_tp([d], metadata_root, label=name, compartment_table=comp, min_branches=int(st["min_branches"]), seed=seed)
                f1 = pr.drop_compartments(f1.rename(columns={"dataset": "side"}), cfg)
                seeds.setdefault(d.name, []).append(s4.metric_shifts(f1, tp_metrics, cfg, generator=name, level="branch", ks_splits=0, **common))

    if args.twins:
        if args.twins_list is None:
            raise SystemExit("--twins needs --twins-list")
        s_metrics = list(cfg["metrics"]["S"])
        twin_list = pd.read_parquet(args.twins_list)
        real = real_twin_spines(freeze, cfg, twin_list, metadata_root)
        print(f"[stage4] S: {len(real)} listed real spines of {real['neuron_id'].nunique()} neurons", flush=True)
        floor = None
        if args.floor is not None:
            floor, _, finfo = load_twins("floor", [args.floor], twin_list, s_metrics)
            info["twins"]["floor"] = finfo
            print(f"[stage4] S floor: {len(floor)} listed real spines through the chain with metrics", flush=True)
            frame = pr.drop_compartments(s_frame(real, floor, s_metrics), cfg)
            shifts.append(s4.metric_shifts(frame, s_metrics, cfg, generator=FLOOR_NAME, level="spine", min_rows=args.min_spines, ks_splits=args.ks_splits,
                                           **common).assign(reference="real"))
            factors.append(s4.factor_reproduction(frame, s_metrics, cfg, generator=FLOOR_NAME, level="spine", min_rows=args.min_spines,
                                                  **common).assign(reference="real"))
        for spec in args.twins:
            name, dirs = parse_twins(spec)
            gen, per_seed, tinfo = load_twins(name, dirs, twin_list, s_metrics)
            info["twins"][name] = tinfo
            print(f"[stage4] S {name}: {len(gen)} generated twins with metrics ({len(dirs)} seed(s))", flush=True)
            frame = pr.drop_compartments(s_frame(real, gen, s_metrics), cfg)
            shifts.append(s4.metric_shifts(frame, s_metrics, cfg, generator=name, level="spine", min_rows=args.min_spines, ks_splits=args.ks_splits, **common))
            factors.append(s4.factor_reproduction(frame, s_metrics, cfg, generator=name, level="spine", min_rows=args.min_spines, **common))
            if floor is not None:
                frame = pr.drop_compartments(s_frame(floor, gen, s_metrics), cfg)
                shifts.append(s4.metric_shifts(frame, s_metrics, cfg, generator=f"{name}_vs_floor", level="spine", min_rows=args.min_spines,
                                               ks_splits=args.ks_splits, **common).assign(reference="floor"))
                factors.append(s4.factor_reproduction(frame, s_metrics, cfg, generator=f"{name}_vs_floor", level="spine", min_rows=args.min_spines,
                                                      **common).assign(reference="floor"))
            if len(dirs) > 1 and not args.no_seed_table:
                for d, g1 in zip(dirs, per_seed):
                    f1 = pr.drop_compartments(s_frame(real, g1, s_metrics), cfg)
                    seeds.setdefault(d.name, []).append(s4.metric_shifts(f1, s_metrics, cfg, generator=name, level="spine", min_rows=args.min_spines // 2,
                                                                         ks_splits=0, **common))

    shift_t = pd.concat([t for t in shifts if len(t)], ignore_index=True) if any(len(t) for t in shifts) else pd.DataFrame()
    factor_t = pd.concat([t for t in factors if len(t)], ignore_index=True) if any(len(t) for t in factors) else pd.DataFrame()
    if args.effects is not None and (args.effects / "effects.csv").exists():
        factor_t = s4.join_stage1(factor_t, pd.read_csv(args.effects / "effects.csv"))
    seed_t = s4.seed_stability({k: pd.concat(v, ignore_index=True) for k, v in seeds.items()}) if seeds else pd.DataFrame()
    shift_t.to_csv(out / "metric_shifts.csv", index=False)
    factor_t.to_csv(out / "factor_reproduction.csv", index=False)
    seed_t.to_csv(out / "seeds.csv", index=False)
    (out / "stage4.md").write_text(s4.markdown_report(shift_t, factor_t, title="Этап 4 протокола v2: двойники против реальных (val)"), encoding="utf-8")
    pr.write_json(out / "run_info.json", {"freeze": str(args.freeze), "protocol": str(protocol_path), "changed_inputs": changed, "args": vars(args),
                                          "sets": info, "created": time.strftime("%Y-%m-%d %H:%M"), "host": os.environ.get("COMPUTERNAME", "")})
    try:
        from src.neuron_model.reports.stage4_report import write_report

        print(f"[stage4] page -> {write_report(out)}", flush=True)
    except Exception as exc:  # noqa: BLE001 - the tables are written; the page can be rebuilt by report_protocol_stage4.py
        print(f"[stage4] page not built ({type(exc).__name__}: {exc}); rebuild: report_protocol_stage4.py --dir {out}", flush=True)
    for name, t in (("metric shifts", shift_t), ("factor reproduction", factor_t)):
        if len(t):
            print(f"[stage4] {name}:")
            print(t.groupby(["generator", "dataset", "module", "verdict"]).size().unstack(fill_value=0).to_string())
    print(f"-> {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
