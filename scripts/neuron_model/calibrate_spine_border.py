"""Move the predicted spine-shaft border by delta nm and choose delta on held-out neurons
(``src/neuron_model/segmentation/border_calibration.py``; pilot AX, step AX9).

    # DenSpineEM: choose delta by 2-fold cross-fitting over dendrites on the point IoU, report held-out scores
    python scripts/neuron_model/calibrate_spine_border.py --index <samples>/index_denspine.parquet --split test \
        --predictor s=run:<run S> --predictor r10=run:<run R10> --predictor s2r10=run:<run S->R10> \
        --reference points vertex_label --select points:iou_spine --operator-cache <dir> --out <...>/border_denspine
    # Minnie65: the delta chosen on ALL DenSpineEM dendrites applied unchanged (transfer), scored on VORTEX synapses
    python scripts/neuron_model/calibrate_spine_border.py --index <samples>/index_minnie65.parquet --split val --synapse-only \
        --predictor ... --reference synapse vertex_label vertex_label_alt --select none --fixed-from <...>/border_denspine/chosen.json --out ...

Every predicted mask is shifted for every delta of ``--deltas`` (nm; > 0 moves the border towards the spine head and
removes predicted spines shallower than delta, < 0 moves it into the shaft). The rule of the choice is fixed in advance:
``--folds`` K folds of neurons / dendrites (``--seed``); for each fold the delta with the best pooled ``--select``
metric on the other folds (ties: smaller |delta|); cross-fitted score = held-out folds at their deltas, compared with
delta = 0 on the same samples (paired 95 % cluster bootstrap over neurons). ``chosen.json`` holds the delta chosen on all
neurons per predictor (for ``--fixed-from`` elsewhere). ``--fixed NAME=DELTA`` / ``--fixed-from``: fixed deltas compared
with 0 the same way. Writes rows.parquet, curve.csv, crossfit.csv, fixed.csv, chosen.json, summary.md.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if sys.platform == "win32":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # noqa: E402,F401  (before pandas / scipy on Windows)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.neuron_model.segmentation.border_calibration import DEFAULT_DELTAS, border_rows, cross_fit, curve, paired_against_zero  # noqa: E402
from src.neuron_model.segmentation.evaluate import label_predictions, run_predictions  # noqa: E402

SHOW = ["iou_spine", "inst_f1", "inst_precision", "inst_recall", "syn_recall", "syn_false_rate"]


def _fmt_pairs(t: pd.DataFrame) -> list:
    lines = ["| predictor | reference | metric | delta = 0 | shifted | diff [95 %] |", "| --- | --- | --- | --- | --- | --- |"]
    for r in t[t["metric"].isin(SHOW)].itertuples():
        star = "*" if (r.lo > 0 or r.hi < 0) else ""
        lines.append(f"| {r.predictor} | {r.reference} | {r.metric} | {r.value_zero:.3f} | {r.value:.3f} | {r.diff:+.3f}{star} [{r.lo:+.3f}; {r.hi:+.3f}] |")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=Path, nargs="+", required=True)
    ap.add_argument("--split", default="test", help="split column value ('' = all)")
    ap.add_argument("--min-spines", type=int, default=0)
    ap.add_argument("--max-vertices", type=int, default=120000)
    ap.add_argument("--max-samples", type=int, default=0, help="random subset of samples (0 = all)")
    ap.add_argument("--synapse-only", action="store_true", help="only samples with VORTEX synapse points")
    ap.add_argument("--predictor", action="append", required=True, help="NAME=label:<key> or NAME=run:<dir>[@checkpoint]")
    ap.add_argument("--reference", nargs="+", default=["points", "vertex_label"])
    ap.add_argument("--deltas", type=float, nargs="+", default=list(DEFAULT_DELTAS))
    ap.add_argument("--select", default="points:iou_spine", help="REFERENCE:METRIC maximised in the choice of delta, or 'none'")
    ap.add_argument("--minimise", action="store_true", help="the selection metric is minimised (e.g. syn_false_rate)")
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--fixed", action="append", default=[], help="NAME=DELTA: a fixed delta compared with 0")
    ap.add_argument("--fixed-from", type=Path, default=None, help="chosen.json of another run (delta chosen on all its neurons)")
    ap.add_argument("--operator-cache", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if 0.0 not in args.deltas:
        args.deltas = sorted(set(args.deltas) | {0.0})

    frames = []
    for ix in args.index:
        t = pd.read_parquet(ix)
        if len(t) == 0 or "path" not in t.columns:
            raise SystemExit(f"{ix}: empty sample index")
        t["abs_path"] = [str(Path(ix).parent / p) for p in t["path"]]
        frames.append(t)
    t = pd.concat(frames, ignore_index=True)
    if args.split:
        t = t[t["split"] == args.split]
    t = t[(t["n_spines"] >= args.min_spines) & (t["n_vertices"] <= args.max_vertices)]
    if args.synapse_only and "n_synapse_spine" in t.columns:
        t = t[(t["n_synapse_spine"].fillna(0) + t["n_synapse_shaft"].fillna(0)) > 0]
    if args.max_samples and len(t) > args.max_samples:
        t = t.sample(args.max_samples, random_state=args.seed)
    paths, neurons = list(t["abs_path"]), list(t["neuron_id"].astype(str))
    print(f"{len(paths)} samples of {len(set(neurons))} neurons; deltas {args.deltas}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preds = {}
    for spec in args.predictor:
        name, _, src = spec.partition("=")
        kind, _, value = src.partition(":")
        if kind == "label":
            preds[name] = label_predictions(paths, value)
        elif kind == "run":
            run_dir, _, ckpt = value.partition("@")
            preds[name] = run_predictions(Path(run_dir), paths, device, ckpt or "latest", args.operator_cache)
        else:
            ap.error(f"--predictor {spec!r}: label:<key> or run:<dir>")
        print(f"predictor {name}: done", flush=True)

    rows = border_rows(paths, neurons, preds, args.reference, args.deltas, progress=lambda m: print(m, flush=True))
    args.out.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(args.out / "rows.parquet", index=False)
    cur = curve(rows)
    cur.to_csv(args.out / "curve.csv", index=False)

    chosen, cross = {}, []
    if args.select.lower() != "none":
        sref, _, smetric = args.select.partition(":")
        for name in preds:
            cf = cross_fit(rows, name, sref, smetric, k=args.folds, seed=args.seed, maximise=not args.minimise)
            chosen[name] = {"delta_all": cf["delta_all"], "fold_deltas": cf["fold_deltas"]}
            p = paired_against_zero(cf["crossfit_rows"], rows, name, n_boot=args.n_boot, seed=args.seed)
            cross.append(p.assign(fold_deltas=json.dumps(cf["fold_deltas"])))
            print(f"[border] {name}: delta per fold {cf['fold_deltas']}, on all neurons {cf['delta_all']:g} nm", flush=True)
    cross = pd.concat(cross, ignore_index=True) if cross else pd.DataFrame()
    cross.to_csv(args.out / "crossfit.csv", index=False)
    (args.out / "chosen.json").write_text(json.dumps({"select": args.select, "folds": args.folds, "seed": args.seed, "deltas": args.deltas,
                                                      "chosen": chosen}, indent=2), encoding="utf-8")

    fixed = {}
    if args.fixed_from is not None:
        for name, c in json.loads(Path(args.fixed_from).read_text(encoding="utf-8"))["chosen"].items():
            fixed[name] = float(c["delta_all"])
    for spec in args.fixed:
        name, _, d = spec.partition("=")
        fixed[name] = float(d)
    fx = []
    for name, d in fixed.items():
        if name not in preds:
            continue
        if d not in set(rows["delta_nm"]):
            print(f"[border] {name}: fixed delta {d:g} not in the grid, skipped", flush=True)
            continue
        sel = rows[(rows["predictor"] == name) & (rows["delta_nm"] == d)]
        fx.append(paired_against_zero(sel, rows, name, n_boot=args.n_boot, seed=args.seed).assign(delta_nm=d))
    fx = pd.concat(fx, ignore_index=True) if fx else pd.DataFrame()
    fx.to_csv(args.out / "fixed.csv", index=False)

    lines = ["# Moving the predicted spine border", "", f"{len(paths)} samples of {len(set(neurons))} neurons / dendrites. delta > 0: border moved towards "
             "the spine head (predicted spines shallower than delta removed), < 0: into the shaft. Intervals: paired 95 % cluster bootstrap over neurons.", ""]
    if len(cross):
        lines += [f"## Cross-fitted delta ({args.folds} folds of neurons, selection {args.select}{' minimised' if args.minimise else ''})", ""]
        lines += [f"- {n}: delta per fold {c['fold_deltas']}, chosen on all neurons {c['delta_all']:g} nm" for n, c in chosen.items()] + [""]
        lines += _fmt_pairs(cross) + [""]
    if len(fx):
        lines += ["## Fixed deltas", ""] + [f"- {n}: {d:g} nm" for n, d in fixed.items() if n in preds] + [""] + _fmt_pairs(fx) + [""]
    lines += ["## Curves (pooled over all samples, descriptive)", "", "| predictor | reference | delta, nm | " + " | ".join(m for m in SHOW) + " |",
              "| --- | --- | --- | " + " | ".join("---" for _ in SHOW) + " |"]
    for r in cur.to_dict("records"):
        lines.append(f"| {r['predictor']} | {r['reference']} | {r['delta_nm']:g} | " + " | ".join(f"{r[m]:.3f}" if m in r and pd.notna(r[m]) else "—" for m in SHOW) + " |")
    md = "\n".join(lines) + "\n"
    (args.out / "summary.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
