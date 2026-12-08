"""Score spine segmenters and labellings on one set of samples, neuron as the unit (``src/neuron_model/segmentation/evaluate.py``).

    python scripts/neuron_model/evaluate_spine_segmentation.py --index <samples>/index_minnie65.parquet --split val \
        --predictor spines=label:vertex_label --predictor neurd=label:vertex_label_alt \
        --predictor R10=run:<run R10> --predictor S=run:<run S> --predictor S2R10=run:<run S->R10> \
        --pair S2R10:R10 --pair S:R10 --out runs/analysis/neuron-model/<date>_spine-seg-eval

References: ``vertex_label`` (spines/; DenSpineEM: manual), ``vertex_label_alt`` (NEURD), ``synapse`` (VORTEX points),
``points`` (DenSpineEM labelled points: the point IoU of Gu et al. 2025; use ``--reference vertex_label points`` there).
``--shift NEW=BASE:VALUE`` adds predictor NEW = BASE with its spine border moved along the mesh (``shift_border``; VALUE nm,
> 0 towards the head, or ``chosen.json`` of ``calibrate_spine_border.py`` = the delta chosen on all its neurons, e.g. S at
200 nm after AX9): ``--shift S_b=S:<border_denspine>/chosen.json --pair S_b:S``. ``--synapse-only``
keeps only samples with synapse points (the independent reference; fast). Writes per_sample.csv, summary.csv,
pairs.csv, summary.md.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

if sys.platform == "win32":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # noqa: E402,F401

import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.neuron_model.segmentation.evaluate import (  # noqa: E402
    bootstrap_summary,
    border_delta,
    label_predictions,
    paired_difference,
    per_sample_rows,
    run_predictions,
    shifted_predictions,
    summary_markdown,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=Path, nargs="+", required=True)
    ap.add_argument("--split", default="val", help="split column value ('' = all)")
    ap.add_argument("--min-spines", type=int, default=0)
    ap.add_argument("--max-vertices", type=int, default=120000)
    ap.add_argument("--synapse-only", action="store_true")
    ap.add_argument("--predictor", action="append", required=True, help="NAME=label:<key> or NAME=run:<dir>[@checkpoint]")
    ap.add_argument("--shift", action="append", default=[], help="NEW=BASE:VALUE, VALUE nm or chosen.json[#name] (border shift of BASE)")
    ap.add_argument("--reference", nargs="*", default=["vertex_label", "vertex_label_alt", "synapse"])
    ap.add_argument("--pair", action="append", default=[], help="A:B (paired difference A - B)")
    ap.add_argument("--operator-cache", default=None)
    ap.add_argument("--k-eig", type=int, default=128)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    frames = []
    for ix in args.index:
        t = pd.read_parquet(ix)
        if len(t) == 0 or "path" not in t.columns:
            raise SystemExit(f"{ix}: empty sample index (an export that found nothing); re-run the export")
        t["abs_path"] = [str(Path(ix).parent / p) for p in t["path"]]
        frames.append(t)
    t = pd.concat(frames, ignore_index=True)
    if args.split:
        t = t[t["split"] == args.split]
    t = t[(t["n_spines"] >= args.min_spines) & (t["n_vertices"] <= args.max_vertices)]
    if args.synapse_only and "n_synapse_spine" in t.columns:
        t = t[(t["n_synapse_spine"].fillna(0) + t["n_synapse_shaft"].fillna(0)) > 0]
    paths, neurons = list(t["abs_path"]), list(t["neuron_id"].astype(str))
    print(f"{len(paths)} samples of {len(set(neurons))} neurons", flush=True)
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
    shifts = {}
    for spec in args.shift:
        new, _, rest = spec.partition("=")
        base, _, value = rest.partition(":")
        if base not in preds or not value:
            ap.error(f"--shift {spec!r}: NEW=BASE:VALUE with BASE one of {sorted(preds)}")
        delta = border_delta(value, base)
        preds[new] = shifted_predictions(paths, preds[base], delta)
        shifts[new] = {"base": base, "delta_nm": delta, "source": value}
        print(f"predictor {new}: {base} with the border moved by {delta:+g} nm", flush=True)
    rows = per_sample_rows(paths, neurons, preds, args.reference, args.operator_cache, args.k_eig)
    args.out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.out / "per_sample.csv", index=False)
    if shifts:
        import json

        (args.out / "border_shifts.json").write_text(json.dumps(shifts, indent=2), encoding="utf-8")
    summary = bootstrap_summary(rows, args.n_boot)
    summary.to_csv(args.out / "summary.csv", index=False)
    pairs = pd.concat([paired_difference(rows, *p.split(":"), n_boot=args.n_boot) for p in args.pair], ignore_index=True) if args.pair else None
    if pairs is not None:
        pairs.to_csv(args.out / "pairs.csv", index=False)
    md = summary_markdown(summary, pairs)
    if shifts:
        md += "\n" + "\n".join(f"- `{n}` = `{c['base']}` со сдвигом границы {c['delta_nm']:+g} нм ({c['source']})" for n, c in shifts.items()) + "\n"
    (args.out / "summary.md").write_text(md, encoding="utf-8")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows cp1251 console: the summary has U+2212
    except Exception:  # noqa: BLE001
        pass
    print(md)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
