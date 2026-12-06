"""Where do spine segmenters disagree with a reference labelling: at the spine-shaft border or on whole spines?
(``src/neuron_model/segmentation/boundary.py``; pilot AX, the R10 / S reversal between Minnie65 and DenSpineEM.)

    python scripts/neuron_model/diagnose_spine_boundaries.py --index <samples>/index_denspine.parquet --split test \
        --predictor r10=run:<run R10> --predictor s=run:<run S> --predictor s2r10=run:<run S->R10> \
        --pair r10:s --operator-cache <dir> --out runs/analysis/neuron-model/<date>_spine-boundaries-denspine

Reference: ``--reference`` (default ``vertex_label``: DenSpineEM manual labels, Minnie65 ``spines/``). Every vertex gets
the signed geodesic distance to the reference border (depth inside a reference spine > 0, distance into the shaft < 0).
Per predictor (pooled over samples; 95 % cluster bootstrap over neurons / dendrites; paired differences):
coverage of the reference spine area by depth (``cover_<lo>_<hi>``, nm) and of the base (depth < --base-nm) against the
rest, false spine area of the shaft by distance from a reference spine (``false_<lo>_<hi>``), share of reference spines
missed (coverage < 0.2), spurious predicted spines per 100 um^2, and the share of the error area within 200 nm of the
border (``near_error_share``). A border convention difference shows as errors concentrated at the base / near the
border; a data shift as missed or spurious whole spines far from it.
Writes ``profile.parquet``, ``true_instances.parquet``, ``pred_instances.parquet``, ``summary.csv``, ``pairs.csv``, ``summary.md``.
"""

from __future__ import annotations

import argparse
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

from src.neuron_model.segmentation.boundary import bootstrap, sample_diagnostics  # noqa: E402
from src.neuron_model.segmentation.evaluate import label_predictions, run_predictions  # noqa: E402
from src.neuron_model.segmentation.samples import load_sample  # noqa: E402

SHOW = ["cover_0_100", "cover_100_200", "cover_200_400", "cover_400_800", "cover_800_inf", "cover_base", "cover_rest",
        "false_0_100", "false_100_200", "false_200_400", "false_400_800", "false_800_inf", "missed_share",
        "missed_area_share", "false_inst_per_100um2", "near_error_share", "missed_area_frac", "false_area_frac"]


def markdown(summary: pd.DataFrame, pairs: pd.DataFrame, n_samples: int, n_neurons: int, ref: str, base_nm: float) -> str:
    lines = [f"# Spine borders against `{ref}`", "",
             f"{n_samples} samples of {n_neurons} neurons / dendrites; 95 % cluster bootstrap over them. cover_a_b: share of the "
             f"reference spine area at depth a..b nm predicted spine; false_a_b: share of the reference shaft area at distance a..b nm "
             f"from a reference spine predicted spine; base = depth < {base_nm:g} nm.", "",
             "| metric | " + " | ".join(summary["predictor"]) + " |", "| --- |" + " --- |" * len(summary)]
    s = summary.set_index("predictor")
    for m in SHOW:
        if m not in s.columns:
            continue
        cells = [f"{s.loc[p, m]:.3f} [{s.loc[p, m + '_lo']:.3f}; {s.loc[p, m + '_hi']:.3f}]" if np.isfinite(s.loc[p, m]) else "—" for p in s.index]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    if len(pairs):
        lines += ["", "## Paired differences", "", "| a − b | metric | diff | 95 % interval |", "| --- | --- | --- | --- |"]
        for r in pairs[pairs["metric"].isin(SHOW) & np.isfinite(pairs["diff"])].itertuples():
            star = "*" if (r.lo > 0 or r.hi < 0) else ""
            lines.append(f"| {r.a} − {r.b} | {r.metric} | {r.diff:+.3f}{star} | [{r.lo:+.3f}; {r.hi:+.3f}] |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=Path, nargs="+", required=True)
    ap.add_argument("--split", default="test", help="split column value ('' = all)")
    ap.add_argument("--min-spines", type=int, default=1)
    ap.add_argument("--max-vertices", type=int, default=120000)
    ap.add_argument("--max-samples", type=int, default=0, help="random subset of samples (0 = all)")
    ap.add_argument("--predictor", action="append", required=True, help="NAME=label:<key> or NAME=run:<dir>[@checkpoint]")
    ap.add_argument("--reference", default="vertex_label")
    ap.add_argument("--base-nm", type=float, default=200.0)
    ap.add_argument("--pair", action="append", default=[], help="A:B (paired difference A - B)")
    ap.add_argument("--operator-cache", default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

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
    if args.max_samples and len(t) > args.max_samples:
        t = t.sample(args.max_samples, random_state=args.seed)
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

    acc = {"profile": [], "true_instances": [], "pred_instances": [], "totals": []}
    for k, (path, neuron) in enumerate(zip(paths, neurons), 1):
        s = load_sample(Path(path))
        if args.reference not in s:
            continue
        o = sample_diagnostics(s, {name: p[path] for name, p in preds.items()}, label_key=args.reference, base_nm=args.base_nm)
        for key in acc:
            acc[key].append(o[key].assign(neuron_id=neuron, path=path))
        if k % 200 == 0:
            print(f"  {k}/{len(paths)}", flush=True)
    frames = {k: pd.concat(v, ignore_index=True) for k, v in acc.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    for k in ("profile", "true_instances", "pred_instances"):
        frames[k].to_parquet(args.out / f"{k}.parquet", index=False)
    pairs = [tuple(p.split(":")) for p in args.pair]
    res = bootstrap(frames, n_boot=args.n_boot, seed=args.seed, pairs=pairs)
    res["summary"].to_csv(args.out / "summary.csv", index=False)
    res["pairs"].to_csv(args.out / "pairs.csv", index=False)
    md = markdown(res["summary"], res["pairs"], len(paths), len(set(neurons)), args.reference, args.base_nm)
    (args.out / "summary.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
