"""Compare variants of the same T + P generation (chain BC: T0 rejection options) on the thin-branch deficit.

Tables only, seconds. Every variant is one or several ``generate_tp`` sets (one per seed) that were evaluated by
``evaluate_assembled_branches.py`` (``<set>/evaluation/evaluation_branches.csv``). Sets of the same seed share the
source branches (``generate_tp`` draws the sources before the generation), so a variant is compared with the
reference variant PAIRED, request by request; seeds are pooled as separate requests.

    python scripts/neuron_model/summarize_tp_variants.py --root <...>/t0_rejection_bc --reference base --out <folder>
    (variants = subfolders of --root, sets = their subfolders) or --variant NAME=<set>[+<set>...] repeatedly

Per variant: thin share (mean radius < 200 nm) generated / real, radius quantiles q05 / q10 / q50, P(generated thin |
real thin) and P(generated thin | real thick), spines per branch (generated minus real, where the real count is
known), acceptance rate, requests rejected in every attempt, rejection reasons, mean attempts of the accepted trunks,
and medians of the trunk functionals by the OWN radius class of each side (< 200 / 200-300 / >= 300 nm). Paired
differences with the reference: thin share, P(thin | real thin), mean excess of spines; 95 % cluster bootstrap over
the neurons of the sources. Writes ``summary.csv``, ``functionals.csv``, ``paired.csv``, ``summary.md``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

THIN_NM = 200.0
RADIUS_CLASSES = [(0.0, 200.0, "< 200"), (200.0, 300.0, "200-300"), (300.0, np.inf, ">= 300")]
FUNCTIONALS = ["kappa_rms_per_nm", "tortuosity", "kappa_autocorr_1um", "radius_cv", "radius_ratio_prox_dist"]


def load_set(tp_dir: Path, seed_tag: str) -> Dict[str, object]:
    ev = pd.read_csv(tp_dir / "evaluation" / "evaluation_branches.csv")
    req = pd.read_parquet(tp_dir / "branches.parquet").sort_values("branch_index").reset_index(drop=True)
    gen = ev[ev["kind"] == "generated"].reset_index(drop=True)
    real = ev[ev["kind"] == "real"].reset_index(drop=True)
    if not (len(gen) == len(real) == len(req)):
        raise SystemExit(f"{tp_dir}: cannot pair {len(req)} requests, {len(gen)} generated, {len(real)} real rows")
    src = req["source_branch"].astype(str)
    pairs = pd.DataFrame({
        "seed": seed_tag, "source_branch": src, "neuron": src.str.split("/").str[1],
        "r_gen": gen["mean_radius_nm"].to_numpy(float), "r_real": real["mean_radius_nm"].to_numpy(float),
        "n_gen": gen["n_spines"].to_numpy(float), "n_real": real["n_spines"].to_numpy(float),
        "attempts": req["trunk_attempts"].to_numpy(float) if "trunk_attempts" in req else np.nan,
    })
    for f in FUNCTIONALS:
        if f in gen.columns:
            pairs[f"{f}_gen"], pairs[f"{f}_real"] = gen[f].to_numpy(float), real[f].to_numpy(float)
    pairs["thin_gen"], pairs["thin_real"] = pairs["r_gen"] < THIN_NM, pairs["r_real"] < THIN_NM
    info = json.loads((tp_dir / "generation_info.json").read_text(encoding="utf-8"))
    return {"pairs": pairs, "trunk": info.get("trunk_summary") or {}, "dir": str(tp_dir)}


def _cond_share(p: pd.DataFrame, real_thin: bool) -> float:
    sel = p["thin_real"] == real_thin
    return float(p.loc[sel, "thin_gen"].mean()) if sel.any() else float("nan")


def variant_row(name: str, sets: List[Dict[str, object]]) -> Dict[str, object]:
    p = pd.concat([s["pairs"] for s in sets], ignore_index=True)
    n_req = sum(int(s["trunk"].get("n_requests", 0)) for s in sets)
    n_failed = sum(int(s["trunk"].get("n_failed", 0)) for s in sets)
    n_att = sum(int(s["trunk"].get("n_attempts", 0)) for s in sets)
    reasons: Dict[str, int] = {}
    for s in sets:
        for k, v in (s["trunk"].get("rejection_reasons") or {}).items():
            reasons[k] = reasons.get(k, 0) + int(v)
    excess = (p["n_gen"] - p["n_real"])[p["n_real"].notna()]
    row = {
        "variant": name, "n_sets": len(sets), "n_pairs": len(p), "n_requests": n_req, "n_failed": n_failed,
        "acceptance_rate": (n_req - n_failed) / n_att if n_att else float("nan"),
        "thin_share_gen": float(p["thin_gen"].mean()), "thin_share_real": float(p["thin_real"].mean()),
        "p_thin_given_real_thin": _cond_share(p, True), "p_thin_given_real_thick": _cond_share(p, False),
        "mean_attempts": float(np.nanmean(p["attempts"])), "mean_attempts_real_thin": float(np.nanmean(p.loc[p["thin_real"], "attempts"])) if p["thin_real"].any() else float("nan"),
        "spine_excess_mean": float(excess.mean()) if len(excess) else float("nan"),
        "rejections": "; ".join(f"{k} {v}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])),
    }
    for q in (5, 10, 50):
        row[f"r_q{q:02d}_gen"], row[f"r_q{q:02d}_real"] = float(np.nanpercentile(p["r_gen"], q)), float(np.nanpercentile(p["r_real"], q))
    return row


def functional_rows(name: str, p: pd.DataFrame) -> List[Dict[str, object]]:
    out = []
    for lo, hi, label in RADIUS_CLASSES:
        g, r = p[(p["r_gen"] >= lo) & (p["r_gen"] < hi)], p[(p["r_real"] >= lo) & (p["r_real"] < hi)]
        row = {"variant": name, "radius_class": label, "n_gen": len(g), "n_real": len(r)}
        for f in FUNCTIONALS:
            if f"{f}_gen" in p:
                row[f"{f}_gen"], row[f"{f}_real"] = float(np.nanmedian(g[f"{f}_gen"])) if len(g) else np.nan, float(np.nanmedian(r[f"{f}_real"])) if len(r) else np.nan
        out.append(row)
    return out


def _stat(p: pd.DataFrame, what: str) -> float:
    if what == "thin_share":
        return float(p["thin_gen"].mean())
    if what == "p_thin_given_real_thin":
        return _cond_share(p, True)
    e = (p["n_gen"] - p["n_real"])[p["n_real"].notna()]
    return float(e.mean()) if len(e) else float("nan")


def paired_diff(var: pd.DataFrame, ref: pd.DataFrame, what: str, n_boot: int, seed: int) -> Dict[str, float]:
    """Difference variant minus reference on the same requests (joined by seed + source + order), neuron bootstrap."""
    key = ["seed", "source_branch", "_k"]
    a, b = var.copy(), ref.copy()
    for t in (a, b):
        t["_k"] = t.groupby(["seed", "source_branch"]).cumcount()
    m = a.merge(b, on=key, suffixes=("", "_ref"))
    va = m[[c for c in m.columns if not c.endswith("_ref")]]
    vb = m[["seed", "source_branch", "_k", "neuron"] + [c for c in m.columns if c.endswith("_ref")]].rename(columns=lambda c: c[:-4] if c.endswith("_ref") else c)
    diff = _stat(va, what) - _stat(vb, what)
    rng = np.random.default_rng(seed)
    groups = m.groupby("neuron").indices
    names = list(groups)
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[names[i]] for i in rng.integers(0, len(names), len(names))])
        boots.append(_stat(va.iloc[idx], what) - _stat(vb.iloc[idx], what))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
    return {"what": what, "n_pairs": len(m), "n_neurons": len(names), "diff": diff, "lo": float(lo), "hi": float(hi)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, help="folder with one subfolder per variant, each holding generate_tp sets")
    ap.add_argument("--variant", action="append", default=[], help="NAME=<set>[+<set>...] (instead of / in addition to --root)")
    ap.add_argument("--reference", default="base")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    variants: Dict[str, List[Path]] = {}
    if args.root:
        for v in sorted(p for p in args.root.iterdir() if p.is_dir()):
            sets = sorted(s for s in v.iterdir() if (s / "evaluation" / "evaluation_branches.csv").exists())
            if sets:
                variants[v.name] = sets
    for spec in args.variant:
        name, paths = spec.split("=", 1)
        variants[name] = [Path(x) for x in paths.split("+")]
    if not variants:
        raise SystemExit("no evaluated sets found")
    loaded = {}
    for name, sets in variants.items():
        # the seed of a set is in its folder name (..._seed<k>); sets without it are numbered
        loaded[name] = [load_set(s, s.name.rsplit("_seed", 1)[-1] if "_seed" in s.name else str(i)) for i, s in enumerate(sets)]
    summary = pd.DataFrame([variant_row(n, s) for n, s in loaded.items()])
    pooled = {n: pd.concat([x["pairs"] for x in s], ignore_index=True) for n, s in loaded.items()}
    func = pd.DataFrame([r for n, p in pooled.items() for r in functional_rows(n, p)])
    paired = []
    if args.reference in pooled:
        for n, p in pooled.items():
            if n == args.reference:
                continue
            for what in ("thin_share", "p_thin_given_real_thin", "spine_excess"):
                paired.append({"variant": n, "reference": args.reference, **paired_diff(p, pooled[args.reference], what, args.n_boot, args.seed)})
    paired = pd.DataFrame(paired)
    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out / "summary.csv", index=False)
    func.to_csv(args.out / "functionals.csv", index=False)
    paired.to_csv(args.out / "paired.csv", index=False)

    lines = ["# T + P variants: thin branches", "", f"thin = mean radius < {THIN_NM:g} nm; pairs = generated branch and its real source.", "",
             "| variant | sets | pairs | failed | acceptance | thin gen / real | P(thin | real thin) | P(thin | real thick) | q05 gen / real | q10 gen / real | attempts (real thin) | spine excess |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in summary.itertuples():
        lines.append(f"| {r.variant} | {r.n_sets} | {r.n_pairs} | {r.n_failed} | {r.acceptance_rate:.3f} | {r.thin_share_gen:.3f} / {r.thin_share_real:.3f} | "
                     f"{r.p_thin_given_real_thin:.3f} | {r.p_thin_given_real_thick:.3f} | {r.r_q05_gen:.0f} / {r.r_q05_real:.0f} | {r.r_q10_gen:.0f} / {r.r_q10_real:.0f} | "
                     f"{r.mean_attempts:.2f} ({r.mean_attempts_real_thin:.2f}) | {r.spine_excess_mean:+.2f} |")
    lines += ["", "Rejection reasons:", ""] + [f"- {r.variant}: {r.rejections}" for r in summary.itertuples()]
    if len(paired):
        lines += ["", f"## Paired differences with `{args.reference}` (95 % cluster bootstrap over neurons)", "", "| variant | quantity | diff | 95 % interval | pairs | neurons |", "| --- | --- | --- | --- | --- | --- |"]
        for r in paired.itertuples():
            star = "*" if (r.lo > 0 or r.hi < 0) else ""
            lines.append(f"| {r.variant} | {r.what} | {r.diff:+.3f}{star} | [{r.lo:+.3f}; {r.hi:+.3f}] | {r.n_pairs} | {r.n_neurons} |")
    lines += ["", "## Trunk functionals by own radius class (medians, generated / real)", "",
              "| variant | radius, nm | n gen / real | " + " | ".join(FUNCTIONALS) + " |", "| --- | --- | --- | " + " | ".join("---" for _ in FUNCTIONALS) + " |"]
    for r in func.to_dict("records"):
        cells = [f"{r.get(f + '_gen', np.nan):.3g} / {r.get(f + '_real', np.nan):.3g}" for f in FUNCTIONALS]
        lines.append(f"| {r['variant']} | {r['radius_class']} | {r['n_gen']} / {r['n_real']} | " + " | ".join(cells) + " |")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
