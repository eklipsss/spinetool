"""Stage 4 of the evaluation protocol v2 (docs/neuron-model/specs/evaluation-protocol-v2-draft.md): every generated object is the
TWIN of a real validation object (same conditions, same source neuron), and T, P and S are judged by the same tests.

Input: one tidy frame per module level with a column ``side`` (``real`` / ``generated``), ``source_dataset`` (minnie65 / h01),
``neuron_id`` (``<dataset>:<id>``, the SOURCE neuron on both sides), ``cell_type_binary``, ``cell_type``, ``compartment`` and the
metrics:

- S: one row per spine (a real listed spine, or one generated twin of it; ``scripts/neuron_model/protocol_stage4.py`` builds it from
  the twin list and ``twins_mogen[_drs].parquet``);
- T and P: one row per (neuron, compartment) group of branches (``generated.load_generated_tp``: every eligible validation branch is
  generated once per seed, ``generate_tp.py --n 0``; seeds are pooled before the group medians).

Two tables.

**Metric shifts** (``metric_shifts``), per generator x dataset x stratum (all / binary type / detailed type / compartment) x metric.
The value of a neuron is the median of its rows (S: spines, at least ``min_rows``; T / P: groups). Only neurons present on both
sides count, so the comparison is PAIRED by source neuron. Shift d = median of the generated neuron values / median of the real
ones - 1 (relative metrics) or their difference (metrics with an absolute threshold, ``protocol.is_absolute``); 95 % interval
from a bootstrap of the neurons (the same resampled neurons on both sides), p by inversion of the percentile interval, q by
Benjamini-Hochberg over the metrics of one (generator, dataset, module, stratum). Verdicts with the PRACTICAL threshold of the
protocol (not a noise floor; the same threshold that decided the conditions at stage 2):

    ``differs``       q < alpha (``relevant``: and |d| >= threshold)
    ``equivalent``    not significant and the whole interval inside +-threshold
    ``undetermined``  neither (``min_margin`` = |d| + 1.645 SE: the threshold equivalence would need)

Next to it the Kolmogorov-Smirnov test with the neuron as the unit (``significance.ks_neuron_floor_test`` on the rows: is the
generated distribution farther from the real one than half of the real neurons is from the other half).

**Factor reproduction** (``factor_reproduction``), per generator x dataset x factor x pair of levels x metric: the effect of the
factor in the real data e_r and in the generated data e_g with the definitions of stage 1 (between neurons: median of the neuron
values of a / of b - 1; within a neuron, compartments: median over the neurons of (v_a - v_b), relative to the median of v_b),
both on the SAME neurons (validation, present on both sides), and the difference e_g - e_r with a paired bootstrap of the neurons
(resampled within each level for a between-neuron factor). Verdicts: ``reproduced`` (interval of the difference inside
+-threshold), ``not_reproduced`` (q < alpha, BH over the metrics of one generator x dataset x module x factor), ``undetermined``.
A factor that did not become a condition is checked as well: a generator must not invent a difference the data do not have.

Datasets in ``descriptive`` (decision 4 of the protocol, 2026-12-08: H01, 9 validation neurons) get every number and the verdict
``descriptive``: with 3 inhibitory and 6 excitatory validation neurons a verdict would reflect the number of neurons, not the
model. H01 T and P are judged by the cross-validation over all 88 H01 neurons (``cv_tp_neurons.py``), H01 S descriptively.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..significance import ks_neuron_floor_test
from ..spine_generation.evaluation.morphology_by_condition import bh_qvalues
from .protocol import is_absolute, metric_module, threshold

REAL, GENERATED = "real", "generated"
STRATA = ("cell_type_binary", "cell_type", "compartment")
EXCLUDED_TYPES = ("Unsure", "Unsure E", "Unsure I")
METRIC_VERDICTS = ("differs", "equivalent", "undetermined", "not_tested", "descriptive")
FACTOR_VERDICTS = ("reproduced", "not_reproduced", "undetermined", "not_tested", "descriptive")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _kind(metric: str, ref: float, cfg: Mapping[str, Any]) -> str:
    return "abs" if (is_absolute(metric, cfg) or not np.isfinite(ref) or abs(ref) < 1e-12) else "rel"


def _shift(xg: np.ndarray, xr: np.ndarray, kind: str) -> float:
    if not len(xg) or not len(xr):
        return float("nan")
    mg, mr = float(np.median(xg)), float(np.median(xr))
    if kind == "rel":
        return mg / mr - 1.0 if mr != 0 else float("nan")
    return mg - mr


def _percentile_p(boot: np.ndarray) -> float:
    boot = boot[np.isfinite(boot)]
    B = len(boot)
    if not B:
        return float("nan")
    return float(min(1.0, 2 * min((1 + int((boot <= 0).sum())) / (1 + B), (1 + int((boot >= 0).sum())) / (1 + B))))


def _interval(boot: np.ndarray) -> Tuple[float, float, float]:
    boot = boot[np.isfinite(boot)]
    if len(boot) < 2:
        return float("nan"), float("nan"), float("nan")
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return float(lo), float(hi), float(np.std(boot, ddof=1))


def neuron_values(frame: pd.DataFrame, metrics: Sequence[str], *, by: Sequence[str] = (), min_rows: int = 1) -> pd.DataFrame:
    """Median of every metric per (side, source dataset, neuron, *by) with ``n_rows``; groups with fewer than ``min_rows`` rows
    are dropped. Cell types are attached (constant within a neuron)."""
    keys = ["side", "source_dataset", "neuron_id", *by]
    f = frame[[c for c in dict.fromkeys(keys + ["cell_type_binary", "cell_type"] + list(metrics)) if c in frame.columns]]
    g = f.groupby(keys, dropna=False, sort=True)
    out = g[list(metrics)].median()
    out["n_rows"] = g.size()
    for col in ("cell_type_binary", "cell_type"):
        if col in f.columns and col not in by:
            out[col] = g[col].first()
    out = out.reset_index()
    return out[out["n_rows"] >= min_rows].reset_index(drop=True)


def _paired(values: pd.DataFrame, metric: str, by: Sequence[str] = ()) -> pd.DataFrame:
    """Neuron (x by) values of both sides side by side, only units present on both sides with a finite metric."""
    keys = ["neuron_id", *by]
    r = values[values["side"] == REAL].set_index(keys)[metric].rename("real")
    g = values[values["side"] == GENERATED].set_index(keys)[metric].rename("generated")
    both = pd.concat([r, g], axis=1, join="inner").dropna()
    return both.reset_index()


def _verdict_metric(q: float, lo: float, hi: float, thr: float, alpha: float) -> str:
    if not np.isfinite(q):
        return "not_tested"
    if q < alpha:
        return "differs"
    if np.isfinite(thr) and np.isfinite(lo) and lo > -thr and hi < thr:
        return "equivalent"
    return "undetermined"


def _verdict_factor(q: float, lo: float, hi: float, thr: float, alpha: float) -> str:
    if not np.isfinite(q):
        return "not_tested"
    if np.isfinite(thr) and np.isfinite(lo) and lo > -thr and hi < thr:
        return "reproduced"
    if q < alpha:
        return "not_reproduced"
    return "undetermined"


def _apply_bh(rows: List[Dict[str, Any]], family: Sequence[str], verdict: Callable[..., str], alpha: float,
              descriptive: Iterable[str]) -> pd.DataFrame:
    table = pd.DataFrame(rows)
    if not len(table):
        return table
    table["q"] = np.nan
    tested = table["p"].notna()
    for _, idx in table[tested].groupby(list(family), dropna=False).groups.items():
        table.loc[idx, "q"] = bh_qvalues(table.loc[idx, "p"].to_numpy(float))
    table["verdict"] = [verdict(q, lo, hi, t, alpha) for q, lo, hi, t in
                        zip(table["q"], table["ci_low"], table["ci_high"], table["threshold"])]
    desc = table["dataset"].isin(list(descriptive)) & (table["verdict"] != "not_tested")
    table.loc[desc, "verdict"] = "descriptive"
    return table


def _strata(values: pd.DataFrame, min_units: int, strata: Sequence[str]) -> List[Tuple[str, str]]:
    """(column, value) of every stratum with at least ``min_units`` real neurons; ("all", "all") first."""
    plan = [("all", "all")]
    real = values[values["side"] == REAL]
    for col in strata:
        if col == "compartment" or col not in real.columns:
            continue
        counts = real.groupby(col)["neuron_id"].nunique()
        plan += [(col, str(v)) for v, n in counts.items() if n >= min_units and str(v) not in EXCLUDED_TYPES and pd.notna(v)]
    return plan


# ---------------------------------------------------------------------------
# metric shifts
# ---------------------------------------------------------------------------


def metric_shifts(frame: pd.DataFrame, metrics: Sequence[str], cfg: Mapping[str, Any], *, generator: str, level: str,
                  min_rows: int = 1, min_units: int = 5, strata: Sequence[str] = STRATA, n_boot: int = 2000, ks_splits: int = 500,
                  descriptive: Sequence[str] = ("h01",), alpha: float = 0.05, seed: int = 0) -> pd.DataFrame:
    """One row per (dataset, stratum, metric); see the module docstring. ``level``: spine (S) / branch (T, P by metric)."""
    rng = np.random.default_rng(seed + 401)
    metrics = [m for m in metrics if m in frame.columns]
    rows: List[Dict[str, Any]] = []
    for ds in sorted(frame["source_dataset"].dropna().astype(str).unique()):
        f = frame[frame["source_dataset"].astype(str) == ds]
        nv = neuron_values(f, metrics, min_rows=min_rows)
        plan = _strata(nv, min_units, strata)
        if "compartment" in strata and "compartment" in f.columns:
            cv = neuron_values(f, metrics, by=["compartment"], min_rows=min_rows)
            counts = cv[cv["side"] == REAL].groupby("compartment")["neuron_id"].nunique()
            plan += [("compartment", str(v)) for v, n in counts.items() if n >= min_units and pd.notna(v)]
        for col, value in plan:
            if col == "compartment":
                vals = cv[cv["compartment"].astype(str) == value]
                rows_f = f[f["compartment"].astype(str) == value]
            elif col == "all":
                vals, rows_f = nv, f
            else:
                vals = nv[nv[col].astype(str) == value]
                rows_f = f[f[col].astype(str) == value]
            for m in metrics:
                pair = _paired(vals, m)
                row = {"generator": generator, "level": level, "module": metric_module(m, level), "dataset": ds, "stratum_column": col,
                       "stratum": value, "metric": m, "n_neurons": int(len(pair)), "threshold": threshold(m, cfg), "p": np.nan}
                if len(pair) < min_units:
                    rows.append(row)
                    continue
                xr, xg = pair["real"].to_numpy(float), pair["generated"].to_numpy(float)
                kind = _kind(m, float(np.median(xr)), cfg)
                d = _shift(xg, xr, kind)
                boot = np.empty(n_boot)
                for b in range(n_boot):
                    idx = rng.integers(0, len(xr), len(xr))
                    boot[b] = _shift(xg[idx], xr[idx], kind)
                lo, hi, se = _interval(boot)
                neurons = set(pair["neuron_id"])
                rr = rows_f[(rows_f["side"] == REAL) & rows_f["neuron_id"].isin(neurons)]
                rg = rows_f[(rows_f["side"] == GENERATED) & rows_f["neuron_id"].isin(neurons)]
                ks = ks_neuron_floor_test(rg[m].to_numpy(float), rg["neuron_id"].to_numpy(), rr[m].to_numpy(float), rr["neuron_id"].to_numpy(),
                                          n_splits=ks_splits, seed=seed) if ks_splits else {}
                row.update({"effect_kind": kind, "median_real": float(np.median(xr)), "median_generated": float(np.median(xg)), "shift": d,
                            "ci_low": lo, "ci_high": hi, "se": se, "p": _percentile_p(boot),
                            "min_margin": float(abs(d) + 1.645 * se) if np.isfinite(se) else np.nan,
                            "n_rows_real": int(len(rr)), "n_rows_generated": int(len(rg)),
                            "ks_d": ks.get("d", np.nan), "ks_d_model": ks.get("d_model", np.nan), "ks_d_null_median": ks.get("d_null_median", np.nan),
                            "ks_p": ks.get("p", np.nan)})
                rows.append(row)
    table = _apply_bh(rows, ["generator", "dataset", "module", "stratum_column", "stratum"], _verdict_metric, alpha, descriptive)
    if len(table):
        table["relevant"] = (table["verdict"] == "differs") & (table["shift"].abs() >= table["threshold"])
    return table


# ---------------------------------------------------------------------------
# factor reproduction
# ---------------------------------------------------------------------------


def _between_effect(xa: np.ndarray, xb: np.ndarray, kind: str) -> float:
    return _shift(xa, xb, kind)


def _within_effect(va: np.ndarray, vb: np.ndarray, kind: str) -> float:
    if not len(va):
        return float("nan")
    d = float(np.median(va - vb))
    if kind == "rel":
        ref = abs(float(np.median(vb)))
        return d / ref if ref > 0 else float("nan")
    return d


def _between_pairs(values: pd.DataFrame, col: str, min_units: int, levels: Optional[Sequence[str]]) -> List[Tuple[str, str]]:
    real = values[values["side"] == REAL]
    counts = real.groupby(col)["neuron_id"].nunique()
    ok = sorted(str(v) for v, n in counts.items() if n >= min_units and pd.notna(v) and str(v) not in EXCLUDED_TYPES)
    if levels is not None:
        return [(levels[0], levels[1])] if all(l in ok for l in levels[:2]) else []
    return list(combinations(ok, 2))


FACTOR_PLAN = {
    "cell_type_binary": ("between", ("inhibitory", "excitatory")),
    "cell_type": ("between", None),
    "compartment": ("within", ("apical", "basal", "uncertain")),
}


def factor_reproduction(frame: pd.DataFrame, metrics: Sequence[str], cfg: Mapping[str, Any], *, generator: str, level: str,
                        factors: Sequence[str] = ("cell_type_binary", "cell_type", "compartment"), min_rows: int = 1, min_units: int = 5,
                        n_boot: int = 2000, descriptive: Sequence[str] = ("h01",), alpha: float = 0.05, seed: int = 0) -> pd.DataFrame:
    """One row per (dataset, factor, pair of levels, metric); see the module docstring."""
    rng = np.random.default_rng(seed + 503)
    metrics = [m for m in metrics if m in frame.columns]
    rows: List[Dict[str, Any]] = []
    for ds in sorted(frame["source_dataset"].dropna().astype(str).unique()):
        f = frame[frame["source_dataset"].astype(str) == ds]
        nv = neuron_values(f, metrics, min_rows=min_rows)
        cv = neuron_values(f, metrics, by=["compartment"], min_rows=min_rows) if "compartment" in f.columns else None
        for factor in factors:
            mode, levels = FACTOR_PLAN[factor]
            if mode == "between":
                if factor not in nv.columns:
                    continue
                pairs = _between_pairs(nv, factor, min_units, levels)
            else:
                if cv is None:
                    continue
                present = set(cv.loc[cv["side"] == REAL, "compartment"].dropna().astype(str))
                pairs = [(a, b) for a, b in combinations(levels, 2) if a in present and b in present]
            for a, b in pairs:
                for m in metrics:
                    row = {"generator": generator, "level": level, "module": metric_module(m, level), "dataset": ds, "factor": factor, "mode": mode,
                           "a": a, "b": b, "metric": m, "threshold": threshold(m, cfg), "p": np.nan}
                    if mode == "between":
                        pair = _paired(nv, m).merge(nv[nv["side"] == REAL][["neuron_id", factor]], on="neuron_id")
                        pa, pb = pair[pair[factor].astype(str) == a], pair[pair[factor].astype(str) == b]
                        row.update({"n_a": int(len(pa)), "n_b": int(len(pb))})
                        if len(pa) < min_units or len(pb) < min_units:
                            rows.append(row)
                            continue
                        ra, rb, ga, gb = (x.to_numpy(float) for x in (pa["real"], pb["real"], pa["generated"], pb["generated"]))
                        kind = _kind(m, float(np.median(rb)), cfg)
                        er, eg = _between_effect(ra, rb, kind), _between_effect(ga, gb, kind)
                        boot = np.empty((n_boot, 2))
                        for k in range(n_boot):
                            ia, ib = rng.integers(0, len(ra), len(ra)), rng.integers(0, len(rb), len(rb))
                            boot[k] = (_between_effect(ra[ia], rb[ib], kind), _between_effect(ga[ia], gb[ib], kind))
                    else:
                        pa = _paired(cv[cv["compartment"].astype(str) == a], m)
                        pb = _paired(cv[cv["compartment"].astype(str) == b], m)
                        both = pa.merge(pb, on="neuron_id", suffixes=("_a", "_b"))
                        row.update({"n_a": int(len(both)), "n_b": int(len(both))})
                        if len(both) < min_units:
                            rows.append(row)
                            continue
                        ra, rb, ga, gb = (both[c].to_numpy(float) for c in ("real_a", "real_b", "generated_a", "generated_b"))
                        kind = _kind(m, float(np.median(rb)), cfg)
                        er, eg = _within_effect(ra, rb, kind), _within_effect(ga, gb, kind)
                        boot = np.empty((n_boot, 2))
                        for k in range(n_boot):
                            i = rng.integers(0, len(ra), len(ra))
                            boot[k] = (_within_effect(ra[i], rb[i], kind), _within_effect(ga[i], gb[i], kind))
                    diff = boot[:, 1] - boot[:, 0]
                    lo, hi, se = _interval(diff)
                    rlo, rhi, _ = _interval(boot[:, 0])
                    glo, ghi, _ = _interval(boot[:, 1])
                    row.update({"effect_kind": kind, "effect_real": er, "effect_real_low": rlo, "effect_real_high": rhi,
                                "effect_generated": eg, "effect_generated_low": glo, "effect_generated_high": ghi,
                                "difference": eg - er, "ci_low": lo, "ci_high": hi, "se": se, "p": _percentile_p(diff),
                                "share_reproduced": eg / er if np.isfinite(er) and abs(er) > 1e-12 else np.nan})
                    rows.append(row)
    return _apply_bh(rows, ["generator", "dataset", "module", "factor"], _verdict_factor, alpha, descriptive)


def join_stage1(factors: pd.DataFrame, effects: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Adds the stage-1 verdict of the same (dataset, factor, levels, metric) on TRAIN (``effects.csv`` of build_effect_table.py):
    ``stage1_verdict``, ``stage1_relevant``, ``stage1_effect``. Pairs are matched in either order (the effect sign is not used)."""
    if effects is None or not len(effects) or not len(factors):
        return factors
    e = effects.copy()
    e["dataset"] = e["dataset"].astype(str)
    cols = ["dataset", "factor", "metric", "a", "b"]
    look = {}
    for r in e.to_dict("records"):
        for a, b in ((r.get("a"), r.get("b")), (r.get("b"), r.get("a"))):
            look.setdefault((r["dataset"], r["factor"], r["metric"], str(a), str(b)), r)
    out = factors.copy()
    hit = [look.get((r["dataset"], r["factor"], r["metric"], str(r["a"]), str(r["b"]))) for r in out[cols].to_dict("records")]
    out["stage1_verdict"] = [h.get("verdict") if h else None for h in hit]
    out["stage1_relevant"] = [bool(h.get("relevant")) if h else None for h in hit]
    out["stage1_effect"] = [h.get("effect") if h else np.nan for h in hit]
    return out


# ---------------------------------------------------------------------------
# seeds and report
# ---------------------------------------------------------------------------


def seed_stability(per_seed: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Shifts of the stratum "all" of every seed side by side (``per_seed``: {seed label: metric_shifts table})."""
    parts = []
    for label, t in per_seed.items():
        if t is None or not len(t):
            continue
        s = t[t["stratum_column"] == "all"][["generator", "dataset", "module", "metric", "shift", "ci_low", "ci_high", "verdict"]]
        parts.append(s.assign(seed=label))
    if not parts:
        return pd.DataFrame()
    long = pd.concat(parts, ignore_index=True)
    wide = long.pivot_table(index=["generator", "dataset", "module", "metric"], columns="seed", values="shift", aggfunc="first")
    wide.columns = [f"shift_{c}" for c in wide.columns]
    wide = wide.reset_index()
    shift_cols = [c for c in wide.columns if c.startswith("shift_")]
    if len(shift_cols) >= 2:
        wide["seed_range"] = wide[shift_cols].max(axis=1) - wide[shift_cols].min(axis=1)
    return wide


def _fmt(x: Any, kind: Any) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    return f"{100 * x:+.1f} %" if kind == "rel" else f"{x:+.3g}"


VERDICT_RU = {"differs": "**отличается**", "equivalent": "совпадает", "undetermined": "не определено", "not_tested": "не проверялось",
              "descriptive": "описательно", "reproduced": "воспроизведён", "not_reproduced": "**не воспроизведён**"}


def markdown_report(shifts: pd.DataFrame, factors: pd.DataFrame, *, title: str = "Этап 4") -> str:
    """Two blocks per generator x dataset: shifts of the stratum "all" per module, then the factor rows with a real effect or a
    verdict other than reproduced."""
    from .protocol import metric_name

    lines = [f"# {title}", ""]
    if shifts is not None and len(shifts):
        for (gen, ds), g in shifts[shifts["stratum_column"] == "all"].groupby(["generator", "dataset"], sort=False):
            floor = "reference" in g.columns and str(g["reference"].iloc[0]) == "floor"
            ref = "реальных после той же цепочки реконструкции (пол)" if floor else "реальных"
            lines += [f"## {gen}, {ds}: сдвиг сгенерированных относительно {ref} (все нейроны)", "",
                      f"| модуль | метрика | нейронов | {'пол' if floor else 'реальные'} | сгенерированные | сдвиг [95 %] | порог | вердикт | КС p |",
                      "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
            for r in g.sort_values(["module", "metric"]).to_dict("records"):
                kind = r.get("effect_kind")
                thr = r["threshold"]
                thr_s = "—" if not np.isfinite(thr) else (f"±{100 * thr:.0f} %" if kind == "rel" else f"±{thr:g}")
                ci = f"{_fmt(r.get('shift'), kind)} [{_fmt(r.get('ci_low'), kind)}; {_fmt(r.get('ci_high'), kind)}]"
                lines.append(f"| {r['module']} | {metric_name(r['metric'])} | {r['n_neurons']} | {r.get('median_real', np.nan):.4g} | "
                             f"{r.get('median_generated', np.nan):.4g} | {ci} | {thr_s} | {VERDICT_RU.get(r['verdict'], r['verdict'])} | "
                             f"{r.get('ks_p', np.nan):.3g} |")
            v = g["verdict"].value_counts()
            lines += ["", "Итого: " + ", ".join(f"{VERDICT_RU.get(k, k)} {n}" for k, n in v.items()), ""]
    if factors is not None and len(factors):
        for (gen, ds), g in factors.groupby(["generator", "dataset"], sort=False):
            lines += [f"## {gen}, {ds}: воспроизведение эффектов факторов", "",
                      "| модуль | фактор | a / b | метрика | эффект реальных [95 %] | эффект модели [95 %] | разность [95 %] | вердикт | этап 1 |",
                      "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
            for r in g.sort_values(["module", "factor", "a", "b", "metric"]).to_dict("records"):
                if r["verdict"] == "not_tested":
                    continue
                kind = r.get("effect_kind")
                st1 = r.get("stage1_verdict") or "—"
                if r.get("stage1_relevant"):
                    st1 += " (сущ.)"
                lines.append(f"| {r['module']} | {r['factor']} | {r['a']} / {r['b']} | {metric_name(r['metric'])} | "
                             f"{_fmt(r.get('effect_real'), kind)} [{_fmt(r.get('effect_real_low'), kind)}; {_fmt(r.get('effect_real_high'), kind)}] | "
                             f"{_fmt(r.get('effect_generated'), kind)} [{_fmt(r.get('effect_generated_low'), kind)}; {_fmt(r.get('effect_generated_high'), kind)}] | "
                             f"{_fmt(r.get('difference'), kind)} [{_fmt(r.get('ci_low'), kind)}; {_fmt(r.get('ci_high'), kind)}] | "
                             f"{VERDICT_RU.get(r['verdict'], r['verdict'])} | {st1} |")
            v = g["verdict"].value_counts()
            lines += ["", "Итого: " + ", ".join(f"{VERDICT_RU.get(k, k)} {n}" for k, n in v.items()), ""]
    return "\n".join(lines) + "\n"


__all__ = ["FACTOR_PLAN", "GENERATED", "REAL", "STRATA", "factor_reproduction", "join_stage1", "markdown_report", "metric_shifts",
           "neuron_values", "seed_stability"]
