"""Fitting and validation of T0 (t-module-technical-spec.md, sections 4, 7, 10).

``fit_t0`` fits T0 with each mean-profile variant on the train branches, calibrates the geometric limits on the
train branches (real branches must pass), generates one branch per validation request (same conditions and
length as the validation branch) and compares branch functionals of generated and validation branches
(W1, KS); the noise floor is the same comparison between two halves of the validation set (split by neuron).
Units: nm.
"""

from __future__ import annotations

import functools

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..significance import cluster_bootstrap_diff, ks_neuron_floor_test, ks_pvalue
from .conditions import DesignEncoder
from .constraints import TrunkLimits, check_trunk
from .generate import generate_trunks
from .models.t0_statistical import T0Branch, T0Model
from .representation import geometry_from_features

FUNCTIONALS = ("mean_radius_nm", "radius_ratio_prox_dist", "kappa_rms_per_nm", "tortuosity", "radius_cv", "kappa_autocorr_1um")


def functionals(kappa1: np.ndarray, kappa2: np.ndarray, log_radius: np.ndarray, step: float, gamma: np.ndarray = None) -> Dict[str, float]:
    r = np.exp(np.asarray(log_radius, dtype=float))
    m = len(r)
    # kappa carries M-1 steps; trunk records may append a NaN for the last node
    kappa1, kappa2 = np.asarray(kappa1, dtype=float)[: m - 1], np.asarray(kappa2, dtype=float)[: m - 1]
    k = np.hypot(kappa1, kappa2)
    q = max(1, m // 5)
    if gamma is None:
        gamma = geometry_from_features(kappa1, kappa2, log_radius, step)["gamma"]
    chord = float(np.linalg.norm(gamma[-1] - gamma[0]))
    lag = max(1, int(round(1000.0 / step)))
    kc = np.asarray(kappa1, dtype=float) - np.mean(kappa1)
    ac = float(np.corrcoef(kc[:-lag], kc[lag:])[0, 1]) if len(kc) > lag + 2 and kc.std() > 0 else float("nan")
    return {"mean_radius_nm": float(r.mean()), "radius_ratio_prox_dist": float(r[:q].mean() / r[-q:].mean()),
            "kappa_rms_per_nm": float(np.sqrt(np.mean(k ** 2))), "tortuosity": float((m - 1) * step / max(chord, 1e-9)),
            "radius_cv": float(r.std() / r.mean()), "kappa_autocorr_1um": ac}


def compare(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    from scipy import stats

    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return {"w1": float("nan"), "w1_rel": float("nan"), "ks": float("nan"), "median_a": float("nan"), "median_b": float("nan")}
    w1 = float(stats.wasserstein_distance(a, b))
    return {"w1": w1, "w1_rel": w1 / max(float(np.std(b)), 1e-12), "ks": float(stats.ks_2samp(a, b).statistic),
            "median_a": float(np.median(a)), "median_b": float(np.median(b))}


LENGTH_CLASSES = (("< 20 um", 0.0, 20000.0), ("20-50 um", 20000.0, 50000.0), (">= 50 um", 50000.0, 1e12))
RADIUS_CLASSES = (("r < 300 nm", 0.0, 300.0), ("300-500 nm", 300.0, 500.0), ("r >= 500 nm", 500.0, 1e12))


def _raw_radius_cv_by_radius(model: T0Model, requests: Sequence[Dict[str, Any]], val: Sequence[T0Branch], seed: int) -> Dict[str, Dict[str, float]]:
    """Real vs generated radius CV along a branch per class of the real median radius (first draw, no rejection)."""
    rng = np.random.default_rng(seed + 11)
    real_cv, gen_cv, radius = [], [], []
    for rec, b in zip(model.sample(list(requests), rng), val):
        r_real, r_gen = np.exp(b.log_radius), np.exp(rec["log_radius"])
        real_cv.append(float(r_real.std() / r_real.mean()))
        gen_cv.append(float(r_gen.std() / r_gen.mean()))
        radius.append(float(np.median(r_real)))
    real_cv, gen_cv, radius = np.asarray(real_cv), np.asarray(gen_cv), np.asarray(radius)
    out = {}
    for name, lo, hi in RADIUS_CLASSES:
        m = (radius >= lo) & (radius < hi)
        if m.sum() >= 3:
            out[name] = {"n": int(m.sum()), "real_median": float(np.median(real_cv[m])), "real_p90": float(np.percentile(real_cv[m], 90)),
                         "gen_median": float(np.median(gen_cv[m])), "gen_p90": float(np.percentile(gen_cv[m], 90))}
    return out


def _thin_share(model: T0Model, requests: Sequence[Dict[str, Any]], val: Sequence[T0Branch], seed: int) -> Dict[str, Dict[str, float]]:
    """Share of thin branches (median radius <= 150 / 200 nm) and the 5th percentile of the median radius, real vs
    generated (first draw, no rejection), overall and per class of the soma distance of the branch midpoint.

    Why: the spine density of an assembled branch depends sharply on the radius (real branches <= 150 nm carry no spines,
    and they are distal); the six trunk functionals do not show whether the thin distal population is reproduced."""
    rng = np.random.default_rng(seed + 17)
    real, gen, soma = [], [], []
    for rec, b, req in zip(model.sample(list(requests), rng), val, requests):
        real.append(float(np.median(np.exp(b.log_radius))))
        gen.append(float(np.median(np.exp(rec["log_radius"]))))
        start = req.get("soma_distance_start_nm")
        soma.append(np.nan if start is None or not np.isfinite(start) else float(start) + 0.5 * b.length)
    real, gen, soma = np.asarray(real), np.asarray(gen), np.asarray(soma)
    out = {}
    classes = [("all", -np.inf, np.inf), ("soma <100 um", 0.0, 1e5), ("soma 100-200 um", 1e5, 2e5), ("soma 200-400 um", 2e5, 4e5), ("soma >=400 um", 4e5, np.inf)]
    for name, lo, hi in classes:
        m = np.ones(len(real), bool) if name == "all" else (soma >= lo) & (soma < hi)
        if m.sum() >= 5:
            out[name] = {"n": int(m.sum()), "real_le150": float(np.mean(real[m] <= 150)), "gen_le150": float(np.mean(gen[m] <= 150)),
                         "real_le200": float(np.mean(real[m] <= 200)), "gen_le200": float(np.mean(gen[m] <= 200)),
                         "real_p5": float(np.percentile(real[m], 5)), "gen_p5": float(np.percentile(gen[m], 5))}
    return out


def _neuron_thin(model: T0Model, requests: Sequence[Dict[str, Any]], val: Sequence[T0Branch], val_neurons: Sequence[str], seed: int,
                 thin_nm: float = 200.0, min_branches: int = 5) -> Dict[str, Any]:
    """Thin branches (median radius <= ``thin_nm``) per NEURON and per pair (first draw, no rejection).

    ``per_neuron``: share of thin branches of every validation neuron with >= ``min_branches`` branches, quantiles over the
    neurons: real, generated with an independent effect per branch, and (model with a neuron effect) with one fresh
    effect per neuron. ``pairing``: P(generated thin | real thin) and P(generated thin | real thick) of the same request,
    independent vs the posterior of the neuron from its OTHER validation branches (leave one out). Why: chain AK0, the
    spine excess came from real thin branches getting a thick trunk."""
    rng = np.random.default_rng(seed + 23)
    neurons = np.asarray(list(val_neurons), dtype=object)
    real = np.array([float(np.median(np.exp(b.log_radius))) <= thin_nm for b in val])
    def draw(reqs):
        return np.array([float(np.median(np.exp(r["log_radius"]))) <= thin_nm for r in model.sample(list(reqs), rng)])
    variants = {"independent": draw(requests)}
    if model.has_neuron_effect:
        fresh = {n: model.fresh_neuron_effect(rng) for n in pd.unique(neurons)}
        variants["per_neuron"] = draw([dict(q, t0_neuron_effect=fresh[n]) for q, n in zip(requests, neurons)])
        idx_of = {}
        for i, n in enumerate(neurons):
            idx_of.setdefault(n, []).append(i)
        post = [dict(q, t0_neuron_effect=model.posterior_neuron_effect([val[j] for j in idx_of[n] if j != i], rng))
                for i, (q, n) in enumerate(zip(requests, neurons))]
        variants["posterior"] = draw(post)
    out: Dict[str, Any] = {"thin_nm": thin_nm, "n_branches": int(len(val)), "real_share": float(real.mean()), "per_neuron": {}, "pairing": {}}
    uniq, inv = np.unique(neurons.astype(str), return_inverse=True)
    counts = np.bincount(inv)
    keep = counts >= min_branches
    def quant(flags):
        share = np.bincount(inv, weights=flags.astype(float)) / counts
        s = share[keep]
        return {"n_neurons": int(keep.sum()), "median": float(np.median(s)), "p75": float(np.percentile(s, 75)), "p90": float(np.percentile(s, 90)),
                "sd": float(s.std()), "share_zero": float(np.mean(s == 0.0))} if keep.any() else {"n_neurons": 0}
    out["per_neuron"]["real"] = quant(real)
    for name, flags in variants.items():
        if name != "posterior":
            out["per_neuron"][name] = quant(flags)
        if name != "per_neuron":
            out["pairing"][name] = {"gen_share": float(flags.mean()), "p_thin_given_real_thin": float(flags[real].mean()) if real.any() else float("nan"),
                                    "p_thin_given_real_thick": float(flags[~real].mean()) if (~real).any() else float("nan")}
    return out


def _raw_tortuosity_by_length(model: T0Model, requests: Sequence[Dict[str, Any]], val: Sequence[T0Branch], seed: int) -> Dict[str, Dict[str, float]]:
    """Real vs generated tortuosity per length class; generated = one draw per request WITHOUT the rejection step
    (a structural excess of winding grows with the length when the heading diffuses freely)."""
    rng = np.random.default_rng(seed + 7)
    real_t, gen_t, lengths = [], [], []
    for rec, b in zip(model.sample(list(requests), rng), val):
        real_t.append(_real_functionals(b)["tortuosity"])
        gen_t.append(functionals(rec["kappa1"], rec["kappa2"], rec["log_radius"], rec["step"])["tortuosity"])
        lengths.append(b.length)
    real_t, gen_t, lengths = np.asarray(real_t), np.asarray(gen_t), np.asarray(lengths)
    out = {}
    for name, lo, hi in LENGTH_CLASSES:
        m = (lengths >= lo) & (lengths < hi)
        if m.sum() >= 3:
            out[name] = {"n": int(m.sum()), "real_median": float(np.median(real_t[m])), "real_p90": float(np.percentile(real_t[m], 90)),
                         "gen_median": float(np.median(gen_t[m])), "gen_p90": float(np.percentile(gen_t[m], 90))}
    return out


def _real_functionals(b: T0Branch) -> Dict[str, float]:
    return functionals(b.kappa1, b.kappa2, b.log_radius, b.step)


def calibrate_limits(train: Sequence[T0Branch], options: Optional[Dict[str, Any]] = None) -> TrunkLimits:
    """Validity thresholds from the training branches. ``options`` (all optional, empty = the old pooled thresholds):
    ``kappa_radius_edges_nm`` (e.g. [200, 300, 500]: kappa threshold per class of the median radius),
    ``min_branches`` (200), ``only_relax`` (true), ``radius_min_from_data`` (false), ``quantile`` (99.9), ``safety`` (1.2)."""
    o = dict(options or {})
    edges = o.get("kappa_radius_edges_nm")
    need_radii = bool(edges) or bool(o.get("radius_min_from_data", False))
    return TrunkLimits.from_data([np.hypot(b.kappa1, b.kappa2) for b in train], [_real_functionals(b)["tortuosity"] for b in train],
                                 quantile=float(o.get("quantile", 99.9)), safety=float(o.get("safety", 1.2)),
                                 radii=[np.exp(b.log_radius) for b in train] if need_radii else None, radius_edges_nm=edges,
                                 min_branches=int(o.get("min_branches", 200)), only_relax=bool(o.get("only_relax", True)),
                                 radius_min_from_data=bool(o.get("radius_min_from_data", False)))


def choose_subtype_prior(train: Sequence[T0Branch], val: Sequence[T0Branch], mean_kind: str, n_subtype: int, taus: Sequence[float],
                         gate_prior_sd: float = 1.0, log=functools.partial(print, flush=True)) -> Dict[str, Any]:
    """Prior sd tau of the detailed-type columns of ONE mean model (the profile pair theta = (log r_L, log r_0/r_L) only, seconds
    to minutes): fitted on train for every tau (0 = without detailed types), scored by the mean predictive log density of
    theta on the validation branches (a branch of a new neuron: the neuron effects integrated, ``heldout_loglik``). As P0: the
    detailed types stay only when they improve the held-out density. Declared before the run: the largest density wins."""
    from .models.t0_statistical import MEAN_MODELS, configure_subtypes

    rows = []
    for tau in sorted({0.0, *[float(t) for t in taus]}):
        m = configure_subtypes(MEAN_MODELS[mean_kind](), n_subtype, tau, gate_prior_sd)
        m.fit(train)
        ll = m.heldout_loglik(val)
        rows.append({"tau": tau, "val_loglik_per_branch": ll, "k": (getattr(m, "fit_info", None) or {}).get("chosen_k")})
    base = rows[0]["val_loglik_per_branch"]
    for r in rows:
        r["gain"] = r["val_loglik_per_branch"] - base
    best = max(rows, key=lambda r: r["val_loglik_per_branch"])
    log(f"[t0-subtype] {mean_kind}: " + "; ".join(f"tau {r['tau']:g}: val loglik/branch {r['val_loglik_per_branch']:.4f} ({r['gain']:+.4f}, K {r['k']})" for r in rows)
        + f" -> tau {best['tau']:g}" + (" (no detailed types)" if best["tau"] == 0 else ""))
    return {"rows": rows, "chosen": float(best["tau"])}


def _log_subtype_coefficients(model: T0Model, encoder: DesignEncoder, log) -> None:
    """Coefficients of the detailed types on log r_L (per component of the mixture), in % of the radius."""
    mean = model.mean
    coefs = getattr(mean, "coefs", None)
    coefs = np.asarray(coefs) if coefs is not None else np.asarray(mean.coef)[None]
    n = encoder.n_subtype
    parts = []
    for i, t in enumerate(encoder.subtypes):
        vals = [100.0 * (np.exp(c[len(c) - n + i, 0]) - 1.0) for c in coefs]
        parts.append(f"{t} " + "/".join(f"{v:+.0f}" for v in vals))
    log(f"[t0-subtype] r_L of the detailed type against its binary type, % (per component): " + ", ".join(parts))


def fit_t0(
    train: Sequence[T0Branch],
    val: Sequence[T0Branch],
    val_conditions: Sequence[Dict[str, Any]],
    val_neurons: Sequence[str],
    *,
    encoder: DesignEncoder,
    mean_models: Sequence[str] = ("parabola", "gam"),
    shrinkage_std: float = 0.3,
    max_iter: int = 200,
    length_bounds=(5000.0, 255500.0),
    direction: str = "multiscale",
    radius_residual: str = "multiscale",
    direction_options: Optional[Dict[str, Any]] = None,
    train_conditions: Sequence[Dict[str, Any]] = None,
    seed: int = 0,
    limits_options: Optional[Dict[str, Any]] = None,
    keep_thickness_attempts: int = 0,
    subtype_prior_sds: Sequence[float] = (),
    subtype_gate_prior_sd: float = 1.0,
    subtype_fixed_tau: Optional[float] = None,
    log=functools.partial(print, flush=True),
) -> Dict[str, Any]:
    """``subtype_prior_sds`` (detailed cell type, 2026-12-08): with an encoder that has subtype columns, the prior sd tau of
    each mean variant is chosen among these values (0 always included = no detailed types) by the predictive density of the
    pair theta on the validation branches (``choose_subtype_prior``), before the full fit. ``subtype_fixed_tau``: use this tau
    without a choice (cross-validation: the tau of the main run, so the held-out fold is not used to choose it)."""
    rng = np.random.default_rng(seed)
    log(f"[t0] {len(train)} train / {len(val)} validation branches: calibrating the validity checks ...")
    limits = calibrate_limits(train, limits_options)
    if limits.kappa_max_by_radius:
        log(f"[t0] kappa threshold by median radius: " + ", ".join(f"< {u if u is not None else 'inf'} nm: {v:.3g}" for u, v in limits.kappa_max_by_radius)
            + f" (pooled {limits.kappa_max:.3g}); radius_min {limits.radius_min_nm:.0f} nm")
    # the real branches must pass the checks (section 7): report the rejection rate on the validation set
    real_reject = []
    for b in val:
        g = geometry_from_features(b.kappa1, b.kappa2, b.log_radius, b.step)
        real_reject.append(not check_trunk(g["gamma"], g["radius"], g["kappa1"], g["kappa2"], b.step, limits)["passed"])
    real_f = [_real_functionals(b) for b in val]
    # noise floor: two halves of the validation set split by neuron (one validation neuron: by branch, optimistic)
    neurons = np.array(sorted(set(val_neurons)))
    if len(neurons) >= 2:
        half = set(rng.permutation(neurons)[: len(neurons) // 2])
        in_a = np.array([n in half for n in val_neurons])
        floor_by = "neuron"
    else:
        in_a = rng.permutation(len(val_neurons)) < len(val_neurons) // 2
        floor_by = "branch"
    floor = {f: compare([x[f] for x, m in zip(real_f, in_a) if m], [x[f] for x, m in zip(real_f, in_a) if not m]) for f in FUNCTIONALS}
    results: Dict[str, Any] = {}
    models: Dict[str, T0Model] = {}
    requests = [dict(c, length_nm=b.length, step_nm=b.step) for c, b in zip(val_conditions, val)]
    subtype_choice: Dict[str, Any] = {}
    n_sub = int(getattr(encoder, "n_subtype", 0))
    for mean in mean_models:
        tau = None
        if n_sub and mean != "gam" and subtype_fixed_tau is not None:
            tau = float(subtype_fixed_tau)
            subtype_choice[mean] = {"rows": [], "chosen": tau, "fixed": True}
            log(f"[t0-subtype] {mean}: tau {tau:g} fixed (no choice)")
        elif n_sub and mean != "gam":
            if not subtype_prior_sds:
                raise ValueError("the encoder has detailed-type columns: give subtype_prior_sds (model.subtype_prior_sd)")
            subtype_choice[mean] = choose_subtype_prior(train, val, mean, n_sub, subtype_prior_sds, subtype_gate_prior_sd, log=log)
            tau = subtype_choice[mean]["chosen"]
        log(f"[t0] variant {mean}: fitting ...")
        model = T0Model(mean, length_bounds=length_bounds, direction=direction, radius_residual=radius_residual, direction_options=direction_options,
                        subtype_prior_sd=tau, subtype_gate_prior_sd=subtype_gate_prior_sd).fit(train, encoder=encoder, shrinkage_std=shrinkage_std, max_iter=max_iter, progress=log)
        if n_sub and mean != "gam":
            _log_subtype_coefficients(model, encoder, log)
        info = getattr(model.mean, "fit_info", None)
        if info:  # parabola_mix: chosen number of components, BIC per K, components (weight, r_L at the intercept, sd)
            log(f"[t0] variant {mean}: K = {info['chosen_k']}; BIC per K " + ", ".join(f"{k}: {v['bic']:.0f}" for k, v in info["per_k"].items())
                + "; components " + "; ".join(f"w {c['weight']:.2f}, r_L {c['log_r_L_intercept_nm']:.0f} nm, sd(log r_L) {c['sd_log_r_L']:.2f}" for c in info["components"]))
        log(f"[t0] variant {mean}: generating and checking the validation set ...")
        records, summary = generate_trunks(model, requests, limits, seed=seed, model_id=f"t0-{mean}", keep_thickness_attempts=keep_thickness_attempts)
        gen_f = [functionals(r["kappa1"], r["kappa2"], np.log(r["radius"]), r["step"], r["gamma"]) for r in records if r is not None]
        metrics = {f: compare([x[f] for x in gen_f], [x[f] for x in real_f]) for f in FUNCTIONALS}
        # is the difference of the medians larger than chance? neurons are the unit of resampling (significance.py)
        gen_neurons = [n for r, n in zip(records, val_neurons) if r is not None]
        for f in FUNCTIONALS:
            metrics[f]["ci"] = cluster_bootstrap_diff([x[f] for x in gen_f], gen_neurons, [x[f] for x in real_f], list(val_neurons), n_boot=500, seed=seed)
            metrics[f]["ks_p_naive"] = ks_pvalue([x[f] for x in gen_f], [x[f] for x in real_f])
            # KS with the neuron as the unit: model vs real compared with half vs half of the real neurons (significance.py)
            metrics[f]["ks_neuron"] = ks_neuron_floor_test([x[f] for x in gen_f], gen_neurons, [x[f] for x in real_f], list(val_neurons), n_splits=1000, seed=seed)
        # tortuosity of the FIRST draw of every request (before rejection), real vs generated by length class
        raw = _raw_tortuosity_by_length(model, requests, val, seed)
        raw_cv = _raw_radius_cv_by_radius(model, requests, val, seed)
        thin = _thin_share(model, requests, val, seed)
        neuron_thin = _neuron_thin(model, requests, val, val_neurons, seed)
        # the same on (at most 500) TRAIN branches: matching there but not on validation = the validation neurons differ
        if train_conditions is not None:
            idx = np.random.default_rng(seed + 13).permutation(len(train))[:500]
            tr_req = [dict(train_conditions[i], length_nm=train[i].length, step_nm=train[i].step) for i in idx]
            raw_cv_train = _raw_radius_cv_by_radius(model, tr_req, [train[i] for i in idx], seed)
        else:
            raw_cv_train = {}
        results[mean] = {"generation": summary, "functionals": metrics, "tortuosity_by_length": raw, "radius_cv_by_radius": raw_cv, "radius_cv_by_radius_train": raw_cv_train, "thin_share": thin,
                         "neuron_thin": neuron_thin, "mean_w1_rel": float(np.nanmean([m["w1_rel"] for m in metrics.values()]))}
        models[mean] = model
        log(f"[t0] {mean:9s} acceptance {summary['acceptance_rate']:.3f}, rejected {summary.get('rejection_reasons', {})}, "
            f"mean W1/std over functionals {results[mean]['mean_w1_rel']:.3f}")
        for f, m in metrics.items():
            ci = m["ci"]
            ci_text = (f"  diff {ci['diff']:+.3g} [95 % CI {ci['lo']:+.3g}, {ci['hi']:+.3g}]{' *' if ci['significant'] else ''}; KS p (naive) {m['ks_p_naive']:.2g}" if np.isfinite(ci["diff"]) else "")
            log(f"       {f:24s} median generated {m['median_a']:.4g}  real {m['median_b']:.4g}  W1/std {m['w1_rel']:.2f}  (noise floor {floor[f]['w1_rel']:.2f}){ci_text}")
            kn = m.get("ks_neuron", {})
            if np.isfinite(kn.get("d_model", float("nan"))):
                log(f"       {'':24s} KS by neuron: D model {kn['d_model']:.3f} vs real halves median {kn['d_null_median']:.3f} / p95 {kn['d_null_p95']:.3f}, "
                    f"p {kn['p']:.3f}{' *' if kn['significant'] else ''} ({kn['n_neurons']} neurons, {kn['n_splits']} splits)")
        for name, v in raw.items():
            log(f"       tortuosity, length {name:12s} n {v['n']:3d}: real median {v['real_median']:.3f} p90 {v['real_p90']:.3f} | "
                f"generated (no rejection) median {v['gen_median']:.3f} p90 {v['gen_p90']:.3f}")
        for name, v in thin.items():
            log(f"       thin branches, {name:16s} n {v['n']:4d}: share <=150 nm real {v['real_le150']:.3f} gen {v['gen_le150']:.3f} | "
                f"<=200 nm real {v['real_le200']:.3f} gen {v['gen_le200']:.3f} | p5 of the median radius real {v['real_p5']:.0f} gen {v['gen_p5']:.0f} nm")
        ne = (model.mean.fit_info or {}).get("neuron_effect") if hasattr(model.mean, "fit_info") else None
        if ne:
            level = (f"level: sd log r_L {ne['sd_log_r_L']:.3f}, sd log ratio {ne['sd_log_ratio']:.3f}, share of the log r_L variance {ne['share_log_r_L']:.2f}"
                     if "sd_log_r_L" in ne else "level: off")
            gate = (f"gate: tau {ne['tau_gate']:.3f} (log odds thinnest vs thickest component; direction {[round(v, 2) for v in ne['gate_direction']]})"
                    if "tau_gate" in ne else "gate: off")
            hist = ne.get("history") or [{}]
            centring = (f"; mean level effect taken out by the centring: first round {[round(v, 3) for v in hist[0].get('mean_level_before_centring', [])]}, "
                        f"last {[round(v, 4) for v in hist[-1].get('mean_level_before_centring', [])]}") if "mean_level_before_centring" in hist[0] else ""
            log(f"       neuron effect ({ne['n_neurons']} neurons, {ne['iterations']} rounds, converged {ne.get('converged')}{centring})")
            log(f"       neuron effect: {level}; {gate}; within-neuron sd of the components "
                f"{[round(v, 3) for v in ne['sd_log_r_L_within_after']]} (without the effects {[round(v, 3) for v in ne['sd_log_r_L_within_before']]})")
        for name, v in neuron_thin["per_neuron"].items():
            if v.get("n_neurons"):
                log(f"       thin share per neuron ({name:11s}, {v['n_neurons']} neurons >= 5 branches): median {v['median']:.3f} p75 {v['p75']:.3f} p90 {v['p90']:.3f} "
                    f"sd {v['sd']:.3f}, neurons without thin {v['share_zero']:.2f}")
        for name, v in neuron_thin["pairing"].items():
            log(f"       pairing ({name:11s}): P(gen thin | real thin) {v['p_thin_given_real_thin']:.3f}, P(gen thin | real thick) {v['p_thin_given_real_thick']:.3f}, "
                f"gen thin {v['gen_share']:.3f} (real {neuron_thin['real_share']:.3f})")
        for part, table in (("val", raw_cv), ("train", raw_cv_train)):
            for name, v in table.items():
                log(f"       radius CV {part:5s}, {name:12s} n {v['n']:3d}: real median {v['real_median']:.3f} p90 {v['real_p90']:.3f} | "
                    f"generated median {v['gen_median']:.3f} p90 {v['gen_p90']:.3f}")
    chosen = min(results, key=lambda k: results[k]["mean_w1_rel"])
    report = {
        "n_train": len(train), "n_val": len(val), "limits": limits.to_dict(),
        "real_val_rejection_rate": float(np.mean(real_reject)) if real_reject else None,
        "noise_floor": floor, "noise_floor_by": floor_by, "noise_floor_mean_w1_rel": float(np.nanmean([m["w1_rel"] for m in floor.values()])),
        "variants": results, "chosen": chosen, "direction": models[chosen].direction.to_dict() if models[chosen].direction is not None else None,
        "radius_residual": models[chosen].radius.to_dict() if models[chosen].radius is not None else None,
        "pooled_ou": {"length_scales_nm": models[chosen].params_for("__pooled__").length_scales.tolist()},
        "subtypes": {"columns": list(getattr(encoder, "subtypes", ())), "choice": subtype_choice} if n_sub else None,
    }
    return {"models": models, "chosen": chosen, "limits": limits, "report": report}
