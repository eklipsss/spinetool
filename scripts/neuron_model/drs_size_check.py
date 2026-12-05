"""Does density-ratio selection (DRS) fix the SIZE of generated spines? Held-out check by tables only (mac-light).

Design (cross-fitting on disjoint neurons AND disjoint generation seeds, repeated):
  for every repeat r (a random split of the real neurons into halves F / E) and every seed direction (fit seed i, apply to
  seed j != i):
    * the selector (``evaluation.density_ratio.DensityRatioSelector``: calibrated classifier real / generated on the 11 log
      morphometrics, r = p / (1 - p), accept with min(1, r / M), M = 95 % quantile on the fitting seed) is fitted on the
      real spines of the neurons F and the generated spines of seed i;
    * it is applied to seed j; the kept spines (``drs``) and a RANDOM subset of seed j of the same size (``rand``: the
      control with the same sample size, i.e. the same power) are compared with the real spines of the neurons E.
Per size metric (Volume, Area, ConvexHullVolume, Length, JunctionArea; plus the other metrics in the tables):
  * d = ln(median set / median real), 95 % interval: real resampled by neuron, the set by sample;
  * Kolmogorov-Smirnov with the neuron as the unit (``significance.ks_sample_vs_neurons``): D of the set against one half
    of the E neurons versus D of a real sample of the same size from the other half; p, BH over metrics per set;
  * quantile ratios q_set / q_real at q = 0.05 ... 0.99 (does the selection fix the tails, not only the median), with the
    spread of real-vs-real (half E1 against half E2) as the noise floor.
Figures (Russian labels): mechanism (acceptance against volume), ECDFs, quantile ratios, KS over repeats.
``--marginals``: only the densities of all 11 morphometrics for ONE replicate (split 0, first seed -> second seed; for the
first --model it is replicate 0 of the full run): real spines of the half E, the whole seed, the kept spines, the random
subset of the same size and, when the evaluation has it, the floor (real spines through the chain), as quality_report.s_overall.

    python scripts/neuron_model/drs_size_check.py --eval <generator-evaluation dir> --model mogen_A --model mogen_v3 \
        --repeats 10 --out runs/analysis/neuron-model/<date>_drs-size-check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.neuron_model.significance import ks_sample_vs_neurons  # noqa: E402
from src.neuron_model.spine_generation.evaluation.density_ratio import DensityRatioSelector  # noqa: E402
from src.neuron_model.spine_generation.evaluation.paired_bootstrap import METRICS, neuron_of  # noqa: E402

SIZE = ("Volume", "Area", "ConvexHullVolume", "Length", "JunctionArea")
RU = {"Volume": "Объём", "Area": "Площадь", "ConvexHullVolume": "Объём выпуклой оболочки", "Length": "Длина",
      "JunctionArea": "Площадь основания", "OpenAngle": "Угол раскрытия", "CVD": "CVD", "AverageDistance": "Среднее расстояние",
      "LengthVolumeRatio": "Длина / объём", "LengthAreaRatio": "Длина / площадь", "ConvexHullRatio": "ConvexHullRatio"}
UNITS = {"Volume": ("мкм³", 1e-9), "Area": ("мкм²", 1e-6), "ConvexHullVolume": ("мкм³", 1e-9), "Length": ("мкм", 1e-3),
         "JunctionArea": ("мкм²", 1e-6)}
QS = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
PINK, GREEN, GREY, INK, MUTED = "#d6418f", "#3f8a2a", "#8e9196", "#1d1d1f", "#7a7a82"


def bh(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.any():
        ps = p[ok]
        order = np.argsort(ps)
        q = np.empty_like(ps)
        q[order] = np.minimum.accumulate((ps[order] * len(ps) / np.arange(1, len(ps) + 1))[::-1])[::-1]
        out[ok] = np.minimum(q, 1.0)
    return out


def median_ratio(x, real, groups, rng, n_boot):
    x, r = np.log(x[x > 0]), np.log(real)
    d = np.median(x) - np.median(r)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        pick = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        boots[b] = np.median(x[rng.integers(0, len(x), len(x))]) - np.median(r[pick])
    return d, np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def quantile_ratio(x, real):
    x = x[np.isfinite(x) & (x > 0)]
    return np.quantile(x, QS) / np.quantile(real, QS)


def one_replicate(real, gens, model, fit_seed, eval_seed, half_f, rng, n_boot, n_splits, metrics):
    neurons = real["neuron"].to_numpy()
    rf, re_ = real[np.isin(neurons, half_f)], real[~np.isin(neurons, half_f)]
    sel = DensityRatioSelector(seed=int(rng.integers(1 << 30))).fit(rf, gens[fit_seed])
    g = gens[eval_seed]
    acc_p = sel.score(g)
    keep = sel.accept(g, rng)
    rand = np.sort(rng.choice(len(g), int(keep.sum()), replace=False))
    sets = {"all": g, "drs": g[keep], "rand": g.iloc[rand]}
    en = re_["neuron"].to_numpy()
    ref = {}
    for m in metrics:
        r = re_[m].to_numpy(float)
        okr = np.isfinite(r) & (r > 0)
        e = en[okr]
        ref[m] = (r[okr], e, [np.flatnonzero(e == n) for n in pd.unique(e)])
    rows, qrows = [], []
    for name, frame in sets.items():
        for m in metrics:
            x = frame[m].to_numpy(float)
            x = x[np.isfinite(x) & (x > 0)]
            r, e, groups = ref[m]
            d, lo, hi = median_ratio(x, r, groups, rng, n_boot)
            ks = ks_sample_vs_neurons(np.log(x), None, np.log(r), e, n_splits=n_splits, seed=int(rng.integers(1 << 30)))
            rows.append({"model": model, "fit_seed": fit_seed, "eval_seed": eval_seed, "set": name, "metric": m, "n": len(x),
                         "d": d, "lo": lo, "hi": hi, "ks_d": ks["d_model"], "ks_null_p95": ks["d_null_p95"], "ks_p": ks["p"]})
            if m in SIZE:
                qrows.append({"model": model, "fit_seed": fit_seed, "eval_seed": eval_seed, "set": name, "metric": m,
                              **{f"q{q:g}": v for q, v in zip(QS, quantile_ratio(x, r))}})
    # real-vs-real floor of the quantile ratios: half E1 of the evaluation neurons against half E2
    names = pd.unique(en)
    e1 = rng.permutation(names)[: len(names) // 2]
    for m in SIZE:
        r = re_[m].to_numpy(float)
        a, b = r[np.isin(en, e1)], r[~np.isin(en, e1)]
        a, b = a[np.isfinite(a) & (a > 0)], b[np.isfinite(b) & (b > 0)]
        qrows.append({"model": model, "fit_seed": fit_seed, "eval_seed": eval_seed, "set": "real_half", "metric": m,
                      **{f"q{q:g}": v for q, v in zip(QS, quantile_ratio(a, b))}})
    t = pd.DataFrame(rows)
    for name in sets:
        mask = t["set"] == name
        t.loc[mask, "ks_q"] = bh(t.loc[mask, "ks_p"])
    info = {"M": sel.M_, "kept": int(keep.sum()), "n": len(g), "mean_accept_fit": sel.mean_accept_}
    mech = pd.DataFrame({"Volume": g["Volume"].to_numpy(float), "Area": g["Area"].to_numpy(float), "accept_p": acc_p, "kept": keep})
    return t, pd.DataFrame(qrows), info, mech, re_, sets


def setup_style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                         "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 14, "figure.titlesize": 15,
                         "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#c9cbd0", "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#ececef", "grid.linewidth": 0.8, "legend.frameon": False})
    return plt


def fig_mechanism(plt, mech, real_e, model_label, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    v = mech["Volume"].to_numpy() * 1e-9
    ok = np.isfinite(mech["accept_p"]) & (v > 0)
    a1.scatter(v[ok], mech["accept_p"][ok], s=14, color=PINK, alpha=0.55, lw=0)
    a1.set_xscale("log")
    a1.set_xlabel("Объём сгенерированного шипика, мкм³")
    a1.set_ylabel("Вероятность принятия min(1, r/M)")
    a1.set_title("Отбор отбрасывает слишком крупные и слишком мелкие")
    r = real_e["Volume"].to_numpy(float) * 1e-9
    allv = np.r_[r[np.isfinite(r) & (r > 0)], v[v > 0]]
    bins = np.logspace(np.log10(np.percentile(allv, 0.5)), np.log10(np.percentile(allv, 99.5)), 22)
    a2.hist(r, bins=bins, density=True, histtype="stepfilled", color="#e3e4e8", label="Реальные (проверочные нейроны)")
    a2.hist(v[v > 0], bins=bins, density=True, histtype="step", lw=1.8, ls="--", color=PINK, label=f"{model_label}, все")
    kv = v[mech["kept"].to_numpy() & (v > 0)]
    a2.hist(kv, bins=bins, density=True, histtype="step", lw=2.2, color=PINK, label=f"{model_label} + отбор")
    a2.set_xscale("log")
    a2.set_xlabel("Объём, мкм³")
    a2.set_ylabel("Плотность")
    a2.set_title("Распределение объёма")
    a2.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_ecdf(plt, sets, real_e, model_label, path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))
    for ax, m in zip(axes.ravel(), ("Volume", "Area", "ConvexHullVolume", "Length")):
        unit, k = UNITS[m]
        for lab, x, kw in (("Реальные", real_e[m].to_numpy(float), dict(color=GREY, lw=2.6)),
                           (f"{model_label}, все", sets["all"][m].to_numpy(float), dict(color=PINK, lw=1.8, ls="--")),
                           (f"{model_label} + отбор", sets["drs"][m].to_numpy(float), dict(color=PINK, lw=2.2))):
            x = np.sort(x[np.isfinite(x) & (x > 0)]) * k
            ax.plot(x, np.arange(1, len(x) + 1) / len(x), label=lab, **kw)
        ax.set_xscale("log")
        ax.set_xlabel(f"{RU[m]}, {unit}")
        ax.set_ylabel("Доля шипиков ≤ x")
        ax.set_title(RU[m])
    axes[0, 0].legend(fontsize=10, loc="lower right")
    fig.suptitle(f"Эмпирические функции распределения размеров: {model_label} до и после отбора")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_quantiles(plt, q, model, model_label, path):
    cols = [f"q{x:g}" for x in QS]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, m in zip(axes, ("Volume", "Area", "ConvexHullVolume")):
        t = q[(q["model"] == model) & (q["metric"] == m)]
        for name, lab, kw in (("real_half", "Реальные против реальных (шум)", dict(color=GREY)),
                              ("all", f"{model_label}, все", dict(color=PINK, ls="--")),
                              ("drs", f"{model_label} + отбор", dict(color=PINK)),
                              ("rand", "Случайное подмножество того же размера", dict(color=GREEN, ls=":"))):
            v = t[t["set"] == name][cols].to_numpy(float)
            if not len(v):
                continue
            med, lo, hi = np.median(v, 0), np.percentile(v, 5, axis=0), np.percentile(v, 95, axis=0)
            if name == "real_half":
                ax.fill_between(QS, lo, hi, color="#e3e4e8", label=lab)
            elif name != "rand":
                ax.plot(QS, med, marker="o", lw=2, label=lab, **kw)
                ax.fill_between(QS, lo, hi, color=kw["color"], alpha=0.12 if name == "drs" else 0.06)
        ax.axhline(1, color=MUTED, lw=1)
        ax.set_yscale("log")
        ax.set_yticks([0.5, 0.75, 1, 1.5, 2, 3, 5, 8])
        ax.set_yticklabels(["0,5", "0,75", "1", "1,5", "2", "3", "5", "8"])
        ax.set_xscale("logit")
        ax.set_xticks(QS)
        ax.set_xticklabels([f"{x:g}".replace(".", ",") for x in QS], fontsize=9)
        ax.set_xlabel("Квантиль")
        ax.set_title(RU[m])
    axes[0].set_ylabel("Квантиль модели / квантиль реальных")
    axes[0].legend(fontsize=9.5, loc="upper left")
    fig.suptitle(f"Отношение квантилей размера к реальным ({model_label}; медиана и 90 % повторов)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_ks(plt, t, model, model_label, path):
    t = t[(t["model"] == model) & t["set"].isin(["rand", "drs"])]
    metrics = list(METRICS)
    share = t.assign(sig=t["ks_q"] < 0.05).groupby(["set", "metric"])["sig"].mean().unstack(0).reindex(metrics)
    fig, ax = plt.subplots(figsize=(12, 5.6))
    x = np.arange(len(metrics))
    ax.bar(x - 0.2, share["rand"], 0.4, color=GREEN, label="Случайное подмножество того же размера")
    ax.bar(x + 0.2, share["drs"], 0.4, color=PINK, label=f"{model_label} + отбор")
    for xi, (vr, vd) in enumerate(zip(share["rand"], share["drs"])):
        ax.text(xi - 0.2, vr + 0.02, f"{vr:.2f}".replace(".", ","), ha="center", fontsize=9, color=MUTED)
        ax.text(xi + 0.2, vd + 0.02, f"{vd:.2f}".replace(".", ","), ha="center", fontsize=9, color=PINK)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticklabels(["0", "0,25", "0,5", "0,75", "1"])
    ax.set_xticks(x)
    ax.set_xticklabels([RU[m] for m in metrics], rotation=30, ha="right")
    ax.set_ylabel("Доля повторов с отличием\n(КС, нейрон — единица, BH)")
    ax.set_ylim(0, 1.12)
    ax.set_title(f"КС с нейроном как единицей: {model_label} до и после отбора")
    ax.legend(fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_marginals(args, real, splits, labels) -> None:
    """Densities of the 11 morphometrics (the figure of quality_report.s_overall) for one replicate per model."""
    from src.neuron_model import quality_report as qr
    from src.neuron_model.quality_report import S_DISPLAY, S_LABELS, distribution_grid

    # the floor is dashed green: the generated sets here are pink (all), purple (kept), amber (random)
    qr.GEN_EXTRA = ("#d6418f", "#8a6bd1", "#b7791f")

    fs, es = args.seeds[0], args.seeds[1]
    floor_path = args.eval / "postprocessed" / f"morphometrics_real_poisson_seed{es}.parquet"
    floor = pd.read_parquet(floor_path) if floor_path.exists() else None
    log_cols = [m for m in METRICS if m not in ("OpenAngle", "CVD", "ConvexHullRatio")]
    scale = {m: f for m, (f, _) in S_DISPLAY.items()}
    for model in args.model:
        rng = np.random.default_rng(args.seed)
        names = np.array(sorted(real["neuron"].unique()))
        for _ in range(args.repeats):  # the same random stream as the full run: for the first model this is its replicate 0
            rng.permutation(names)
        gens = {s: pd.read_parquet(args.eval / "postprocessed" / f"morphometrics_{model}_seed{s}.parquet") for s in args.seeds}
        t, q, info, mech, real_e, sets = one_replicate(real, gens, model, fs, es, splits[0], rng, 50, 20, METRICS)
        lab = labels[model]
        n_all, n_kept = len(sets["all"]), len(sets["drs"])
        shown = {f"MoGen: {n_all} шипиков": sets["all"], f"MoGen + отбор: {n_kept}/{n_all} шипиков": sets["drs"],
                 f"MoGen: случайные {len(sets['rand'])}/{n_all} шипиков": sets["rand"]}
        path = args.out / f"drs_marginals_{model}.png"
        distribution_grid(real_e, shown, floor, S_LABELS, path, "hist", log_cols,
                          f"{lab}: морфометрики до и после отбора (подгонка: нейроны A + зерно {fs}, проверка: нейроны B + зерно {es})",
                          scale=scale, labels={"real": "Реальные B: " + f"{len(real_e):,}".replace(",", " ") + f" шипиков, {real_e['neuron'].nunique()} нейронов",
                                               "floor": f"Реальные после постобработки: {len(floor) if floor is not None else 0} шипиков"})
        print(f"{model}: kept {info['kept']} of {info['n']} -> {path}", flush=True)
        if args.fig_dir:
            import shutil

            args.fig_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, args.fig_dir / path.name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", type=Path, required=True, help="evaluate_generators output (real_test_morphometrics.parquet, postprocessed/)")
    ap.add_argument("--model", action="append", required=True, help="generated set name (postprocessed/morphometrics_<name>_seed<k>.parquet)")
    ap.add_argument("--label", action="append", help="display name per --model (default: the name)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--n-splits", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fig-dir", type=Path, help="also copy the figures here")
    ap.add_argument("--marginals", action="store_true", help="only the 11-metric density figure of one replicate per model")
    ap.add_argument("--replot", action="store_true", help="only redraw the quantile and KS figures from the CSVs in --out")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    labels = dict(zip(args.model, args.label or args.model))

    real = pd.read_parquet(args.eval / "real_test_morphometrics.parquet", columns=["spine_key", *METRICS])
    real["neuron"] = real["spine_key"].map(neuron_of)
    names = np.array(sorted(real["neuron"].unique()))
    print(f"real: {len(real)} spines of {len(names)} neurons")
    rng = np.random.default_rng(args.seed)
    splits = [rng.permutation(names)[: len(names) // 2] for _ in range(args.repeats)]
    args.out.mkdir(parents=True, exist_ok=True)
    plt = setup_style()
    if args.marginals:
        fig_marginals(args, real, splits, labels)
        return
    if args.replot:
        t, q = pd.read_csv(args.out / "per_metric.csv"), pd.read_csv(args.out / "quantile_ratios.csv")
        for model in args.model:
            fig_quantiles(plt, q, model, labels[model], args.out / f"drs_quantiles_{model}.png")
            fig_ks(plt, t, model, labels[model], args.out / f"drs_ks_{model}.png")
        if args.fig_dir:
            import shutil

            for p in args.out.glob("*.png"):
                shutil.copy2(p, args.fig_dir / p.name)
        return
    tables, qtables, infos = [], [], []
    for model in args.model:
        gens = {s: pd.read_parquet(args.eval / "postprocessed" / f"morphometrics_{model}_seed{s}.parquet") for s in args.seeds}
        for r, half in enumerate(splits):
            for fs in args.seeds:
                for es in args.seeds:
                    if es == fs:
                        continue
                    t, q, info, mech, real_e, _ = one_replicate(real, gens, model, fs, es, half, rng, args.n_boot, args.n_splits, METRICS)
                    t["repeat"] = q["repeat"] = r
                    tables.append(t)
                    qtables.append(q)
                    infos.append({"model": model, "repeat": r, "fit_seed": fs, "eval_seed": es, **info})
                    print(f"{model} repeat {r} fit {fs} -> eval {es}: kept {info['kept']} of {info['n']}; KS significant "
                          f"all {int((t[t.set == 'all'].ks_q < 0.05).sum())} / rand {int((t[t.set == 'rand'].ks_q < 0.05).sum())} "
                          f"/ drs {int((t[t.set == 'drs'].ks_q < 0.05).sum())} of {len(METRICS)}", flush=True)
                    if r == 0 and fs == args.seeds[0]:
                        sets = {"all": gens[es], "drs": gens[es][mech["kept"].to_numpy()]}
                        fig_mechanism(plt, mech, real_e, labels[model], args.out / f"drs_mechanism_{model}.png")
                        fig_ecdf(plt, sets, real_e, labels[model], args.out / f"drs_size_ecdf_{model}.png")
    t = pd.concat(tables, ignore_index=True)
    q = pd.concat(qtables, ignore_index=True)
    t.to_csv(args.out / "per_metric.csv", index=False)
    q.to_csv(args.out / "quantile_ratios.csv", index=False)
    pd.DataFrame(infos).to_csv(args.out / "replicates.csv", index=False)
    for model in args.model:
        fig_quantiles(plt, q, model, labels[model], args.out / f"drs_quantiles_{model}.png")
        fig_ks(plt, t, model, labels[model], args.out / f"drs_ks_{model}.png")

    # summary: per set and metric, median over replicates of d (as %), share of replicates with the median interval
    # excluding 0, share with a significant KS (BH), median KS p
    lines = ["# Отбор по отношению плотностей: исправляет ли он размер", "",
             f"Реальные: {len(real)} шипиков {len(names)} проверочных нейронов (val минус dev). Повторов: {args.repeats} разбиений "
             f"нейронов пополам × {len(args.seeds) * (len(args.seeds) - 1)} направления зёрен. Подгонка: половина нейронов F + зерно i, "
             "проверка: другая половина E + зерно j. d = медиана набора / медиана реальных − 1 (медиана по повторам); "
             "«интервал ≠ 0» и «КС значим» — доля повторов.", ""]
    for model in args.model:
        inf = pd.DataFrame(infos)
        inf = inf[inf["model"] == model]
        lines += [f"## {labels[model]}", "", f"Принято {inf['kept'].median():.0f} из {inf['n'].iloc[0]} (от {inf['kept'].min()} до {inf['kept'].max()}).", "",
                  "| метрика | все: d | все: КС значим | случайные того же n: d | случайные: КС значим | отбор: d | отбор: интервал ≠ 0 | отбор: КС значим | отбор: медиана q КС (BH) |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        tm = t[t["model"] == model]
        for m in METRICS:
            cells = []
            for name in ("all", "rand", "drs"):
                g = tm[(tm["set"] == name) & (tm["metric"] == m)]
                d = 100 * np.expm1(g["d"].median())
                sig = (g["ks_q"] < 0.05).mean()
                ci = ((g["lo"] > 0) | (g["hi"] < 0)).mean()
                if name == "drs":
                    cells += [f"{d:+.1f} %", f"{ci:.2f}", f"{sig:.2f}", f"{g['ks_q'].median():.2f}"]
                else:
                    cells += [f"{d:+.1f} %", f"{sig:.2f}"]
            lines.append(f"| {RU[m]} | " + " | ".join(cells).replace(".", ",") + " |")
        qm = q[(q["model"] == model)]
        lines += ["", "Отношение квантилей к реальным (медиана по повторам):", "",
                  "| метрика | набор | " + " | ".join(f"q{x:g}" for x in QS) + " |", "| --- | --- |" + " --- |" * len(QS)]
        for m in SIZE:
            for name, lab in (("all", "все"), ("drs", "отбор"), ("real_half", "реальные / реальные")):
                v = qm[(qm["metric"] == m) & (qm["set"] == name)][[f"q{x:g}" for x in QS]].median()
                lines.append(f"| {RU[m]} | {lab} | " + " | ".join(f"{x:.2f}" for x in v).replace(".", ",") + " |")
        lines.append("")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.out / "run_info.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")
    if args.fig_dir:
        import shutil

        args.fig_dir.mkdir(parents=True, exist_ok=True)
        for p in args.out.glob("*.png"):
            shutil.copy2(p, args.fig_dir / p.name)
    print("\n".join(lines))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
