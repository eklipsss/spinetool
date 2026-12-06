"""Geometry of dMRI phantoms without simulation: spine surface-to-volume ratio S/V and spine volume fraction of a dendrite
segment, for real spines, real spines through the generator mesh chain (real_poisson), MoGen A / v3 and classical phantoms
(sphere, cylinder, mushroom fitted per spine, one canonical mushroom). Applied task 3 of
docs/neuron-model/reviews/applied-tasks-review.md. CPU, seconds; reads only tables of an evaluate_generators.py run.

    python scripts/neuron_model/dmri_geometry_check.py --eval-dir <evaluate_generators run> --branches <branches.parquet> --out <folder>

Inputs: ``real_test_morphometrics.parquet`` and ``postprocessed/morphometrics_<model>_seed<s>.parquet`` of the evaluation,
``branches.parquet`` of the branch preprocessing (P-eligible dendrite branches: spine density and trunk radius). Segment model:
volume fraction f = rho E[V] / (rho E[V] + pi r^2), S/V of the segment (2 pi r + rho (E[A] - E[hole])) / (pi r^2 + rho E[V]) at the
median density and radius of the branches. Intervals: bootstrap of branches by neuron and of real spines by neuron (paired between
the populations built on real spines), generated spines i.i.d. All computation in nm, printed in um.
Outputs ``table.csv`` (per population, value [95 % interval]) and ``diffs.csv`` (differences to real and to real_poisson).

``--drs-repeats R`` (R > 0) adds the held-out density-ratio selection of ``drs_size_check.py``: R random splits of the real
neurons into halves F / E, for every split and seed direction (fit seed i, apply seed j) the selector is fitted on the real
spines of F and the generated spines of seed i and applied to seed j; the kept spines, a random subset of seed j of the
same size and the whole seed j are compared with the real spines of E (volume fraction and S/V at the typical branch,
bootstrap of E by neuron, generated i.i.d.). Writes ``drs_replicates.csv`` and ``drs_summary.csv``.
"""
import argparse
from pathlib import Path

import numpy as np, pandas as pd
from scipy.optimize import brentq

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--eval-dir", type=Path, required=True)
ap.add_argument("--branches", type=Path, required=True, help="branches.parquet of the branch preprocessing")
ap.add_argument("--models", nargs="*", default=["real_poisson", "mogen_A", "mogen_v3"])
ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2])
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--drs-repeats", type=int, default=0, help="held-out density-ratio selection: number of neuron splits")
ap.add_argument("--drs-boot", type=int, default=300)
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
EV = str(args.eval_dir) + "/"
OUT = str(args.out) + "/"
B = args.boot
rng = np.random.default_rng(0)
COLS = ["Volume", "Area", "Length", "JunctionArea"]


def clean(d):
    d = d.copy()
    ok = np.ones(len(d), bool)
    for c in COLS:
        ok &= np.isfinite(d[c].to_numpy(float)) & (d[c].to_numpy(float) > 0)
    return d[ok]


# ---------- real spines ----------
METRICS11 = ["OpenAngle", "CVD", "AverageDistance", "LengthVolumeRatio", "LengthAreaRatio", "Length", "JunctionArea",
             "Area", "Volume", "ConvexHullVolume", "ConvexHullRatio"]
real = pd.read_parquet(EV + "real_test_morphometrics.parquet", columns=["spine_key"] + METRICS11)
n0 = len(real)
real = clean(real)
real["neuron"] = real.spine_key.str.split("/").str[1]
print(f"real: {len(real)}/{n0} spines, {real.neuron.nunique()} neurons")

# ---------- phantoms (per real spine) ----------
V = real.Volume.to_numpy(); L = real.Length.to_numpy(); J = real.JunctionArea.to_numpy()

# sphere of equal volume (attached at a point, full surface)
Rs = (3 * V / (4 * np.pi)) ** (1 / 3)
sph_A, sph_hole = 4 * np.pi * Rs ** 2, np.zeros_like(V)
# cylinder of equal volume and length (base open, top disc closed)
rc = np.sqrt(V / (np.pi * L))
cyl_A, cyl_hole = 2 * np.pi * rc * L + np.pi * rc ** 2, np.pi * rc ** 2


# mushroom: neck radius from JunctionArea, head sphere R, total length L, volume V
def mushroom(V, L, rn):
    g = lambda R: np.pi * rn ** 2 * (L - 2 * R) + 4 / 3 * np.pi * R ** 3 - V
    if L - 2 * rn <= 0 or g(rn) > 0:           # too little volume for a head wider than neck
        r = np.sqrt(V / (np.pi * L))
        return "cyl", r, L, 0.0, 2 * np.pi * r * L + np.pi * r ** 2, np.pi * r ** 2
    if g(L / 2) < 0:                            # head alone longer than spine: sphere
        R = (3 * V / (4 * np.pi)) ** (1 / 3)
        return "sph", 0.0, 0.0, R, 4 * np.pi * R ** 2, 0.0
    R = brentq(g, rn, L / 2)
    ln = L - 2 * R
    A = 2 * np.pi * rn * ln + 4 * np.pi * R ** 2 - np.pi * rn ** 2
    return "mush", rn, ln, R, A, np.pi * rn ** 2


rn_all = np.sqrt(J / np.pi)
mres = [mushroom(v, l, r) for v, l, r in zip(V, L, rn_all)]
kind = np.array([m[0] for m in mres])
mush_A = np.array([m[4] for m in mres]); mush_hole = np.array([m[5] for m in mres])
mm = kind == "mush"
fit_rn = np.array([m[1] for m in mres])[mm]; fit_ln = np.array([m[2] for m in mres])[mm]
fit_R = np.array([m[3] for m in mres])[mm]
print("mushroom fit kinds:", pd.Series(kind).value_counts(normalize=True).round(3).to_dict())
can = dict(rn=np.median(fit_rn), ln=np.median(fit_ln), R=np.median(fit_R))
can_V = np.pi * can["rn"] ** 2 * can["ln"] + 4 / 3 * np.pi * can["R"] ** 3
can_A = 2 * np.pi * can["rn"] * can["ln"] + 4 * np.pi * can["R"] ** 2 - np.pi * can["rn"] ** 2
print("canonical mushroom (nm):", {k: round(v, 1) for k, v in can.items()},
      "V um3", can_V * 1e-9, "A um2", can_A * 1e-6, "S/V um-1", can_A / can_V * 1e3)

pops = {}
pops["real"] = pd.DataFrame(dict(V=V, A=real.Area.to_numpy(), hole=J, neuron=real.neuron.to_numpy()))
pops["sphere"] = pd.DataFrame(dict(V=V, A=sph_A, hole=sph_hole, neuron=real.neuron.to_numpy()))
pops["cylinder"] = pd.DataFrame(dict(V=V, A=cyl_A, hole=cyl_hole, neuron=real.neuron.to_numpy()))
pops["mushroom_matched"] = pd.DataFrame(dict(V=V, A=mush_A, hole=mush_hole, neuron=real.neuron.to_numpy()))
pops["mushroom_fixed"] = pd.DataFrame(dict(V=np.full_like(V, can_V), A=np.full_like(V, can_A),
                                           hole=np.full_like(V, np.pi * can["rn"] ** 2),
                                           neuron=real.neuron.to_numpy()))
gen_seeds = {}
for name in args.models:
    parts = []
    for s in args.seeds:
        d = pd.read_parquet(EV + f"postprocessed/morphometrics_{name}_seed{s}.parquet")
        n = len(d)
        d = d[d.mesh_present & d.attachment_found]
        d = clean(d)
        print(f"{name} seed{s}: {len(d)}/{n} usable")
        parts.append(d)
        gen_seeds[(name, s)] = d
    d = pd.concat(parts)
    pops[name] = pd.DataFrame(dict(V=d.Volume.to_numpy(), A=d.Area.to_numpy(), hole=d.JunctionArea.to_numpy(),
                                   neuron=None))

# ---------- branches ----------
br = pd.read_parquet(args.branches,
                     columns=["neuron_id", "compartment", "train_eligible_P", "radius_median_nm",
                              "length_nm", "n_spines_in_range"])
br = br[br.train_eligible_P & br.compartment.isin(["apical", "basal", "uncertain"])]
br = br[(br.length_nm > 0) & (br.radius_median_nm > 0)].copy()
br["rho"] = br.n_spines_in_range / br.length_nm  # spines / nm
print(f"branches: {len(br)} from {br.neuron_id.nunique()} neurons")


def by_groups(df, key):
    g = {k: v for k, v in df.groupby(key)}
    return list(g.values())


br_groups = by_groups(br, "neuron_id")


def branch_typical(groups):
    d = pd.concat(groups)
    return np.median(d.rho.to_numpy()), np.median(d.radius_median_nm.to_numpy())


# statistics of a spine population: median single-spine S/V, IQR, pooled S/V, mean V, mean hole
def spine_stats(d):
    sv = d.A.to_numpy() / d.V.to_numpy()
    return dict(sv_med=np.median(sv), sv_q1=np.quantile(sv, .25), sv_q3=np.quantile(sv, .75),
                sv_pool=d.A.sum() / d.V.sum(), EV=d.V.mean(), EA=d.A.mean(), Ehole=d.hole.mean())


def segment(st, rho, r):
    vt = np.pi * r ** 2
    vs = rho * st["EV"]
    f = vs / (vs + vt)
    sv_with = (2 * np.pi * r + rho * (st["EA"] - st["Ehole"])) / (vt + vs)
    return dict(frac=f, sv_seg=sv_with, sv_bare=2 / r, sv_gain=sv_with / (2 / r) - 1)


def full(st, rho, r):
    o = dict(st); o.update(segment(st, rho, r)); return o


# bootstrap replicates: branches by neuron (shared across populations), real-based pops by neuron
# (same neuron draw shared -> paired), generated iid.
real_neurons = sorted(real.neuron.unique())
idx_by_neuron = {n: np.flatnonzero(real.neuron.to_numpy() == n) for n in real_neurons}
point = {}
rho0, r0 = branch_typical(br_groups)
for k, d in pops.items():
    point[k] = full(spine_stats(d), rho0, r0)
reps = {k: [] for k in pops}
for b in range(B):
    bg = [br_groups[i] for i in rng.integers(0, len(br_groups), len(br_groups))]
    rho, r = branch_typical(bg)
    nsel = rng.choice(len(real_neurons), len(real_neurons))
    ridx = np.concatenate([idx_by_neuron[real_neurons[i]] for i in nsel])
    for k, d in pops.items():
        if d.neuron.iloc[0] is None:
            dd = d.iloc[rng.integers(0, len(d), len(d))]
        else:
            dd = d.iloc[ridx]
        reps[k].append(full(spine_stats(dd), rho, r))
reps = {k: pd.DataFrame(v) for k, v in reps.items()}

conv = dict(sv_med=1e3, sv_q1=1e3, sv_q3=1e3, sv_pool=1e3, EV=1e-9, frac=100, sv_seg=1e3, sv_bare=1e3, sv_gain=100)
rows = []
for k in pops:
    row = dict(pop=k, n=len(pops[k]))
    for m, c in conv.items():
        lo, hi = np.quantile(reps[k][m], [.025, .975])
        row[m] = f"{point[k][m]*c:.3g} [{lo*c:.3g}; {hi*c:.3g}]"
    rows.append(row)
tab = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(f"\ntypical branch: rho {rho0*1e3:.3f} /um, r {r0:.0f} nm")
print(tab.to_string(index=False))

# differences vs real and vs real_poisson (paired replicate-wise)
drows = []
for ref in ["real", "real_poisson"]:
    for k in pops:
        if k == ref: continue
        row = dict(pop=k, ref=ref)
        for m, c in [("sv_med", 1e3), ("sv_pool", 1e3), ("frac", 100), ("sv_seg", 1e3)]:
            dlt = (reps[k][m] - reps[ref][m]) * c
            p = (point[k][m] - point[ref][m]) * c
            rel = 100 * (point[k][m] / point[ref][m] - 1)
            lo, hi = np.quantile(dlt, [.025, .975])
            row[m] = f"{p:+.3g} ({rel:+.0f}%) [{lo:+.3g}; {hi:+.3g}]"
        drows.append(row)
print(pd.DataFrame(drows).to_string(index=False))

# per-branch distribution: each real branch with its own rho and r, population mean volume
fr = {}
for k in pops:
    st = point[k]
    vs = br.rho.to_numpy() * st["EV"]; vt = np.pi * br.radius_median_nm.to_numpy() ** 2
    f = vs / (vs + vt)
    fr[k] = np.quantile(f, [.25, .5, .75]) * 100
print("\nper-branch volume fraction (%) q25/q50/q75:")
for k, v in fr.items(): print(f"  {k:18s} {v.round(2)}")
q = np.quantile(br.rho * 1e3, [.25, .5, .75]); qr = np.quantile(br.radius_median_nm, [.25, .5, .75])
print("branch rho /um q:", q.round(3), " r nm q:", qr.round(0))
tab.to_csv(OUT + "table.csv", index=False); pd.DataFrame(drows).to_csv(OUT + "diffs.csv", index=False)


# ---------- held-out density-ratio selection (DRS) ----------
if args.drs_repeats > 0:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.neuron_model.spine_generation.evaluation.density_ratio import DensityRatioSelector

    def pop_of(d, neuron=None):
        return pd.DataFrame(dict(V=d.Volume.to_numpy(float), A=d.Area.to_numpy(float), hole=d.JunctionArea.to_numpy(float),
                                 neuron=neuron))

    drng = np.random.default_rng(1)
    names = np.array(real_neurons)
    rrows = []
    for r in range(args.drs_repeats):
        half_f = drng.permutation(names)[: len(names) // 2]
        in_f = np.isin(real.neuron.to_numpy(), half_f)
        rf, re_ = real[in_f], real[~in_f]
        e_names = sorted(re_.neuron.unique())
        e_idx = {n: np.flatnonzero(re_.neuron.to_numpy() == n) for n in e_names}
        pe = pop_of(re_, re_.neuron.to_numpy())
        for name in args.models:
            for fs in args.seeds:
                for es in args.seeds:
                    if fs == es or (name, fs) not in gen_seeds:
                        continue
                    sel = DensityRatioSelector(seed=int(drng.integers(1 << 30))).fit(rf, gen_seeds[(name, fs)])
                    g = gen_seeds[(name, es)]
                    keep = sel.accept(g, drng)
                    rand = np.sort(drng.choice(len(g), int(keep.sum()), replace=False))
                    sets = {"all": pop_of(g), "drs": pop_of(g[keep]), "rand": pop_of(g.iloc[rand])}
                    pt_e = full(spine_stats(pe), rho0, r0)
                    bt = {k: [] for k in sets}; bt_e = []
                    for b in range(args.drs_boot):
                        bg = [br_groups[i] for i in drng.integers(0, len(br_groups), len(br_groups))]
                        rho, rr = branch_typical(bg)
                        ridx = np.concatenate([e_idx[e_names[i]] for i in drng.choice(len(e_names), len(e_names))])
                        bt_e.append(full(spine_stats(pe.iloc[ridx]), rho, rr))
                        for k, d in sets.items():
                            bt[k].append(full(spine_stats(d.iloc[drng.integers(0, len(d), len(d))]), rho, rr))
                    bt_e = pd.DataFrame(bt_e)
                    for k, d in sets.items():
                        pt = full(spine_stats(d), rho0, r0)
                        bk = pd.DataFrame(bt[k])
                        row = dict(model=name, repeat=r, fit_seed=fs, eval_seed=es, set=k, n=len(d), n_gen=len(g),
                                   real_frac=pt_e["frac"] * 100, real_sv_med=pt_e["sv_med"] * 1e3)
                        for m, c in [("frac", 100), ("sv_med", 1e3), ("EV", 1e-9)]:
                            dl = (bk[m] - bt_e[m]) * c
                            row[m] = pt[m] * c
                            row[f"d_{m}"] = (pt[m] - pt_e[m]) * c
                            row[f"d_{m}_lo"], row[f"d_{m}_hi"] = np.quantile(dl, [.025, .975])
                        rrows.append(row)
                    print(f"[drs] {name} repeat {r} fit {fs} -> eval {es}: kept {int(keep.sum())} of {len(g)}", flush=True)
    rep = pd.DataFrame(rrows)
    rep.to_csv(OUT + "drs_replicates.csv", index=False)
    summ = []
    for (name, k), g in rep.groupby(["model", "set"], sort=False):
        row = dict(model=name, set=k, n_median=float(g.n.median()), replicates=len(g), real_frac_median=g.real_frac.median())
        for m in ["frac", "sv_med", "EV"]:
            row[f"{m}_median"] = g[m].median()
            row[f"d_{m}_median"] = g[f"d_{m}"].median()
            row[f"d_{m}_lo_median"] = g[f"d_{m}_lo"].median()
            row[f"d_{m}_hi_median"] = g[f"d_{m}_hi"].median()
            row[f"d_{m}_excludes0"] = float(((g[f"d_{m}_lo"] > 0) | (g[f"d_{m}_hi"] < 0)).mean())
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT + "drs_summary.csv", index=False)
    print("\nheld-out DRS (medians over replicates; d = set minus real half E; excludes0 = share of replicates with the 95 % interval off 0):")
    print(summ.round(3).to_string(index=False))
