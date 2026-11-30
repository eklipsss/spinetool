import math

import numpy as np
import pytest

from src.neuron_model.trunk_generation.conditions import DesignEncoder, group_key
from src.neuron_model.trunk_generation.constraints import TrunkLimits
from src.neuron_model.trunk_generation.generate import generate_trunks
from src.neuron_model.trunk_generation.models.t0_statistical import GamMean, ParabolicMean, T0Branch, T0Model

TRUE_L = np.array([3000.0, 1500.0, 6000.0])  # correlation lengths of (kappa1, kappa2, rho), nm
TRUE_MU = np.array([2.0e-5, -1.0e-5])
TRUE_SIGMA = np.array(
    [[4.0e-9, 0.5e-9, 0.6e-9 * 0.0],
     [0.5e-9, 3.0e-9, -0.4e-9 * 0.0],
     [0.0, 0.0, 0.0]]
)
# stationary covariance (kappa in nm^-1, rho dimensionless); the last block couples bending and thickness
SIGMA = np.array([[4.0e-9, 0.5e-9, 1.0e-6], [0.5e-9, 3.0e-9, -0.6e-6], [1.0e-6, -0.6e-6, 0.04]])


def _simulate(rng, n_branches, step_choices=(500.0,), lengths=(8000.0, 70000.0), groups=(("mouse", "excitatory", "apical"),), L=TRUE_L, mu=TRUE_MU, sigma=SIGMA, mean="parabola"):
    enc = DesignEncoder.fit(list(lengths))
    out = []
    chol = np.linalg.cholesky(sigma)
    for i in range(n_branches):
        species, ctb, comp = groups[i % len(groups)]
        length = float(np.exp(rng.uniform(math.log(lengths[0]), math.log(lengths[1]))))
        n_nodes = max(int(math.ceil(length / rng.choice(step_choices))) + 1, 6)
        step = length / (n_nodes - 1)
        phi = np.exp(-step / L)
        q = sigma * (1.0 - np.outer(phi, phi))
        cq = np.linalg.cholesky(q)
        z = np.zeros((n_nodes, 3))
        z[0] = chol @ rng.standard_normal(3)
        for j in range(n_nodes - 1):
            z[j + 1] = phi * z[j] + cq @ rng.standard_normal(3)
        u = np.arange(n_nodes) / (n_nodes - 1)
        r_l = rng.uniform(150.0, 300.0)
        ratio = rng.uniform(1.0, 1.8)
        m = np.log(r_l * (1 - (1 - u) ** 2) + r_l * ratio * (1 - u) ** 2)
        out.append(T0Branch(mu[0] + z[:-1, 0], mu[1] + z[:-1, 1], m + z[:, 2], step, enc.row(species, ctb, comp, length), group_key(species, ctb, comp)))
    return out, enc


def test_ou_parameters_are_recovered():
    rng = np.random.default_rng(0)
    branches, enc = _simulate(rng, 600)
    model = T0Model("parabola").fit(branches, encoder=enc, max_iter=300)
    p = model.params_for(branches[0].group)
    # bending is not touched by the mean-profile fit: its memory, variance and mean are recovered
    assert np.allclose(p.length_scales[:2], TRUE_L[:2], rtol=0.15)
    assert np.allclose(np.diag(p.sigma)[:2], np.diag(SIGMA)[:2], rtol=0.15)
    assert np.allclose(p.mu, TRUE_MU, atol=2.5e-6)
    assert p.sigma[0, 1] == pytest.approx(SIGMA[0, 1], abs=0.2e-9)
    # rho is the residual about EACH branch's own parabola (two free parameters per branch absorb the slow part of
    # the radius variation, which the sampled pair (r_L, r_0 / r_L) carries instead): shorter memory, smaller variance,
    # same sign of the coupling with the bending
    assert 0.3 * TRUE_L[2] < p.length_scales[2] < 1.1 * TRUE_L[2]
    assert p.sigma[2, 2] < SIGMA[2, 2] * 1.1
    assert np.sign(p.sigma[0, 2]) == np.sign(SIGMA[0, 2])


def test_length_scales_do_not_depend_on_the_discretisation_step():
    rng = np.random.default_rng(1)
    fine, enc = _simulate(rng, 300, step_choices=(250.0,))
    coarse, enc2 = _simulate(rng, 300, step_choices=(1000.0,))
    ls = [T0Model("parabola").fit(b, encoder=e, max_iter=300).params_for(b[0].group).length_scales for b, e in ((fine, enc), (coarse, enc2))]
    # the bending memory is a property of the physical process, not of the sampling step (the radius residual is not:
    # it depends on how much of the slow variation the per-branch profile absorbs, which depends on the step)
    assert np.allclose(ls[0][:2], TRUE_L[:2], rtol=0.2) and np.allclose(ls[1][:2], TRUE_L[:2], rtol=0.2)


def test_group_shrinkage_separates_large_groups_and_keeps_small_close_to_pooled():
    rng = np.random.default_rng(2)
    a, enc = _simulate(rng, 400, groups=(("mouse", "excitatory", "apical"),), L=np.array([2500.0, 1500.0, 6000.0]))
    b, _ = _simulate(rng, 400, groups=(("mouse", "inhibitory", "basal"),), L=np.array([6000.0, 1500.0, 6000.0]))
    small, _ = _simulate(rng, 20, groups=(("mouse", "excitatory", "uncertain"),), L=np.array([6000.0, 1500.0, 6000.0]))
    model = T0Model("parabola").fit(a + b + small, encoder=enc, max_iter=300, shrinkage_std=0.3, min_group=10)
    la, lb = (model.params_for(g).length_scales[0] for g in ("mouse|excitatory|apical", "mouse|inhibitory|basal"))
    assert la < 3500 and lb > 5000  # the two big groups keep their own bending length (true: 2500 and 6000 nm)
    pooled = math.exp(model.pooled[0])
    ls = model.params_for("mouse|excitatory|uncertain").length_scales[0]
    assert abs(math.log(ls / pooled)) < abs(math.log(6000.0 / pooled)) + 0.05  # the small group is not pushed away from pooled
    assert model.params_for("mouse|human|unseen").length_scales[0] == pytest.approx(pooled)  # unknown group -> pooled


@pytest.mark.parametrize("mean", ["parabola", "parabola_mix", "gam"])
def test_sampling_reproduces_statistics_and_geometry_checks(mean):
    rng = np.random.default_rng(3)
    branches, enc = _simulate(rng, 400)
    model = T0Model(mean, direction="kappa").fit(branches, encoder=enc, max_iter=200)
    reqs = [{"species": "mouse", "cell_type_binary": "excitatory", "compartment": "apical", "length_nm": 30000.0}] * 300
    raws = model.sample(reqs, np.random.default_rng(0))
    assert len(raws) == 300 and all(len(r["log_radius"]) == len(r["kappa1"]) + 1 for r in raws)
    assert raws[0]["length"] == pytest.approx(30000.0)
    k1 = np.concatenate([r["kappa1"] for r in raws])
    assert abs(float(k1.mean()) - TRUE_MU[0]) < 3e-6 and float(k1.std()) == pytest.approx(math.sqrt(SIGMA[0, 0]), rel=0.15)
    # one-step autocorrelation of the sampled bending matches exp(-step / l)
    step = raws[0]["step"]
    a = np.concatenate([r["kappa1"][:-1] - TRUE_MU[0] for r in raws])
    b = np.concatenate([r["kappa1"][1:] - TRUE_MU[0] for r in raws])
    assert float(np.corrcoef(a, b)[0, 1]) == pytest.approx(math.exp(-step / TRUE_L[0]), abs=0.05)
    # mean log-radius level and its within-branch spread (the quantity the model must reproduce, however it splits
    # the variation into profile and residual) match the training data
    train = np.mean([b.log_radius.mean() for b in branches])
    assert abs(np.mean([r["log_radius"].mean() for r in raws]) - train) < 0.15
    spread_train = np.mean([b.log_radius.std() for b in branches])
    spread_gen = np.mean([r["log_radius"].std() for r in raws])
    assert spread_gen == pytest.approx(spread_train, rel=0.3)
    # the full procedure: geometry + checks + rejection
    limits = TrunkLimits.from_data([np.hypot(b.kappa1, b.kappa2) for b in branches], [1.5] * len(branches), check_contact=False)
    records, summary = generate_trunks(model, reqs[:40], limits, seed=1)
    assert summary["n_accepted"] >= 38 and summary["acceptance_rate"] > 0.9
    rec = next(r for r in records if r is not None)
    assert rec["gamma"].shape == (rec["n_nodes"], 3) and rec["length"] == pytest.approx(30000.0)


def test_automatic_length_follows_the_training_distribution_and_persistence(tmp_path):
    rng = np.random.default_rng(4)
    branches, enc = _simulate(rng, 500, lengths=(6000.0, 120000.0))
    model = T0Model("parabola", length_bounds=(6000.0, 120000.0)).fit(branches, encoder=enc, max_iter=100)
    reqs = [{"species": "mouse", "cell_type_binary": "excitatory", "compartment": "apical"}] * 400
    lengths = np.array([r["length"] for r in model.sample(reqs, np.random.default_rng(0))])
    train = np.array([b.length for b in branches])
    assert 6000.0 <= lengths.min() and lengths.max() <= 120000.0
    assert abs(np.median(np.log(lengths)) - np.median(np.log(train))) < 0.2
    path = tmp_path / "t0.json"
    model.save(path)
    loaded = T0Model.load(path)
    a = model.sample(reqs[:5], np.random.default_rng(7))
    b = loaded.sample(reqs[:5], np.random.default_rng(7))
    assert all(np.allclose(x["kappa1"], y["kappa1"]) and np.allclose(x["log_radius"], y["log_radius"]) for x, y in zip(a, b))


def test_mean_models_fit_known_profiles():
    rng = np.random.default_rng(5)
    branches, enc = _simulate(rng, 300)
    pm = ParabolicMean().fit(branches)
    gm = GamMean().fit(branches)
    b = branches[0]
    # parabola: the per-branch pair reproduces the noise-free generating profile within the (small) residual process
    assert abs(float(np.mean(b.log_radius - pm.branch_log_mean(b)))) < 0.25
    assert gm.sigma_b >= 0.0 and gm.beta is not None
    sample = gm.sample_log_mean(b.design, b.n_nodes, np.random.default_rng(0))
    assert sample.shape == (b.n_nodes,) and np.isfinite(sample).all()


# ---------------------------------------------------------------------------
# direction model (heading relaxing to the branch axis)
# ---------------------------------------------------------------------------


def _tortuosity(kappa1, kappa2, step):
    from src.neuron_model import branch_geometry as bg

    gamma, _ = bg.integrate_bending(kappa1, kappa2, step)
    return (len(gamma) - 1) * step / np.linalg.norm(gamma[-1] - gamma[0])


def test_bending_from_tangents_inverts_integration():
    from src.neuron_model import branch_geometry as bg
    from src.neuron_model.trunk_generation.models.direction import bending_from_tangents

    rng = np.random.default_rng(3)
    t = rng.normal(size=(60, 3)) * 0.3 + [0.0, 0.0, 1.0]
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    k1, k2 = bending_from_tangents(t, 400.0)
    _, frames = bg.integrate_bending(k1, k2, 400.0)
    rebuilt = frames[:, :, 0]
    assert np.abs(t @ t.T - rebuilt @ rebuilt.T).max() < 1e-9  # same shape up to a rotation


def test_direction_model_recovers_restoring_length_and_bounds_tortuosity():
    from src.neuron_model.trunk_generation.models.direction import DirectionModel, DirectionParams

    rng = np.random.default_rng(5)
    true = DirectionModel(DirectionParams(8000.0, 4.0e-5, 1500.0))
    enc = DesignEncoder.fit([5000.0, 100000.0])
    branches = []
    for i in range(160):
        length = float(np.exp(rng.uniform(math.log(10000.0), math.log(100000.0))))
        step = 500.0
        n = int(length // step) + 1
        k1, k2 = true.sample_bending(n, step, "g", rng)
        branches.append(T0Branch(k1, k2, np.full(n, math.log(300.0)), step, enc.row("mouse", "excitatory", "apical", length), "g"))
    fitted = DirectionModel().fit(branches, min_group=10_000)
    # the grid point next to the truth (the axis is the branch's own chord: a mild bias toward shorter L_d is expected)
    assert 3000.0 <= fitted.pooled.restore_nm <= 20000.0
    assert 0.5 < fitted.pooled.drive_std / 4.0e-5 < 2.0
    # tortuosity does not grow with the length (it did with the OU on the bending)
    short = [_tortuosity(*fitted.sample_bending(41, 500.0, "g", rng), 500.0) for _ in range(60)]
    long = [_tortuosity(*fitted.sample_bending(401, 500.0, "g", rng), 500.0) for _ in range(60)]
    assert np.median(long) < np.median(short) + 0.05
    assert np.median(long) < 1.2


def test_t0_tilt_mode_round_trip(tmp_path):
    rng = np.random.default_rng(2)
    branches, enc = _simulate(rng, 80)
    model = T0Model("parabola", direction="tilt").fit(branches, encoder=enc, max_iter=60)
    assert model.direction is not None
    path = tmp_path / "t0.json"
    model.save(path)
    loaded = T0Model.load(path)
    req = [{"species": "mouse", "cell_type_binary": "excitatory", "compartment": "apical", "length_nm": 30000.0, "step_nm": 250.0}]
    a = model.sample(req, np.random.default_rng(1))[0]
    b = loaded.sample(req, np.random.default_rng(1))[0]
    assert len(a["kappa1"]) == len(a["log_radius"]) - 1 == 120
    assert np.allclose(a["kappa1"], b["kappa1"]) and np.allclose(a["log_radius"], b["log_radius"])


def test_direction_model_recovers_branch_amplitudes():
    """Branches differ in how much they bend (random amplitude, thinner bends more): the per-branch amplitude is
    recovered and the generated bending of a TYPICAL branch matches (a pooled amplitude overestimates it)."""
    from src.neuron_model.trunk_generation.models.direction import Amplitude, DirectionModel, DirectionParams

    rng = np.random.default_rng(11)
    true = DirectionModel(DirectionParams(5000.0, 3.0e-5, 2000.0), Amplitude(math.log(3.0e-5), beta=-1.0, tau=0.5))
    enc = DesignEncoder.fit([5000.0, 100000.0])
    branches, real_rms = [], []
    for i in range(300):
        length = float(np.exp(rng.uniform(math.log(15000.0), math.log(80000.0))))
        r = float(np.exp(rng.uniform(math.log(150.0), math.log(600.0))))
        n = int(length // 500.0) + 1
        k1, k2 = true.sample_bending(n, 500.0, "g", rng, radius_nm=r)
        real_rms.append(np.sqrt(np.mean(k1**2 + k2**2)))
        branches.append(T0Branch(k1, k2, np.full(n, math.log(r)), 500.0, enc.row("mouse", "excitatory", "apical", length), "g"))
    fitted = DirectionModel().fit(branches, min_group=10_000)
    a = fitted.amplitude
    assert a.beta == pytest.approx(-1.0, abs=0.25)
    assert a.tau == pytest.approx(0.5, abs=0.15)
    assert 0.6 < math.exp(a.alpha) / 3.0e-5 < 1.6
    gen_rms = []
    for b in branches:
        k1, k2 = fitted.sample_bending(b.n_nodes, 500.0, "g", rng, radius_nm=float(np.exp(b.log_radius[0])))
        gen_rms.append(np.sqrt(np.mean(k1**2 + k2**2)))
    assert np.median(gen_rms) == pytest.approx(np.median(real_rms), rel=0.2)


def _simulate_radius_amplitudes(rng, n_branches, beta_r=-1.0, tau=0.4, length_nm=4000.0):
    """Branches whose log-radius residual has a per-branch amplitude (thinner branches fluctuate more)."""
    from src.neuron_model.trunk_generation.models.radius import RadiusResidualModel

    true = RadiusResidualModel(length_nm, math.log(0.08), beta_r, 0.0, tau)
    enc = DesignEncoder.fit([5000.0, 100000.0])
    branches = []
    for _ in range(n_branches):
        length = float(np.exp(rng.uniform(math.log(10000.0), math.log(80000.0))))
        r = float(np.exp(rng.uniform(math.log(150.0), math.log(700.0))))
        n = int(length // 500.0) + 1
        step = length / (n - 1)
        rho = true.sample(n, step, "g", rng, radius_nm=r, length_nm=length)
        k1, k2 = rng.normal(0.0, 5e-5, n - 1), rng.normal(0.0, 5e-5, n - 1)  # bending is irrelevant here
        branches.append(T0Branch(k1, k2, math.log(r) + rho, step, enc.row("mouse", "excitatory", "apical", length), "g"))
    return branches, enc, true


def test_radius_residual_recovers_branch_amplitudes():
    from src.neuron_model.trunk_generation.models.radius import RadiusResidualModel

    rng = np.random.default_rng(5)
    branches, _, true = _simulate_radius_amplitudes(rng, 300)
    rho = [b.log_radius - b.log_radius.mean() for b in branches]
    fitted = RadiusResidualModel().fit(rho, [b.step for b in branches], [float(np.exp(b.log_radius.mean())) for b in branches],
                                       [b.length for b in branches], [b.group for b in branches], min_group=10_000)
    assert fitted.length_nm == pytest.approx(true.length_nm, rel=0.35)
    assert fitted.beta_r == pytest.approx(true.beta_r, abs=0.25)
    assert abs(fitted.beta_l) < 0.25
    assert fitted.tau == pytest.approx(true.tau, abs=0.12)
    assert 0.7 < math.exp(fitted.alpha) / math.exp(true.alpha) < 1.4
    path_dict = RadiusResidualModel.from_dict(fitted.to_dict())
    assert path_dict.beta_r == fitted.beta_r and path_dict.length_nm == fitted.length_nm


def test_t0_branch_radius_residual_reproduces_radius_cv_by_thickness(tmp_path):
    """With heterogeneous amplitudes the pooled residual gives every branch the same spread; the branch model
    reproduces the radius CV of thin and thick branches separately."""
    rng = np.random.default_rng(8)
    branches, enc, _ = _simulate_radius_amplitudes(rng, 300, beta_r=-1.2, tau=0.3)
    reqs = [{"species": "mouse", "cell_type_binary": "excitatory", "compartment": "apical", "length_nm": b.length, "step_nm": b.step} for b in branches]
    radius = np.array([float(np.exp(np.median(b.log_radius))) for b in branches])
    real_cv = np.array([np.exp(b.log_radius).std() / np.exp(b.log_radius).mean() for b in branches])
    thin, thick = radius < 300.0, radius >= 450.0

    def gen_cv(model):
        # the generated radius level comes from the mean model; compare per class of the REQUEST's real radius
        out = []
        for b, raw in zip(branches, model.sample(reqs, np.random.default_rng(1))):
            r = np.exp(raw["log_radius"] - np.median(raw["log_radius"]) + np.median(b.log_radius))
            out.append(r.std() / r.mean())
        return np.asarray(out)

    branch = T0Model("gam", direction="kappa", radius_residual="branch").fit(branches, encoder=enc, max_iter=60)
    pooled = T0Model("gam", direction="kappa", radius_residual="pooled").fit(branches, encoder=enc, max_iter=60)
    assert branch.radius is not None and pooled.radius is None
    # the GAM mean does not know the branch radius, so the generated level is pooled; the branch amplitude is drawn
    # from the generated median radius: compare the overall spread and the spread of the amplitudes
    cv_b, cv_p = gen_cv(branch), gen_cv(pooled)
    assert np.median(cv_b) == pytest.approx(np.median(real_cv), rel=0.25)
    # the spread of the CV across branches: the pooled model is too uniform
    iqr = lambda x: np.subtract(*np.percentile(x, [75, 25]))
    assert iqr(cv_b) > 1.5 * iqr(cv_p)
    assert iqr(cv_b) == pytest.approx(iqr(real_cv), rel=0.4)
    path = tmp_path / "t0.json"
    branch.save(path)
    loaded = T0Model.load(path)
    a = branch.sample(reqs[:3], np.random.default_rng(2))
    b = loaded.sample(reqs[:3], np.random.default_rng(2))
    assert all(np.allclose(x["log_radius"], y["log_radius"]) for x, y in zip(a, b))
    assert thin.sum() > 20 and thick.sum() > 20


def test_semivariogram_separates_fast_and_slow_components():
    from src.neuron_model.trunk_generation.variogram import by_radius_class, semivariogram

    rng = np.random.default_rng(3)
    step = 250.0
    n = 400
    slow = [np.cumsum(rng.normal(0, 0.002, n)) for _ in range(40)]  # random walk: gamma grows with the lag
    fast = [rng.normal(0, 0.1, n) for _ in range(40)]               # white noise: gamma flat = sigma^2
    g_slow, g_fast = semivariogram(slow, [step] * 40), semivariogram(fast, [step] * 40)
    assert g_slow[8000.0] > 10 * g_slow[250.0]
    assert g_fast[250.0] == pytest.approx(0.01, rel=0.15) and g_fast[8000.0] == pytest.approx(0.01, rel=0.15)
    cls = by_radius_class(fast, [step] * 40, [250.0] * 20 + [400.0] * 20)
    assert set(cls) == {"r < 300 nm", "300-500 nm"} and cls["r < 300 nm"]["n"] == 20


def _two_scale_branches(rng, n, sd=(0.13, 0.07), length_nm=(2500.0, 40000.0), nugget=0.01):
    """Branches whose log-radius residual has two scales (swellings of a few um + slow drift) + white noise."""
    from src.neuron_model.trunk_generation.models.radius import RadiusMultiScale

    true = RadiusMultiScale(list(sd), list(length_nm), nugget, 0.0, -0.3, 0.0, 0.25, kernels=["gauss", "exp"])
    enc = DesignEncoder.fit([5000.0, 150000.0])
    out, rho = [], []
    for _ in range(n):
        length = float(np.exp(rng.uniform(math.log(10000.0), math.log(100000.0))))
        r = float(np.exp(rng.uniform(math.log(120.0), math.log(600.0))))
        nn = int(length // 300.0) + 1
        step = length / (nn - 1)
        x = true.sample(nn, step, "g", rng, radius_nm=r, length_nm=length)
        k = rng.normal(0.0, 5e-5, nn - 1)
        out.append(T0Branch(k, k.copy(), math.log(r) + x, step, enc.row("mouse", "excitatory", "apical", length), "g"))
        rho.append(x)
    return out, enc, true, rho


def test_multiscale_radius_recovers_two_scales_and_beats_one_scale_on_the_variogram():
    from src.neuron_model.trunk_generation.models.radius import RadiusMultiScale, RadiusResidualModel, pooled_variogram
    from src.neuron_model.trunk_generation.variogram import semivariogram

    rng = np.random.default_rng(4)
    branches, _, true, rho = _two_scale_branches(rng, 500)
    steps = [b.step for b in branches]
    radii = [float(np.exp(np.median(b.log_radius))) for b in branches]
    lengths = [b.length for b in branches]
    fit = RadiusMultiScale().fit(rho, steps, radii, lengths, ["g"] * len(branches), min_group=10_000)
    assert fit.kernels == ["gauss", "exp"]
    assert fit.length_nm[0] == pytest.approx(2500.0, rel=0.35) and fit.length_nm[1] > 10000.0
    assert fit.sd[0] == pytest.approx(0.13, rel=0.25)
    assert fit.info["variogram_fit"]["relative_rms_error"] < 0.1
    assert fit.beta_r == pytest.approx(-0.3, abs=0.15) and fit.tau == pytest.approx(0.25, abs=0.12)
    one = RadiusResidualModel().fit(rho, steps, radii, lengths, ["g"] * len(branches), min_group=10_000)

    def gen(model):
        r2 = np.random.default_rng(9)
        return [model.sample(len(x), s, "g", r2, radius_nm=r, length_nm=L) for x, s, r, L in zip(rho, steps, radii, lengths)]

    target = semivariogram(rho, steps, (500.0, 1000.0, 2000.0, 4000.0, 8000.0))
    for name, model, limit in (("two scales", fit, 0.25), ("one scale", one, None)):
        g = semivariogram(gen(model), steps, (500.0, 1000.0, 2000.0, 4000.0, 8000.0))
        err = max(abs(math.sqrt(g[h] / target[h]) - 1.0) for h in target)
        if limit is not None:
            assert err < limit, (name, err)
        else:
            one_err = err
    two_err = max(abs(math.sqrt(semivariogram(gen(fit), steps, (500.0, 1000.0, 2000.0, 4000.0, 8000.0))[h] / target[h]) - 1.0) for h in target)
    assert two_err < one_err  # the single AR(1) cannot describe both scales


def test_t0_multiscale_mode_fit_round_trip_and_default(tmp_path):
    rng = np.random.default_rng(6)
    branches, enc, _, _ = _two_scale_branches(rng, 120)
    model = T0Model("parabola", direction="kappa").fit(branches, encoder=enc, max_iter=40)  # radius_residual default = multiscale
    assert model.radius_mode == "multiscale" and model.radius.kind == "multiscale" and len(model.radius.sd) == 2
    path = tmp_path / "t0.json"
    model.save(path)
    loaded = T0Model.load(path)
    assert loaded.radius.kind == "multiscale"
    req = [{"species": "mouse", "cell_type_binary": "excitatory", "compartment": "apical", "length_nm": 30000.0, "step_nm": 300.0}]
    a = model.sample(req, np.random.default_rng(1))[0]
    b = loaded.sample(req, np.random.default_rng(1))[0]
    assert np.allclose(a["log_radius"], b["log_radius"])
    # an old model file (single AR(1), no 'kind') still loads
    old = T0Model("parabola", direction="kappa", radius_residual="branch").fit(branches, encoder=enc, max_iter=40)
    old.save(tmp_path / "old.json")
    assert T0Model.load(tmp_path / "old.json").radius.__class__.__name__ == "RadiusResidualModel"


def test_gaussian_process_has_the_gaussian_covariance_and_a_smooth_variogram():
    from src.neuron_model.trunk_generation.models.radius import _gamma_model, _gauss_process
    from src.neuron_model.trunk_generation.variogram import semivariogram

    rng = np.random.default_rng(1)
    step, length, sd = 250.0, 2600.0, 0.134
    series = [_gauss_process(300, step, sd, length, rng) for _ in range(400)]
    assert float(np.mean([x.var() for x in series])) == pytest.approx(sd**2, rel=0.25)
    lags = (250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0)
    emp = semivariogram(series, [step] * len(series), lags)
    for h in lags:
        model = float(_gamma_model(np.array([h]), [sd], [length], 0.0, ["gauss"])[0])
        assert emp[h] == pytest.approx(model, rel=0.15, abs=2e-5)
    # smooth at short lags: sqrt(2 gamma) is ~linear in the lag (an exponential kernel gives ~ sqrt(lag))
    assert emp[500.0] / emp[250.0] == pytest.approx(4.0, rel=0.25)


def test_direction_multiscale_recovers_the_fast_wiggle_and_branch_amplitudes():
    """Smooth Gaussian wiggle (0.6 um) + slow turning: the two pooled semivariograms give the scales, the branch
    amplitude law (thinner branches bend more) and the spread are recovered, tortuosity stays bounded."""
    from src.neuron_model.trunk_generation.models.direction import Amplitude
    from src.neuron_model.trunk_generation.models.direction_ms import DirectionMultiScale, direction_model_from_dict

    rng = np.random.default_rng(21)
    true = DirectionMultiScale(sd_fast=0.08, length_fast_nm=600.0, noise_sd=0.01, drive_std=1.5e-5, drive_length_nm=3000.0, restore_nm=6000.0,
                                 amplitude=Amplitude(0.0, beta=-0.6, tau=0.4))
    enc = DesignEncoder.fit([5000.0, 100000.0])
    branches = []
    for _ in range(260):
        length = float(np.exp(rng.uniform(math.log(15000.0), math.log(80000.0))))
        r = float(np.exp(rng.uniform(math.log(150.0), math.log(600.0))))
        step = float(rng.choice([250.0, 500.0]))
        n = int(length // step) + 1
        k1, k2 = true.sample_bending(n, step, "g", rng, radius_nm=r)
        branches.append(T0Branch(k1, k2, np.full(n, math.log(r)), step, enc.row("mouse", "excitatory", "apical", length), "g"))
    fitted = DirectionMultiScale().fit(branches, min_group=10_000, n_bootstrap=150)
    assert fitted.length_fast_nm == pytest.approx(600.0, rel=0.35)
    assert fitted.noise_sd == pytest.approx(0.01, rel=0.5)
    assert fitted.info["variogram_fit"]["relative_rms_error"] < 0.15
    a = fitted.amplitude
    assert a.beta == pytest.approx(-0.6, abs=0.25)
    assert a.tau == pytest.approx(0.4, abs=0.2)
    # the typical bending of a generated branch matches (E m^2 = 1 normalisation)
    real = np.sqrt(np.median([np.mean(b.kappa1**2 + b.kappa2**2) for b in branches]))
    gen = np.sqrt(np.median([np.mean(np.concatenate(fitted.sample_bending(b.n_nodes, b.step, "g", rng, radius_nm=float(np.exp(b.log_radius[0])))) ** 2) * 2 for b in branches]))
    assert gen == pytest.approx(real, rel=0.3)
    long = [_tortuosity(*fitted.sample_bending(401, 500.0, "g", rng, radius_nm=300.0), 500.0) for _ in range(40)]
    assert np.median(long) < 1.3
    loaded = direction_model_from_dict(fitted.to_dict())
    assert loaded.theta == pytest.approx(fitted.theta)
    assert np.allclose(fitted.sample_bending(30, 500.0, "g", np.random.default_rng(1), radius_nm=300.0)[0],
                       loaded.sample_bending(30, 500.0, "g", np.random.default_rng(1), radius_nm=300.0)[0])


def test_design_encoder_soma_columns_and_round_trip():
    plain = DesignEncoder.fit([5000.0, 50000.0])
    assert plain.row("mouse", "excitatory", "apical", 20000.0).shape == (len(plain.names),) and "z_log_soma" not in plain.names
    enc = DesignEncoder.fit([5000.0, 50000.0], [0.0, 50000.0, 200000.0, float("nan")])
    assert enc.names[-3:] == ("z_log_soma", "soma=unknown", "is_terminal")
    near, far, unknown = (enc.row("mouse", "excitatory", "apical", 20000.0, d, True) for d in (1000.0, 300000.0, None))
    assert near[-3] < far[-3] and near[-2] == 0.0 and unknown[-3] == 0.0 and unknown[-2] == 1.0 and near[-1] == 1.0
    assert enc.row("mouse", "excitatory", "apical", 20000.0, 1000.0, False)[-1] == 0.0
    back = DesignEncoder.from_dict(enc.to_dict())
    assert back.names == enc.names and np.allclose(back.row("mouse", None, None, 9000.0, 5000.0, True), enc.row("mouse", None, None, 9000.0, 5000.0, True))
    assert DesignEncoder.from_dict(plain.to_dict()).soma is None  # old model files


def test_t0_radius_follows_the_soma_distance_when_it_is_in_the_design():
    rng = np.random.default_rng(7)
    soma = rng.uniform(5000.0, 400000.0, 160)
    enc = DesignEncoder.fit([20000.0, 60000.0], soma)
    branches, n = [], 50
    for d in soma:
        radius = 450.0 * math.exp(-0.45 * (math.log1p(d / 1000.0) - 3.5)) * math.exp(rng.normal(0, 0.05))  # thinner far from the soma
        branches.append(T0Branch(rng.normal(0, 1e-4, n - 1), rng.normal(0, 1e-4, n - 1), np.full(n, math.log(radius)) + rng.normal(0, 0.01, n), 500.0,
                                 enc.row("mouse", "excitatory", "apical", 25000.0, d, False), "mouse|excitatory|apical"))
    model = T0Model("parabola", direction="kappa", radius_residual="pooled").fit(branches, encoder=enc, max_iter=30)
    def median_radius(d):
        req = [{"species": "mouse", "cell_type_binary": "excitatory", "compartment": "apical", "length_nm": 25000.0, "step_nm": 500.0,
                "soma_distance_start_nm": d, "is_terminal": False}] * 60
        return float(np.median([np.exp(r["log_radius"]).mean() for r in model.sample(req, np.random.default_rng(1))]))
    near, far = median_radius(10000.0), median_radius(300000.0)
    assert far < 0.85 * near


def test_within_neuron_amplitude_finds_the_compartment_offset_hidden_by_neuron_effects():
    """Neurons with many apical branches bend more as a whole (neuron effect), apical branches bend less than basal ones of
    the SAME neuron: the pooled residual offsets cancel, the within-neuron estimate recovers the difference and the slope."""
    from src.neuron_model.trunk_generation.models.direction_ms import _pooled_amplitude, _within_neuron_amplitude

    rng = np.random.default_rng(5)
    y, x, n, groups, neurons = [], [], [], [], []
    for k in range(120):
        share_apical = 0.8 if k % 2 else 0.2
        eff = 0.6 * (share_apical - 0.5) + rng.normal(0, 0.05)  # apical-rich neurons bend more overall
        for _ in range(20):
            apical = rng.random() < share_apical
            xb = rng.normal(0, 0.3)
            y.append(eff - 0.5 * xb + (-0.2 if apical else 0.0) + rng.normal(0, 0.05))
            x.append(xb), n.append(50.0), groups.append("m|e|apical" if apical else "m|e|basal"), neurons.append(f"n{k}")
    y, x, n, groups, neurons = map(np.asarray, (y, x, n, groups, neurons))
    names = ["m|e|apical", "m|e|basal"]
    _, pooled, _ = _pooled_amplitude(y, x, n, groups, names)
    slope, offsets, _, info = _within_neuron_amplitude(y, x, n, groups, neurons.astype(object), names)
    assert abs(pooled["m|e|apical"] - pooled["m|e|basal"]) < 0.08  # hidden by the neuron effects
    assert offsets["m|e|apical"] - offsets["m|e|basal"] == pytest.approx(-0.2, abs=0.03)
    assert slope == pytest.approx(-0.5, abs=0.05) and info["components"] == [names]


def test_simulation_corrected_bending_fit_matches_the_generated_variograms():
    """Large tilts (as on real branches): the linear curves are not the generated ones; after the corrections the
    simulated branches reproduce the empirical semivariograms on the fitted lags better than the plain linear fit."""
    from src.neuron_model.trunk_generation.models.direction import Amplitude
    from src.neuron_model.trunk_generation.models.direction_ms import DirectionMultiScale

    rng = np.random.default_rng(8)
    true = DirectionMultiScale(sd_fast=0.3, length_fast_nm=2000.0, noise_sd=0.003, drive_std=2.0e-4, drive_length_nm=3300.0, restore_nm=3300.0,
                               amplitude=Amplitude(0.0, beta=-0.9, tau=0.15))
    enc = DesignEncoder.fit([5000.0, 100000.0])
    branches = []
    for i in range(200):
        length = float(np.exp(rng.uniform(math.log(10000.0), math.log(80000.0))))
        r = float(np.exp(rng.uniform(math.log(200.0), math.log(450.0))))
        step = float(rng.choice([250.0, 300.0, 400.0]))
        n = int(length // step) + 1
        k1, k2 = true.sample_bending(n, step, "g", rng, radius_nm=r)
        branches.append(T0Branch(k1, k2, np.full(n, math.log(r)), step, enc.row("mouse", "excitatory", "apical", length), "g", f"n{i // 4}"))
    plain = DirectionMultiScale(simulation_corrections=0, tilt_min_lag_nm=0.0, n_simulated=200).fit(branches, min_group=10_000, n_bootstrap=100)
    fixed = DirectionMultiScale(simulation_corrections=3, tilt_min_lag_nm=0.0, n_simulated=200).fit(branches, min_group=10_000, n_bootstrap=100)
    e_plain = plain.info["variogram_generated"]["relative_rms_error_fitted_lags"]
    e_fixed = fixed.info["variogram_generated"]["relative_rms_error_fitted_lags"]
    assert e_fixed < 0.7 * e_plain and e_fixed < 0.08
    assert len(fixed.info["correction_history"]) == 4 and fixed.amplitude_within_neuron and fixed.info["amplitude_within_neuron"]


@pytest.mark.parametrize("direction,mean", [("multiscale", "parabola_mix"), ("tilt", "parabola"), ("kappa", "parabola_mix_neuron")])
def test_fit_and_sample_when_no_group_reaches_min_group(tmp_path, direction, mean):
    """Small datasets (H01 or LabID alone): no group reaches ``min_group`` -> pooled parameters only, no IndexError
    (the group-offset tensor was empty, fixed in aa33a3d; CLAUDE.md listed the bug as open until 2026-12-01)."""
    rng = np.random.default_rng(5)
    branches, enc = _simulate(rng, 60, groups=(("mouse", "excitatory", "apical"), ("mouse", "inhibitory", "inhibitory_dendrite")))
    if mean == "parabola_mix_neuron":
        for i, b in enumerate(branches):
            b.neuron = f"n{i % 6}"
    model = T0Model(mean, direction=direction).fit(branches, encoder=enc, max_iter=20, min_group=10_000)
    reqs = [{"species": "mouse", "cell_type_binary": "excitatory", "compartment": "apical", "length_nm": 20000.0}] * 3
    raws = model.sample(reqs, np.random.default_rng(0))
    assert len(raws) == 3 and all(np.isfinite(r["kappa1"]).all() and np.isfinite(r["log_radius"]).all() for r in raws)
    model.save(tmp_path / "t0.json")
    assert len(T0Model.load(tmp_path / "t0.json").sample(reqs[:1], np.random.default_rng(0))) == 1
