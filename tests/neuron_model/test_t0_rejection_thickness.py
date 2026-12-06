"""Rejection in T0 generation without the thickness bias: radius classes of the kappa threshold and a thickness
profile kept across the attempts of a request (generate_trunks(keep_thickness_attempts=k))."""

import math

import numpy as np

from src.neuron_model.trunk_generation.constraints import TrunkLimits, check_trunk
from src.neuron_model.trunk_generation.generate import generate_trunks
from src.neuron_model.trunk_generation.representation import geometry_from_features

from test_t0 import _simulate
from src.neuron_model.trunk_generation.models.t0_statistical import T0Model


def _kappa_and_radii(rng, n, radius_nm, amplitude):
    kappa = [np.abs(rng.normal(0.0, amplitude, 60)) for _ in range(n)]
    radii = [np.full(61, radius_nm) * np.exp(rng.normal(0.0, 0.05, 61)) for _ in range(n)]
    return kappa, radii


def test_old_limits_load_and_use_the_pooled_threshold():
    old = {"radius_min_nm": 80.0, "radius_max_nm": 1500.0, "c_r_kappa": 0.5, "kappa_max": 1e-3, "tortuosity_max": 1.5, "check_contact": True}
    lim = TrunkLimits(**old)
    assert lim.kappa_max_by_radius is None
    assert lim.kappa_threshold(100.0) == lim.kappa_threshold(900.0) == 1e-3


def test_radius_classes_relax_only_the_thin_branches():
    rng = np.random.default_rng(0)
    k_thin, r_thin = _kappa_and_radii(rng, 300, 150.0, 2e-3)  # thin branches bend more
    k_thick, r_thick = _kappa_and_radii(rng, 900, 500.0, 5e-4)
    kappa, radii = k_thin + k_thick, r_thin + r_thick
    tort = [1.05] * len(kappa)
    pooled = TrunkLimits.from_data(kappa, tort)
    by_r = TrunkLimits.from_data(kappa, tort, radii=radii, radius_edges_nm=[300.0])
    assert by_r.kappa_max == pooled.kappa_max
    thin_limit, thick_limit = by_r.kappa_threshold(150.0), by_r.kappa_threshold(500.0)
    assert thin_limit > pooled.kappa_max * 1.05
    assert thick_limit == pooled.kappa_max  # only_relax: the thick class would be stricter, it keeps the pooled value
    strict = TrunkLimits.from_data(kappa, tort, radii=radii, radius_edges_nm=[300.0], only_relax=False)
    assert strict.kappa_threshold(500.0) < pooled.kappa_max
    # a class with too few branches falls back to the pooled threshold
    few = TrunkLimits.from_data(kappa, tort, radii=radii, radius_edges_nm=[300.0], min_branches=400)
    assert few.kappa_threshold(150.0) == pooled.kappa_max
    # the class threshold is what check_trunk applies: kappa between the pooled and the thin threshold
    k_mid = 0.5 * (pooled.kappa_max + thin_limit)
    lim = TrunkLimits(**{**by_r.to_dict(), "check_contact": False, "tortuosity_max": None, "c_r_kappa": 10.0})
    for radius, passed in ((150.0, True), (500.0, False)):
        k1 = np.full(20, 0.0)
        k1[5] = k_mid
        g = geometry_from_features(k1, np.zeros(20), np.full(21, math.log(radius)), 100.0)
        assert check_trunk(g["gamma"], g["radius"], g["kappa1"], g["kappa2"], 100.0, lim)["passed"] is passed
    # radius_min from the data: below the default when real nodes are thinner
    rmin = TrunkLimits.from_data(kappa, tort, radii=[r * 0.4 for r in radii], radius_min_from_data=True)
    assert rmin.radius_min_nm < 80.0


class _ThinOrThick:
    """Fake model: thin profile (r 150 nm) with probability 0.5, thin trunks bend too much in 70 % of the draws."""

    def __init__(self):
        self.calls = 0

    def sample(self, conditions, rng):
        out = []
        for c in conditions:
            self.calls += 1
            log_mean = c.get("t0_log_mean")
            if log_mean is None:
                log_mean = np.full(21, math.log(150.0 if rng.random() < 0.5 else 500.0))
            thin = float(np.exp(log_mean[0])) < 300.0
            k1 = np.zeros(20)
            if thin and rng.random() < 0.7:
                k1[3] = 1e-2
            out.append({"kappa1": k1, "kappa2": np.zeros(20), "log_radius": log_mean.copy(), "log_mean": log_mean, "step": 100.0, "length": 2000.0, "group": "g"})
        return out


def _thin_share(records):
    r = [float(np.median(x["radius"])) for x in records if x is not None]
    return np.mean(np.array(r) < 300.0), len(r)


def test_keeping_the_thickness_removes_the_thin_branch_deficit():
    lim = TrunkLimits(kappa_max=1e-3, check_contact=False)
    req = [{"length_nm": 2000.0}] * 2000
    redraw, s0 = generate_trunks(_ThinOrThick(), req, lim, seed=3)
    kept, s1 = generate_trunks(_ThinOrThick(), req, lim, seed=3, keep_thickness_attempts=19)
    share0, n0 = _thin_share(redraw)
    share1, n1 = _thin_share(kept)
    assert share0 < 0.40  # redrawing replaces rejected thin trunks by thick ones
    assert abs(share1 - 0.5) < 0.04 and n1 >= len(req) - 10  # 0.7^20 per thin request: a few stay rejected
    assert s0["keep_thickness_attempts"] == 0 and s0["n_attempts_with_kept_thickness"] == 0
    assert s1["n_attempts_with_kept_thickness"] > 0


def test_t0_model_uses_a_given_mean_profile_and_returns_it():
    rng = np.random.default_rng(2)
    branches, enc = _simulate(rng, 60)
    model = T0Model("parabola", direction="kappa", radius_residual="pooled").fit(branches, encoder=enc, max_iter=40)
    req = {"species": "mouse", "cell_type_binary": "excitatory", "compartment": "apical", "length_nm": 10000.0, "step_nm": 500.0}
    first = model.sample([req], np.random.default_rng(1))[0]
    assert len(first["log_mean"]) == len(first["log_radius"])
    profile = np.full(len(first["log_mean"]), math.log(123.0))
    again = model.sample([dict(req, t0_log_mean=profile)], np.random.default_rng(5))[0]
    assert np.allclose(again["log_mean"], profile)
    # a profile of the wrong length is ignored (new draw)
    other = model.sample([dict(req, t0_log_mean=profile[:-3])], np.random.default_rng(5))[0]
    assert not np.allclose(other["log_mean"][:5], math.log(123.0))
