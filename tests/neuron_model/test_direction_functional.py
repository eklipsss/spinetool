"""Fit of the T0 direction model to per-branch functional distributions (direction_functional.py)."""

import numpy as np
import pytest

from src.neuron_model.trunk_generation.fit import functionals
from src.neuron_model.trunk_generation.models.direction import Amplitude
from src.neuron_model.trunk_generation.models.direction_functional import (FunctionalSimulator, _bending_loop, bending, fit_to_functionals,
                                                                            functionals_from_tangents, quantile_loss, quantile_targets, real_functionals)
from src.neuron_model.trunk_generation.models.direction_ms import DirectionMultiScale


def _truth():
    return DirectionMultiScale(sd_fast=0.12, length_fast_nm=1500.0, noise_sd=0.004, drive_std=2e-5, drive_length_nm=1500.0, restore_nm=6000.0,
                               amplitude=Amplitude(0.0, -1.0, 0.25, {}))


class _B:
    def __init__(self, k1, k2, r, step, neuron):
        self.kappa1, self.kappa2, self.step, self.group, self.neuron = k1, k2, step, "basal", neuron
        self.log_radius = np.full(len(k1) + 1, np.log(r))

    @property
    def n_nodes(self):
        return len(self.log_radius)

    @property
    def length(self):
        return (self.n_nodes - 1) * self.step


def _branches(model, n, seed):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        step = float(rng.choice([250.0, 500.0]))
        nodes = int(rng.integers(20, 160))
        r = float(np.exp(rng.normal(np.log(300), 0.3)))
        k1, k2 = model.sample_bending(nodes, step, "basal", rng, radius_nm=r)
        out.append(_B(k1, k2, r, step, f"n{i // 10}"))
    return out


def test_fast_bending_matches_the_reference_loop_and_fit_functionals():
    rng = np.random.default_rng(0)
    model = _truth()
    k1, k2 = model.sample_bending(80, 500.0, "basal", rng, radius_nm=300.0)
    from src.neuron_model.trunk_generation.models.direction import node_tangents

    _, t = node_tangents(k1, k2, 500.0)
    a, b = bending(t, 500.0)
    c, d = _bending_loop(t, 500.0)
    assert np.allclose(a, c, atol=1e-12) and np.allclose(b, d, atol=1e-12)
    assert np.allclose(np.hypot(a, b), np.hypot(k1, k2), rtol=1e-6)       # same bending up to the choice of the initial frame
    ref = functionals(k1, k2, np.zeros(len(k1) + 1), 500.0)
    lk, lt, ac = real_functionals(k1, k2, 500.0)
    assert np.exp(lk) == pytest.approx(ref["kappa_rms_per_nm"], rel=1e-9)
    assert np.exp(lt) + 1 == pytest.approx(ref["tortuosity"], rel=1e-6)
    assert ac == pytest.approx(ref["kappa_autocorr_1um"], rel=1e-9)
    gk, gt, _ = functionals_from_tangents(t, 500.0)                       # the simulator path gives the same rms and tortuosity
    assert gk == pytest.approx(lk, abs=1e-6) and gt == pytest.approx(lt, abs=1e-4)


def test_simulator_reproduces_the_law_of_sample_bending():
    model = _truth()
    real = _branches(model, 300, 1)
    req = [{"n_nodes": b.n_nodes, "step": b.step, "group": b.group, "radius_nm": float(np.exp(b.log_radius[0]))} for b in real]
    sim = FunctionalSimulator(req, seed=3).simulate(model.theta, model.amplitude)
    obs = np.array([real_functionals(b.kappa1, b.kappa2, b.step) for b in real])
    for k in range(3):   # same law: medians agree within sampling noise
        assert np.nanmedian(sim[:, k]) == pytest.approx(np.nanmedian(obs[:, k]), abs=0.25 * np.nanstd(obs[:, k]))


def test_functional_fit_reduces_the_loss_from_a_wrong_start():
    truth = _truth()
    real = _branches(truth, 240, 2)
    start = _truth()
    start.sd_fast, start.restore_nm = 0.3, 2.0e4          # too much wiggle, too little restoring
    start.amplitude = Amplitude(0.3, 0.0, 0.1, {})
    info = fit_to_functionals(start, real, n_branches=240, maxfev=150, seed=0)
    assert info["loss_end"] < 0.5 * info["loss_start"]


def _radius_truth(gamma):
    m = _truth()
    m.length_fast_radius_exponent = gamma
    return m


def _wide_radius_branches(model, n, seed):
    """Branches with radii 150-600 nm (both radius strata well filled)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        step = float(rng.choice([250.0, 500.0]))
        nodes = int(rng.integers(40, 160))
        r = float(np.exp(rng.uniform(np.log(150.0), np.log(600.0))))
        k1, k2 = model.sample_bending(nodes, step, "basal", rng, radius_nm=r)
        out.append(_B(k1, k2, r, step, f"n{i // 10}"))
    return out


def test_radius_dependent_wiggle_scale_changes_the_autocorrelation_and_round_trips():
    model = _radius_truth(1.5)
    assert model.length_fast_at(300.0) == pytest.approx(1500.0)
    assert model.length_fast_at(600.0) == pytest.approx(1500.0 * 2**1.5)
    assert model.length_fast_at(None) == pytest.approx(1500.0)
    real = _wide_radius_branches(model, 300, 4)
    obs = np.array([real_functionals(b.kappa1, b.kappa2, b.step) for b in real])
    r = np.array([np.exp(b.log_radius[0]) for b in real])
    assert np.nanmedian(obs[r >= 300, 2]) > np.nanmedian(obs[r < 300, 2]) + 0.1   # thick branches bend more persistently
    req = [{"n_nodes": b.n_nodes, "step": b.step, "group": b.group, "radius_nm": float(rr)} for b, rr in zip(real, r)]
    sim = FunctionalSimulator(req, seed=3).simulate(model.theta, model.amplitude, model.length_fast_radius_exponent)
    for mask in (r < 300, r >= 300):   # the simulator follows the same law per radius class
        assert np.nanmedian(sim[mask, 2]) == pytest.approx(np.nanmedian(obs[mask, 2]), abs=0.08)
    loaded = DirectionMultiScale.from_dict(model.to_dict())
    assert loaded.length_fast_radius_exponent == pytest.approx(1.5)
    old = model.to_dict()
    old.pop("length_fast_radius_exponent")
    assert DirectionMultiScale.from_dict(old).length_fast_radius_exponent == 0.0   # files written before 2026-11-17


def test_functional_fit_recovers_the_radius_exponent():
    truth = _radius_truth(1.5)
    real = _wide_radius_branches(truth, 300, 5)
    shared = _radius_truth(0.0)
    with_gamma = _radius_truth(0.0)
    a = fit_to_functionals(shared, real, n_branches=300, maxfev=200, seed=0)
    b = fit_to_functionals(with_gamma, real, n_branches=300, maxfev=200, seed=0, fit_length_radius=True)
    assert shared.length_fast_radius_exponent == 0.0
    assert b["loss_end"] < a["loss_end"]
    assert with_gamma.length_fast_radius_exponent > 0.7


# ----------------------------------------------------------------- thin trunks (chain BD, 2026-12-08)

def test_amplitude_hinge_and_round_trip():
    a = Amplitude(0.1, -1.0, 0.2, {"basal": 0.05}, knot_nm=200.0, beta_thin=1.5)
    assert a.mean_log("basal", 300.0) == pytest.approx(0.15)                        # above the knot: the old law
    assert a.mean_log("basal", 100.0) == pytest.approx(0.15 - 1.0 * np.log(100 / 300) + 1.5 * np.log(100 / 200))
    assert a.mean_log("basal", 400.0) == pytest.approx(0.15 - 1.0 * np.log(4 / 3))
    b = Amplitude.from_dict(a.to_dict())
    assert (b.knot_nm, b.beta_thin) == (200.0, 1.5)
    old = Amplitude.from_dict({"alpha": 0.1, "beta": -1.0, "tau": 0.2, "groups": {}})  # files written before the hinge
    assert old.knot_nm is None and old.mean_log("basal", 100.0) == pytest.approx(0.1 - np.log(1 / 3))
    assert "knot_nm" not in Amplitude(0.0).to_dict()
    m = _truth()
    m.amplitude, m.functional_radius_edges_nm, m.functional_amplitude_knot_nm = a, (200.0, 300.0), 200.0
    loaded = DirectionMultiScale.from_dict(m.to_dict())
    assert loaded.amplitude.beta_thin == 1.5 and tuple(loaded.functional_radius_edges_nm) == (200.0, 300.0) and loaded.functional_amplitude_knot_nm == 200.0


def test_radius_strata_with_a_thin_class():
    from src.neuron_model.trunk_generation.models.direction_functional import stratum_name, stratum_of

    e = (200.0, 300.0)
    assert stratum_of(10000.0, 150.0, e) == 0 and stratum_of(10000.0, 250.0, e) == 1 and stratum_of(10000.0, 400.0, e) == 2
    assert stratum_of(60000.0, 150.0, e) == 6
    assert stratum_name(6, e) == ">=50 um r<200" and stratum_name(4, e) == "20-50 um r200-300"
    assert stratum_name(3) == "20-50 um r>=300" and stratum_of(30000.0, 400.0) == 3              # default: the old two classes


def _thin_branches(model, n, seed):
    """Radii 110-600 nm, a third of them below 200 nm."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        step = float(rng.choice([250.0, 500.0]))
        nodes = int(rng.integers(40, 160))
        r = float(np.exp(rng.uniform(np.log(110.0), np.log(600.0))))
        k1, k2 = model.sample_bending(nodes, step, "basal", rng, radius_nm=r)
        out.append(_B(k1, k2, r, step, f"n{i // 10}"))
    return out


def test_functional_fit_recovers_the_amplitude_hinge_of_thin_trunks():
    """Truth: below 200 nm the bending amplitude grows more slowly than r^-1 (hinge +1.5). A single power law over-bends
    the thinnest trunks (the BC defect); the hinge fitted on strata with their own class removes it."""
    truth = _truth()
    truth.amplitude = Amplitude(0.0, -1.0, 0.25, {}, knot_nm=200.0, beta_thin=1.5)
    real = _thin_branches(truth, 360, 6)
    plain, hinge = _truth(), _truth()
    a = fit_to_functionals(plain, real, n_branches=360, maxfev=200, seed=0, radius_edges=(200.0, 300.0))
    b = fit_to_functionals(hinge, real, n_branches=360, maxfev=200, seed=0, radius_edges=(200.0, 300.0), amplitude_knot_nm=200.0)
    assert plain.amplitude.knot_nm is None
    assert hinge.amplitude.knot_nm == 200.0 and hinge.amplitude.beta_thin > 0.5
    assert b["loss_end"] < a["loss_end"]
    assert any(k.endswith("r<200") for k in b["strata"])
    # the thinnest class: rms bending of the refit model close to the truth, closer than without the hinge
    r = np.array([np.exp(x.log_radius[0]) for x in real])
    obs = np.array([real_functionals(x.kappa1, x.kappa2, x.step) for x in real])
    req = [{"n_nodes": x.n_nodes, "step": x.step, "group": x.group, "radius_nm": float(rr)} for x, rr in zip(real, r)]
    thin = r < 200
    err = {}
    for name, mdl in (("plain", plain), ("hinge", hinge)):
        sim = FunctionalSimulator(req, seed=11).simulate(mdl.theta, mdl.amplitude, mdl.length_fast_radius_exponent)
        err[name] = abs(np.nanmedian(sim[thin, 0]) - np.nanmedian(obs[thin, 0]))
    assert err["hinge"] < err["plain"]


# ----------------------------------------------------------------- slow drift by radius (after chain BD, 2026-12-08)

def _real_scale_truth(delta=0.0):
    """Parameters of the BD hinge refit (slow drift comparable to the fast wiggle, as in the data)."""
    m = DirectionMultiScale(sd_fast=0.375, length_fast_nm=2030.0, noise_sd=1e-5, drive_std=1.2e-4, drive_length_nm=5100.0, restore_nm=7800.0,
                            amplitude=Amplitude(-0.54, -0.77, 0.25, {}))
    m.slow_radius_exponent = delta
    return m


def test_slow_radius_exponent_lowers_the_tortuosity_of_long_thin_trunks_and_round_trips():
    """delta scales only the slow drift: long thin trunks wander less, their rms bending changes much less."""
    from src.neuron_model.trunk_generation.models.direction_ms import slow_factor

    assert slow_factor(0.0, 100.0) == 1.0 and slow_factor(1.0, None) == 1.0 and slow_factor(1.0, 150.0) == pytest.approx(0.5)
    base, slow = _real_scale_truth(0.0), _real_scale_truth(1.5)
    req = [{"n_nodes": 240, "step": 250.0, "group": "basal", "radius_nm": 160.0} for _ in range(200)]
    sim = FunctionalSimulator(req, seed=2)
    a, b = sim.simulate_model(base), sim.simulate_model(slow)
    d_tort = np.nanmedian(b[:, 1]) - np.nanmedian(a[:, 1])
    d_kappa = np.nanmedian(b[:, 0]) - np.nanmedian(a[:, 0])
    assert d_tort < -0.2 and abs(d_kappa) < abs(d_tort)
    thick = FunctionalSimulator([{**r, "radius_nm": 300.0} for r in req], seed=2)  # at the reference radius delta changes nothing
    assert np.allclose(thick.simulate_model(base), thick.simulate_model(slow), equal_nan=True)
    rng = np.random.default_rng(0)  # generation follows the simulator
    gen = np.array([real_functionals(*slow.sample_bending(240, 250.0, "basal", rng, radius_nm=160.0), 250.0) for _ in range(200)])
    assert np.nanmedian(gen[:, 1]) == pytest.approx(np.nanmedian(b[:, 1]), abs=0.15)
    loaded = DirectionMultiScale.from_dict(slow.to_dict())
    assert loaded.slow_radius_exponent == 1.5
    old = slow.to_dict()
    old.pop("slow_radius_exponent")
    assert DirectionMultiScale.from_dict(old).slow_radius_exponent == 0.0     # files written before 2026-12-08


def test_functional_fit_recovers_the_slow_radius_exponent():
    """Truth: the slow drift grows with the radius faster than the local bending (delta = 1.5). The fit with delta finds
    delta > 0 and a lower loss than the fit where one amplitude scales both."""
    truth = _real_scale_truth(1.5)
    real = _thin_branches(truth, 360, 8)
    plain, slow = _real_scale_truth(0.0), _real_scale_truth(0.0)
    a = fit_to_functionals(plain, real, n_branches=360, maxfev=200, seed=0, radius_edges=(200.0, 300.0))
    b = fit_to_functionals(slow, real, n_branches=360, maxfev=200, seed=0, radius_edges=(200.0, 300.0), fit_slow_radius=True)
    assert plain.slow_radius_exponent == 0.0 and b["fit_slow_radius"]
    assert slow.slow_radius_exponent > 0.5
    assert b["loss_end"] < a["loss_end"]
