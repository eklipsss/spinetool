"""Detailed cell type in the T0 mean profile (2026-12-08, stage 3 of the protocol v2; as the P0 subtypes).

Synthetic excitatory neurons of three detailed types with log r_L shifted by +0.3 / 0 / -0.2 against the binary type, plus
"Unsure E" neurons and a rare type seen on two neurons (no column for either), a level effect of the neuron (sd 0.1). The
design must get one column per type with >= 3 training neurons, the prior N(0, tau^2) must let the shifts through when they
are there and keep the coefficients near 0 when they are not, tau 0 must equal the model without detailed types, and the
choice of tau by the held-out density must prefer tau > 0 only when the types differ."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.neuron_model.trunk_generation.conditions import DesignEncoder
from src.neuron_model.trunk_generation.fit import choose_subtype_prior
from src.neuron_model.trunk_generation.models.t0_statistical import (MEAN_MODELS, ParabolicMean, ParabolicMixtureNeuronMean, T0Branch,
                                                                       configure_subtypes)

N_NODES, STEP, LENGTH = 21, 500.0, 10000.0
TYPES = {"4P": (0.3, 12), "23P": (0.0, 12), "6P-CT": (-0.2, 12), "Unsure E": (0.0, 6), "5P-NP": (0.1, 2)}


def _data(seed: int, shifts: bool = True, enc: DesignEncoder = None):
    rng = np.random.default_rng(seed)
    w2 = ((N_NODES - 1 - np.arange(N_NODES)) / (N_NODES - 1)) ** 2
    rows = []   # (cell_type, neuron, log_rl, ratio)
    for t, (shift, n_neurons) in TYPES.items():
        for i in range(n_neurons):
            a = rng.normal(0.0, 0.1)
            for _ in range(15):
                rows.append((t, f"s{seed}_{t}_{i}", math.log(250.0) + (shift if shifts else 0.0) + a + rng.normal(0.0, 0.12),
                             math.exp(0.15 + rng.normal(0.0, 0.05))))
    if enc is None:
        enc = DesignEncoder.fit([LENGTH, 2 * LENGTH], cell_types=[r[0] for r in rows], neurons=[r[1] for r in rows])
    branches = []
    for t, n, log_rl, ratio in rows:
        r = math.exp(log_rl) * (1.0 - w2) + math.exp(log_rl) * ratio * w2
        branches.append(T0Branch(rng.normal(0, 1e-4, N_NODES - 1), rng.normal(0, 1e-4, N_NODES - 1), np.log(r), STEP,
                                 enc.row("mouse", "excitatory", "basal", LENGTH, cell_type=t), "mouse|excitatory|basal", n))
    return branches, enc


def _sub_coefs(model, enc):
    coef = np.asarray(getattr(model, "coefs", [model.coef]))[0]
    return dict(zip(enc.subtypes, coef[len(coef) - enc.n_subtype:, 0]))


def test_design_has_a_column_per_type_with_enough_neurons():
    _, enc = _data(1)
    assert enc.subtypes == ("23P", "4P", "6P-CT")              # not Unsure E, not the type of two neurons
    assert enc.names[-3:] == ("cell_type=23P", "cell_type=4P", "cell_type=6P-CT")
    assert enc.row("mouse", "excitatory", "basal", LENGTH, cell_type="5P-NP")[-3:].tolist() == [0, 0, 0]
    assert enc.row("mouse", "excitatory", "basal", LENGTH, cell_type="4P")[-3:].tolist() == [0, 1, 0]
    again = DesignEncoder.from_dict(enc.to_dict())
    assert again.subtypes == enc.subtypes and again.names == enc.names
    old = DesignEncoder.from_dict({"log_length_mean": 9.0, "log_length_std": 0.5})   # files before 2026-12-08
    assert old.n_subtype == 0 and len(old.row("mouse", "excitatory", "basal", LENGTH, cell_type="4P")) == len(old.names)


def test_prior_lets_real_shifts_through_and_tau_zero_is_the_model_without_types():
    branches, enc = _data(1)
    m = configure_subtypes(ParabolicMean(), enc.n_subtype, 0.4).fit(branches)
    c = _sub_coefs(m, enc)
    assert abs((c["4P"] - c["6P-CT"]) - 0.5) < 0.1, c
    assert abs((c["4P"] - c["23P"]) - 0.3) < 0.1, c
    off = configure_subtypes(ParabolicMean(), enc.n_subtype, 0.0).fit(branches)
    assert max(abs(v) for v in _sub_coefs(off, enc).values()) < 1e-6
    plain_enc = DesignEncoder.fit([LENGTH, 2 * LENGTH])
    plain, _ = _data(1, enc=plain_enc)
    base = ParabolicMean().fit(plain)
    assert np.allclose(off.coef[: len(base.coef)], base.coef, atol=1e-6)
    with pytest.raises(ValueError):
        configure_subtypes(ParabolicMean(), enc.n_subtype, None)


def test_choice_of_tau_keeps_types_only_when_they_differ():
    train, enc = _data(1)
    val, _ = _data(2, enc=enc)
    chosen = choose_subtype_prior(train, val, "parabola", enc.n_subtype, [0.05, 0.1, 0.2, 0.4], log=lambda *_: None)
    assert chosen["chosen"] > 0, chosen          # with ~180 branches per type every tau > 0 lets the shifts through
    assert chosen["rows"][0]["tau"] == 0.0 and max(r["gain"] for r in chosen["rows"]) > 0.05
    train0, enc0 = _data(3, shifts=False)
    val0, _ = _data(4, shifts=False, enc=enc0)
    flat = choose_subtype_prior(train0, val0, "parabola", enc0.n_subtype, [0.05, 0.1, 0.2, 0.4], log=lambda *_: None)
    assert max(r["gain"] for r in flat["rows"]) < 0.01, flat   # nothing to gain without real differences
    m = configure_subtypes(ParabolicMean(), enc0.n_subtype, flat["chosen"]).fit(train0)
    assert max(abs(v) for v in _sub_coefs(m, enc0).values()) < 0.08


def test_mixture_with_neuron_effect_and_types_fits_and_round_trips():
    train, enc = _data(1)
    val, _ = _data(2, enc=enc)
    m = configure_subtypes(ParabolicMixtureNeuronMean(n_components=1), enc.n_subtype, 0.4, 1.0).fit(train)
    c = _sub_coefs(m, enc)
    # the level effect of the neuron absorbs part of the type shift (types are constant within a neuron) but not all of it
    assert 0.3 < c["4P"] - c["6P-CT"] < 0.6, c
    assert m.fit_info["neuron_effect"]["sd_log_r_L"] < 0.2
    assert np.isfinite(m.heldout_loglik(val))
    back = MEAN_MODELS["parabola_mix_neuron"].from_dict(m.to_dict())
    assert back.n_subtype == enc.n_subtype and back.subtype_prior_sd == 0.4
    assert math.isclose(back.heldout_loglik(val), m.heldout_loglik(val), rel_tol=1e-9)
