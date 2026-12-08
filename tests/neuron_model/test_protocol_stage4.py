"""Stage 4 of the evaluation protocol v2 (global_report/stage4.py) on synthetic twins with known truth."""

import numpy as np
import pandas as pd

from src.neuron_model.global_report import stage4 as s4

CFG = {"thresholds": {"relative": 0.05, "absolute": {"share_empty": 0.05}}}


def twins(*, n_exc=40, n_inh=20, per=30, gen_shift=0.0, gen_type_effect=-0.3, real_type_effect=-0.3, apical_effect=0.2,
          gen_apical_effect=0.2, dataset="minnie65", seed=0):
    """Spine-like rows: log Volume = neuron style + type effect + compartment effect + noise. The generated twin of a spine has
    the neuron's style (a twin of the same neuron) and its own noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_exc + n_inh):
        inh = i >= n_exc
        style = rng.normal(0, 0.15)
        for side, shift, teff, aeff in (("real", 0.0, real_type_effect, apical_effect), ("generated", gen_shift, gen_type_effect, gen_apical_effect)):
            for k in range(per):
                comp = "apical" if (k % 2 == 0 and not inh) else "basal"
                mu = style + (teff if inh else 0.0) + (aeff if comp == "apical" else 0.0) + np.log1p(shift)
                rows.append({"side": side, "source_dataset": dataset, "neuron_id": f"{dataset}:{i}", "cell_type_binary": "inhibitory" if inh else "excitatory",
                             "cell_type": ("BC" if i % 2 else "MC") if inh else ("23P" if i % 2 else "4P"), "compartment": comp,
                             "Volume": float(np.exp(mu + rng.normal(0, 0.3)))})
    return pd.DataFrame(rows)


def test_correct_twins_are_not_called_different_and_a_shift_is():
    ok = s4.metric_shifts(twins(), ["Volume"], CFG, generator="g", level="spine", n_boot=400, ks_splits=100)
    row = ok[(ok["stratum_column"] == "all")].iloc[0]
    assert row["verdict"] in ("equivalent", "undetermined")
    assert abs(row["shift"]) < 0.1
    bad = s4.metric_shifts(twins(gen_shift=0.3), ["Volume"], CFG, generator="g", level="spine", n_boot=400, ks_splits=100)
    row = bad[(bad["stratum_column"] == "all")].iloc[0]
    assert row["verdict"] == "differs" and bool(row["relevant"])
    assert 0.2 < row["shift"] < 0.4
    assert row["ks_p"] < 0.05
    assert set(bad["stratum_column"]) >= {"all", "cell_type_binary", "compartment"}


def test_a_generator_that_ignores_the_type_does_not_reproduce_it():
    good = s4.factor_reproduction(twins(), ["Volume"], CFG, generator="g", level="spine", factors=("cell_type_binary",), n_boot=400)
    assert good.iloc[0]["verdict"] in ("reproduced", "undetermined")
    assert abs(good.iloc[0]["difference"]) < 0.1
    flat = s4.factor_reproduction(twins(gen_type_effect=0.0), ["Volume"], CFG, generator="g", level="spine", factors=("cell_type_binary",), n_boot=400)
    r = flat.iloc[0]
    assert r["verdict"] == "not_reproduced"
    assert r["effect_real"] < -0.15 and abs(r["effect_generated"]) < 0.1


def test_within_neuron_compartment_effect():
    t = s4.factor_reproduction(twins(gen_apical_effect=0.0), ["Volume"], CFG, generator="g", level="spine", factors=("compartment",), n_boot=400)
    r = t[(t["a"] == "apical") & (t["b"] == "basal")].iloc[0]
    assert r["mode"] == "within" and r["n_a"] == 40          # only excitatory neurons have both compartments
    assert r["effect_real"] > 0.1 and abs(r["effect_generated"]) < 0.08
    assert r["verdict"] == "not_reproduced"


def test_h01_rows_are_descriptive_and_stage1_join():
    f = pd.concat([twins(), twins(dataset="h01", n_exc=6, n_inh=3, seed=1)], ignore_index=True)
    sh = s4.metric_shifts(f, ["Volume"], CFG, generator="g", level="spine", n_boot=200, ks_splits=0, min_units=3)
    h = sh[sh["dataset"] == "h01"]
    assert len(h) and set(h["verdict"]) <= {"descriptive", "not_tested"}
    fr = s4.factor_reproduction(f, ["Volume"], CFG, generator="g", level="spine", factors=("cell_type_binary",), n_boot=200, min_units=3)
    effects = pd.DataFrame([{"dataset": "minnie65", "factor": "cell_type_binary", "metric": "Volume", "a": "inhibitory", "b": "excitatory",
                             "verdict": "effect", "relevant": True, "effect": -0.28}])
    j = s4.join_stage1(fr, effects)
    m = j[j["dataset"] == "minnie65"].iloc[0]
    assert m["stage1_verdict"] == "effect" and m["stage1_relevant"]
    text = s4.markdown_report(sh, j)
    assert "minnie65" in text and "описательно" in text


def test_seed_stability_table():
    a = s4.metric_shifts(twins(seed=0), ["Volume"], CFG, generator="g", level="spine", n_boot=100, ks_splits=0)
    b = s4.metric_shifts(twins(seed=1), ["Volume"], CFG, generator="g", level="spine", n_boot=100, ks_splits=0)
    st = s4.seed_stability({"seed1": a, "seed2": b})
    assert {"shift_seed1", "shift_seed2", "seed_range"} <= set(st.columns)
