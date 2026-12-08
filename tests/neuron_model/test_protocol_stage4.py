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


def stage4_folder(tmp_path):
    """A protocol_stage4.py-like output folder: a generator with a 20 % shift, the floor with 15 %, the generator vs the floor,
    H01 descriptive rows, factor rows with a stage-1 join and a seed table."""
    import json

    def frame(shift, seed):
        f = pd.concat([twins(gen_shift=shift, seed=seed), twins(dataset="h01", n_exc=6, n_inh=3, gen_shift=shift, seed=seed + 1)], ignore_index=True)
        f["Length"] = f["Volume"] ** (1 / 3) * np.exp(np.random.default_rng(seed).normal(0, 0.05, len(f)))
        return f

    kw = dict(level="spine", n_boot=100, ks_splits=0, min_units=3)
    shifts = [s4.metric_shifts(frame(0.2, 0), ["Volume", "Length"], CFG, generator="mogen_drs", **kw),
              s4.metric_shifts(frame(0.15, 2), ["Volume", "Length"], CFG, generator="floor_d8_pw8", **kw).assign(reference="real"),
              s4.metric_shifts(frame(0.04, 4), ["Volume", "Length"], CFG, generator="mogen_drs_vs_floor", **kw).assign(reference="floor")]
    factors = s4.factor_reproduction(frame(0.2, 0), ["Volume", "Length"], CFG, generator="mogen_drs", factors=("cell_type_binary",), **{k: v for k, v in kw.items() if k != "ks_splits"})
    factors = s4.join_stage1(factors, pd.DataFrame([{"dataset": "minnie65", "factor": "cell_type_binary", "metric": "Volume", "a": "inhibitory",
                                                     "b": "excitatory", "verdict": "effect", "relevant": True, "effect": -0.28}]))
    seeds = s4.seed_stability({"seed1": shifts[0], "seed2": s4.metric_shifts(frame(0.2, 7), ["Volume", "Length"], CFG, generator="mogen_drs", **kw)})
    pd.concat(shifts, ignore_index=True).to_csv(tmp_path / "metric_shifts.csv", index=False)
    factors.to_csv(tmp_path / "factor_reproduction.csv", index=False)
    seeds.to_csv(tmp_path / "seeds.csv", index=False)
    (tmp_path / "run_info.json").write_text(json.dumps({"created": "2026-12-09 10:00", "freeze": "data_freeze_v3.json"}), encoding="utf-8")
    return tmp_path


def test_stage4_page_is_built_from_the_output_folder(tmp_path):
    from src.neuron_model.reports.stage4_report import build_payload, load_stage4, summary_tiles, write_report

    folder = stage4_folder(tmp_path)
    payload = build_payload(load_stage4(folder))
    vol = [r for r in payload["shifts"] if r["generator"] == "mogen_drs" and r["dataset"] == "minnie65" and r["stratum_column"] == "all"
           and r["metric"] == "Volume"][0]
    assert vol["verdict"] == "differs" and abs(vol["shift_thr"] - vol["shift"] / 0.05) < 1e-9 and vol["shift_thr"] > 2
    assert {r["reference"] for r in payload["shifts"]} == {"real", "floor"}
    tiles = {t["label"]: t for t in summary_tiles(payload)}
    assert "mogen_drs: отличается" in tiles and "пол цепочки: отличается" in tiles
    assert all(r["verdict"] in ("descriptive", "not_tested") for r in payload["shifts"] if r["dataset"] == "h01")
    page = write_report(folder)
    assert page.name == "2026-12-09_protocol-stage4.html"
    text = page.read_text(encoding="utf-8")
    assert "Пол цепочки реконструкции шипиков" in text and "NaN" not in text.split('id="payload"')[1].split("</script>")[0]
