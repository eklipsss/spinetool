"""Evaluation protocol v2, stages 0-2 (src/neuron_model/global_report/protocol.py) on synthetic data with known effects."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.neuron_model.branch_statistics import group_spatial_stats
from src.neuron_model.global_report import protocol as pr
from src.neuron_model.global_report.datasets import tidy_spines
from src.neuron_model.global_report.factors import FACTORS
from src.neuron_model.global_report.significance import run_comparisons

CFG = {"split_part": "train", "metrics": {"S": ["Volume", "Length", "Area"]}, "factors": ["cell_type_binary", "compartment"],
       "thresholds": {"relative": 0.05, "absolute": {}}, "known_at_generation": {"S": ["cell_type_binary", "compartment"]},
       "statistics": {"alpha": 0.05, "power": 0.8}}


def _spines(seed=0, n_exc=100, n_inh=100, n_spines=20):
    """Minnie65-like spines: Volume +40 % in inhibitory neurons (effect), Length identical (equivalence must be shown with 200
    neurons), Area +4 % in inhibitory neurons of a tiny sub-sample is left to the undetermined test below."""
    rng = np.random.default_rng(seed)
    ids = [f"n{i}" for i in range(n_exc + n_inh)]
    types = {n: ("23P" if k < n_exc else "BC") for k, n in enumerate(ids)}
    meta = {"cell_types": {"minnie65": types}, "compartments": {"minnie65": {(n, 0): "apical" for n in ids} | {(n, 1): "basal" for n in ids}}, "layers": {}}
    rows = []
    for n in ids:
        style = rng.normal(0, 0.03)
        for i in range(n_spines):
            row = {"neuron_id": n, "limb_id": i % 2, "branch_id": 0, "spine_id": f"s{i}"}
            for m in CFG["metrics"]["S"]:
                row[m] = float(np.exp(rng.normal(0, 0.12) + style))
            if types[n] == "BC":
                row["Volume"] *= 1.4
            rows.append(row)
    return tidy_spines(pd.DataFrame(rows), "minnie65", meta, CFG["metrics"]["S"])


def _effects(frame, **kw):
    factors = tuple(f for f in FACTORS if f.name in CFG["factors"])
    res = run_comparisons(frame, CFG["metrics"]["S"], level="spine", factors=factors, min_neurons=5, min_spines=5, n_permutations=999,
                          n_boot=300, margin_rel=0.05, log=lambda *_: None, **kw)
    return pr.apply_verdicts(res["results"], CFG, level="spine")


def test_three_verdicts_and_relevance():
    eff = _effects(_spines())
    binary = eff[eff["factor"] == "cell_type_binary"].set_index("metric")
    assert binary.loc["Volume", "verdict"] == "effect" and bool(binary.loc["Volume", "relevant"])
    assert abs(binary.loc["Volume", "effect"] - (1 / 1.4 - 1)) < 0.08 or abs(binary.loc["Volume", "effect"] - 0.4) < 0.08
    assert binary.loc["Length", "verdict"] == "no_effect"          # 200 neurons: the interval is inside +-5 %
    # the same null effect with 8 neurons per side cannot be shown equivalent
    small = _effects(_spines(seed=1, n_exc=8, n_inh=8)).query("factor == 'cell_type_binary'").set_index("metric")
    assert small.loc["Length", "verdict"] == "undetermined"
    assert bool(small.loc["Length", "mde_exceeds_threshold"])


def test_bh_family_is_per_module():
    rows = []
    for module, metrics in (("T", ["radius_median_nm", "tortuosity"]), ("P", ["density_per_um", "share_empty", "pcf_0_500", "gap_cv"])):
        for m in metrics:
            rows.append({"dataset": "minnie65", "factor": "cell_type_binary", "stratum": None, "a": "inhibitory", "b": "excitatory", "metric": m,
                         "p": 0.02, "effect": 0.2, "ci_low": 0.1, "ci_high": 0.3, "mde": 0.05, "effect_kind": "abs" if m in ("share_empty", "pcf_0_500", "gap_cv") else "rel"})
    cfg = {**CFG, "metrics": {"T": ["radius_median_nm", "tortuosity"], "P": ["density_per_um", "share_empty", "pcf_0_500", "gap_cv"]},
           "thresholds": {"relative": 0.05, "absolute": {"share_empty": 0.05, "pcf_0_500": 0.1}}}
    # a comparison the engine could not test: no p, no effect_kind -> not_tested, not an error
    rows.append({"dataset": "h01", "factor": "cell_type_binary", "stratum": None, "a": "inhibitory", "b": "excitatory", "metric": "gap_cv",
                 "p": np.nan, "effect": np.nan, "ci_low": np.nan, "ci_high": np.nan, "mde": np.nan, "effect_kind": np.nan})
    out = pr.apply_verdicts(pd.DataFrame(rows), cfg, level="branch")
    assert out.loc[out["dataset"] == "h01", "verdict"].tolist() == ["not_tested"]
    out = out[out["dataset"] == "minnie65"].set_index("metric")
    assert set(out["module"]) == {"T", "P"}
    # all p equal -> BH q = p in every family, whatever its size
    assert np.allclose(out["q"], 0.02)
    # gap_cv is an absolute metric without a threshold: an effect, but never "relevant" / "no_effect"
    assert np.isnan(out.loc["gap_cv", "threshold"]) and not bool(out.loc["gap_cv", "relevant"])
    assert bool(out.loc["share_empty", "relevant"]) and out.loc["share_empty", "threshold_kind"] == "abs"


def test_select_conditions_and_markdown():
    eff = _effects(_spines())
    cond_table = pr.select_conditions(eff, CFG)
    cond = cond_table.set_index("factor")
    assert cond.loc["cell_type_binary", "decision"] == "condition" and "Volume" in cond.loc["cell_type_binary", "evidence"]
    assert cond.loc["compartment", "decision"] == "not_condition"
    cfg = {**CFG, "known_at_generation": {"S": ["compartment"]}}
    assert pr.select_conditions(eff, cfg).set_index("factor").loc["cell_type_binary", "decision"] == "unknown_at_generation"
    md = pr.markdown_tables(eff, cond_table, CFG)
    assert "## Модуль S" in md and "Объём" in md and "**есть**" in md and "условие" in md


def test_freeze_detects_a_changed_input(tmp_path):
    a = tmp_path / "a.parquet"
    pd.DataFrame({"x": [1, 2]}).to_parquet(a)
    parts = tmp_path / "a.parquet.parts"
    parts.mkdir()
    pd.DataFrame({"x": [3]}).to_parquet(parts / "part-0.parquet")
    splits = tmp_path / "splits.parquet"
    pd.DataFrame({"spine_key": ["minnie65/n1/000/000/s0"], "split": ["train"]}).to_parquet(splits)
    proto = tmp_path / "p.yaml"
    proto.write_text("version: 2\n", encoding="utf-8")
    rec = pr.freeze_record(spines={"minnie65": a}, branches={}, compartment_tables={}, splits=splits, exclude_keys=[], metadata_root=tmp_path,
                           pack_dirs={}, protocol=proto)
    assert len(rec["spines"]["minnie65"]["files"]) == 2
    assert pr.check_freeze(rec) == []
    pd.DataFrame({"x": [4]}).to_parquet(parts / "part-1.parquet")      # a new part = a changed table
    assert pr.check_freeze(rec) == ["spines minnie65: " + str(a)]


def test_volume_table_counts():
    spines = _spines(n_exc=3, n_inh=2, n_spines=4)
    split_of = {"n0": "train", "n1": "train", "n2": "val", "n3": "train", "n4": "test"}
    meta = {"cell_types": {"minnie65": {"n0": "23P", "n3": "BC"}}, "compartments": {"minnie65": {("n0", 0): "apical", ("n0", 1): "basal"}}}
    b = pd.DataFrame({"neuron_id": ["n0", "n0", "n0", "n3"], "limb_id": ["limb_000", "limb_001", "limb_001", "limb_000"], "merged_branch_id": [0, 0, 1, 0],
                      "status": ["ok", "ok", "no_centerline", "ok"], "train_eligible_T": [True, False, False, True], "train_eligible_P": [True, True, False, False]})
    vol = pr.volume_table(spines, pr.tidy_branch_rows(b, "minnie65", meta), split_of)
    train = vol[vol["split"] == "train"]
    assert int(train["spines"].sum()) == 3 * 4
    basal = train[(train["cell_type_binary"] == "excitatory") & (train["compartment"] == "basal")].iloc[0]
    assert (basal["branches_ok"], basal["branches_T"], basal["branches_P"]) == (1, 0, 1)
    assert int(vol.loc[vol["split"] == "val", "spines"].sum()) == 4


def test_nearest_neighbour_on_the_surface():
    """Spines every 400 nm along s on one side of the trunk: the surface neighbour is 400 nm; on alternating sides of a 300 nm
    trunk it is the along-branch spacing to the next spine on the SAME side unless the other side is closer."""
    s = np.arange(0, 20000, 400.0)
    frame = pd.DataFrame({"branch": 0, "s": s, "u": s / 20000, "theta": 0.0, "radius_at_s": 300.0})
    out = group_spatial_stats(frame, {0: 20000.0}, min_pairs=5)
    assert abs(out["nn_surface_nm"] - 400.0) < 1e-6 and abs(out["nn_along_nm"] - 400.0) < 1e-6
    alt = frame.assign(theta=np.where(np.arange(len(s)) % 2 == 0, 0.0, np.pi))
    out = group_spatial_stats(alt, {0: 20000.0}, min_pairs=5)
    expected = min(800.0, float(np.hypot(400.0, 300.0 * np.pi)))
    assert abs(out["nn_surface_nm"] - expected) < 1e-6
    no_angle = group_spatial_stats(frame.drop(columns=["theta"]), {0: 20000.0}, min_pairs=5)
    assert np.isnan(no_angle["nn_surface_nm"])


def test_spine_loader_filters_neurons_and_excluded_keys(tmp_path):
    from src.neuron_model.global_report.datasets import load_spine_frame

    t = tmp_path / "morphometrics.parquet"
    pd.DataFrame({"dataset": "H01_Seg", "neuron_id": ["neuron_1", "neuron_1", "neuron_2"], "limb_id": ["limb_000"] * 3, "branch_id": ["branch_000"] * 3,
                  "spine_id": ["spine_000", "spine_001", "spine_000"], "status": "success", "Volume": [1.0, 2.0, 3.0]}).to_parquet(t)
    ex = tmp_path / "detached.parquet"
    pd.DataFrame({"spine_key": ["H01_Seg/neuron_1/limb_000/branch_000/spine_001"]}).to_parquet(ex)
    frame = load_spine_frame("H01_Seg", t, tmp_path, metrics=["Volume"], neurons=["neuron_1"], exclude_keys=[ex])
    assert list(frame["Volume"]) == [1.0] and set(frame["dataset"]) == {"h01"}


def test_excluded_compartments_are_dropped():
    s = _spines(n_exc=2, n_inh=1, n_spines=4).assign(compartment=["apical", "axon_like", "basal", None] * 3)
    out = pr.drop_compartments(s, {"exclude_compartments": ["axon_like"]})
    assert len(out) == 9 and "axon_like" not in set(out["compartment"].astype(str))
    assert len(pr.drop_compartments(s, {})) == 12


def test_dataset_factor_is_the_h01_minnie65_contrast():
    """The protocol factor "dataset" must test H01 vs Minnie65 (the engine factor "species"), reported under the name "dataset"."""
    mouse = _spines(seed=2, n_exc=30, n_inh=0)
    rng = np.random.default_rng(3)
    human_raw = []
    for k in range(30):
        for i in range(20):
            human_raw.append({"neuron_id": f"neuron_{k}", "limb_id": 0, "branch_id": 0, "spine_id": f"s{i}",
                              **{m: float(np.exp(rng.normal(0, 0.12)) * (1.5 if m == "Length" else 1.0)) for m in CFG["metrics"]["S"]}})
    meta = {"cell_types": {"h01": {f"neuron_{k}": "PYRAMIDAL" for k in range(30)}}, "compartments": {"h01": {}}, "layers": {}}
    human = tidy_spines(pd.DataFrame(human_raw), "h01", meta, CFG["metrics"]["S"])
    cfg = {**CFG, "factors": ["dataset"], "known_at_generation": {"S": ["dataset"]}}
    res = run_comparisons(pd.concat([mouse, human], ignore_index=True), cfg["metrics"]["S"], level="spine", factors=pr.engine_factors(cfg),
                          min_neurons=5, min_spines=5, n_permutations=499, n_boot=200, margin_rel=0.05, log=lambda *_: None)
    eff = pr.apply_verdicts(pr.protocol_factor_names(res["results"]), cfg, level="spine")
    assert set(eff["factor"]) == {"dataset"} and set(eff["dataset"]) == {"h01 vs minnie65"}
    length = eff.set_index("metric").loc["Length"]
    assert length["verdict"] == "effect" and bool(length["relevant"])
    assert set(eff["a"]) | set(eff["b"]) <= {"h01", "minnie65"}  # dataset names, not species
    sel = pr.select_conditions(eff, cfg).set_index("factor").loc["dataset"]
    assert sel["decision"] == "condition"
    assert "(h01 vs minnie65)" in sel["evidence"] and "human" not in sel["evidence"]
