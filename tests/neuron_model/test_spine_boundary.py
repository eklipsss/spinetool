"""Border diagnostics of spine segmenters (src/neuron_model/segmentation/boundary.py) on a planar grid with disc 'spines'."""

import numpy as np
import pandas as pd

from src.neuron_model.segmentation.boundary import bootstrap, edge_graph, sample_diagnostics, signed_border_distance

STEP = 50.0


def grid(n=81):
    xs = np.arange(n) * STEP
    xx, yy = np.meshgrid(xs, xs, indexing="ij")
    v = np.c_[xx.ravel(), yy.ravel(), np.zeros(n * n)]
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    f = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
    return v, f


def disc(v, cx, cy, r):
    return np.hypot(v[:, 0] - cx, v[:, 1] - cy) <= r


def test_signed_distance_is_depth_inside_and_distance_outside():
    v, f = grid()
    lab = disc(v, 2000, 2000, 600)
    d = signed_border_distance(edge_graph(v, f), lab)
    centre = np.argmin(np.hypot(v[:, 0] - 2000, v[:, 1] - 2000))
    assert 450 < d[centre] < 750                       # depth of the disc centre ~ its radius (grid metric is not Euclidean)
    far = np.argmin(np.hypot(v[:, 0] - 0, v[:, 1] - 0))
    assert d[far] < -1500 and (d[lab] >= 0).all() and (d[~lab] <= 0).all()


def _diag(pred_fn, truth_fn):
    v, f = grid()
    s = {"vertices": v, "faces": f, "vertex_label": truth_fn(v).astype(int)}
    out = sample_diagnostics(s, {"P": pred_fn(v)}, base_nm=200.0)
    for k in ("profile", "true_instances", "pred_instances"):
        out[k] = out[k].assign(neuron_id="n0", path="s0")
    out["totals"] = out["totals"].assign(neuron_id="n0", path="s0")
    return out


def test_shifted_border_is_an_error_at_the_base():
    truth = lambda v: disc(v, 1200, 1200, 700) | disc(v, 2800, 2800, 700)  # noqa: E731
    pred = lambda v: disc(v, 1200, 1200, 500) | disc(v, 2800, 2800, 500)   # noqa: E731  border moved 200 nm into the spine
    o = _diag(pred, truth)
    from src.neuron_model.segmentation.boundary import summarise

    s = summarise(o["profile"], o["true_instances"], o["pred_instances"], o["totals"]).iloc[0]
    assert s["cover_0_100"] < 0.1 and s["cover_400_800"] > 0.95
    assert s["false_area_frac"] == 0 and s["near_error_share"] > 0.9
    assert s["cover_base"] < 0.2 and s["cover_rest"] > 0.9 and s["missed_share"] == 0


def test_missed_and_spurious_spines_are_far_from_the_border():
    truth = lambda v: disc(v, 1200, 1200, 500) | disc(v, 2800, 2800, 500)  # noqa: E731
    pred = lambda v: disc(v, 1200, 1200, 500) | disc(v, 3000, 800, 300)    # noqa: E731  one missed, one spurious
    o = _diag(pred, truth)
    from src.neuron_model.segmentation.boundary import summarise

    s = summarise(o["profile"], o["true_instances"], o["pred_instances"], o["totals"]).iloc[0]
    assert s["missed_share"] == 0.5 and s["near_error_share"] < 0.5
    assert s["false_inst_per_100um2"] > 0 and s["cover_base"] > 0.4


def test_bootstrap_over_neurons_and_pairs():
    v, f = grid(41)
    frames = {"profile": [], "true_instances": [], "pred_instances": [], "totals": []}
    for n in range(4):
        truth = disc(v, 800 + 50 * n, 1000, 400)
        s = {"vertices": v, "faces": f, "vertex_label": truth.astype(int)}
        o = sample_diagnostics(s, {"A": truth, "B": disc(v, 800 + 50 * n, 1000, 250)})
        for k in frames:
            frames[k].append(o[k].assign(neuron_id=f"n{n}", path=f"s{n}"))
    frames = {k: pd.concat(x, ignore_index=True) for k, x in frames.items()}
    res = bootstrap(frames, n_boot=50, pairs=[("A", "B")])
    a = res["summary"].set_index("predictor").loc["A"]
    assert abs(a["cover_base"] - 1) < 1e-9
    d = res["pairs"].set_index("metric").loc["cover_base"]
    assert d["diff"] > 0.5 and d["lo"] > 0


# ---------------------------------------------------------------- moving the predicted border (border_calibration.py)
def test_shift_border_moves_the_base_both_ways_and_keeps_zero():
    from src.neuron_model.segmentation.boundary import shift_border

    v, f = grid()
    pred = disc(v, 2000, 2000, 600)
    sd = signed_border_distance(edge_graph(v, f), pred)
    assert (shift_border(pred, sd, 0.0) == pred).all()
    inner, outer = shift_border(pred, sd, 200.0), shift_border(pred, sd, -200.0)
    assert inner.sum() < pred.sum() < outer.sum() and (inner <= pred).all() and (pred <= outer).all()
    # about a 200 nm ring removed / added (grid metric: within one grid step)
    r_in = np.hypot(v[inner, 0] - 2000, v[inner, 1] - 2000).max()
    r_out = np.hypot(v[outer, 0] - 2000, v[outer, 1] - 2000).max()
    assert 330 <= r_in <= 450 and 750 <= r_out <= 870
    # a predicted spine shallower than delta disappears
    small = disc(v, 2000, 2000, 120)
    assert not shift_border(small, signed_border_distance(edge_graph(v, f), small), 200.0).any()


def test_cross_fitted_delta_recovers_a_systematic_border_offset(tmp_path):
    """Predictor = truth widened by 150 nm into the shaft on every sample: the chosen delta is ~150 nm on every fold and
    the held-out IoU rises to ~1, while the honest predictor keeps delta 0."""
    from src.neuron_model.segmentation.border_calibration import border_rows, cross_fit, paired_against_zero
    from src.neuron_model.segmentation.samples import save_sample

    v, f = grid(61)
    rng = np.random.default_rng(0)
    paths, neurons, wide, exact = [], [], {}, {}
    for i in range(12):
        cx, cy = rng.uniform(800, 2200, 2)
        truth = disc(v, cx, cy, 500)
        p = save_sample(tmp_path / f"s{i}.npz", v, f, truth.astype(int), {"i": i})
        paths.append(str(p))
        neurons.append(f"n{i // 2}")
        wide[str(p)] = disc(v, cx, cy, 650)
        exact[str(p)] = truth
    rows = border_rows(paths, neurons, {"wide": wide, "exact": exact}, ["vertex_label"], deltas=[-100.0, 0.0, 50.0, 100.0, 150.0, 200.0])
    cf = cross_fit(rows, "wide", "vertex_label", "iou_spine", k=2, seed=1)
    assert all(d in (100.0, 150.0, 200.0) for d in cf["fold_deltas"].values()) and cf["delta_all"] in (100.0, 150.0, 200.0)
    p = paired_against_zero(cf["crossfit_rows"], rows, "wide", n_boot=200).set_index("metric")
    assert p.loc["iou_spine", "value"] > 0.9 > p.loc["iou_spine", "value_zero"] and p.loc["iou_spine", "lo"] > 0
    assert cross_fit(rows, "exact", "vertex_label", "iou_spine", k=2, seed=1)["delta_all"] == 0.0


def test_shifted_predictor_in_the_evaluation_matches_shift_border(tmp_path):
    """``evaluate.shifted_predictions`` = ``shift_border`` per sample; the delta is read from a number or chosen.json;
    a 150 nm wide predictor shifted by the calibrated delta scores better than unshifted by the same evaluation code."""
    import json

    from src.neuron_model.segmentation.boundary import shift_border
    from src.neuron_model.segmentation.evaluate import border_delta, bootstrap_summary, per_sample_rows, shifted_predictions
    from src.neuron_model.segmentation.samples import save_sample

    v, f = grid(61)
    paths, neurons, wide = [], [], {}
    for i, (cx, cy) in enumerate([(1000, 1000), (1500, 1200), (2000, 1800), (1200, 2000)]):
        truth = disc(v, cx, cy, 500)
        p = str(save_sample(tmp_path / f"s{i}.npz", v, f, truth.astype(int), {"i": i}))
        paths.append(p)
        neurons.append(f"n{i}")
        wide[p] = disc(v, cx, cy, 650)
    (tmp_path / "chosen.json").write_text(json.dumps({"chosen": {"S": {"delta_all": 150.0, "fold_deltas": {"0": 150.0}}}}), encoding="utf-8")
    assert border_delta("150", "S") == 150.0
    assert border_delta(str(tmp_path / "chosen.json"), "S") == 150.0
    assert border_delta(str(tmp_path / "chosen.json") + "#S", "other") == 150.0
    shifted = shifted_predictions(paths, wide, 150.0)
    for p in paths:
        assert (shifted[p] == shift_border(wide[p], signed_border_distance(edge_graph(v, f), wide[p]), 150.0)).all()
    rows = per_sample_rows(paths, neurons, {"S": wide, "S_b": shifted}, ["vertex_label"])
    s = bootstrap_summary(rows, n_boot=50).set_index(["predictor", "metric"])["value"]
    assert s[("S_b", "iou_spine")] > 0.9 > s[("S", "iou_spine")]
