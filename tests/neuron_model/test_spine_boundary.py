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
