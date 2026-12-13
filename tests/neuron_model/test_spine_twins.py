"""Spine twins of the evaluation protocol v2 (src/neuron_model/spine_generation/twins.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.neuron_model.spine_generation import twins as tw


def _spines():
    rows = []
    for n, (ds, count, ctype) in {"minnie65:a": ("minnie65", 50, "23P"), "minnie65:b": ("minnie65", 12, "BC"),
                                  "h01:neuron_7": ("h01", 40, "PYRAMIDAL"), "minnie65:c": ("minnie65", 20, "4P")}.items():
        for i in range(count):
            rows.append({"dataset": ds, "neuron_id": n, "limb_id": i % 3, "branch_id": i % 5, "spine_id": f"spine_{i:03d}", "cell_type": ctype,
                         "cell_type_binary": "inhibitory" if ctype == "BC" else "excitatory", "compartment": "basal" if i % 3 else "apical"})
    return pd.DataFrame(rows)


def test_twin_list_is_capped_per_neuron_and_stable():
    s = _spines()
    lst = tw.make_twin_list(s, ["a", "b", "neuron_7"], per_neuron=30, seed=3)
    counts = lst.groupby("neuron_id").size().to_dict()
    assert counts == {"h01:neuron_7": 30, "minnie65:a": 30, "minnie65:b": 12}      # c is not in the part
    assert list(lst["twin_id"]) == list(range(len(lst)))
    # the list of a neuron does not depend on the other neurons of the part
    alone = tw.make_twin_list(s, ["a"], per_neuron=30, seed=3)
    pd.testing.assert_frame_equal(alone.drop(columns="twin_id").reset_index(drop=True),
                                  lst[lst["neuron_id"] == "minnie65:a"].drop(columns="twin_id").reset_index(drop=True))
    assert not tw.make_twin_list(s, ["a"], per_neuron=30, seed=4).equals(alone)


def test_conditions_follow_the_neuron():
    lst = tw.make_twin_list(_spines(), ["b", "neuron_7"], per_neuron=5)
    cond = tw.twin_conditions(lst, ["species", "source", "cell_type_binary", "cell_type"])
    assert list(cond.columns) == ["species", "source", "cell_type_binary", "cell_type"]
    h = cond[lst["dataset"] == "h01"].iloc[0]
    assert (h["species"], h["source"], h["cell_type"]) == ("human", "h01", "PYRAMIDAL")
    assert set(cond.loc[lst["neuron_id"] == "minnie65:b", "cell_type_binary"]) == {"inhibitory"}


def test_choose_first_accepted_candidate():
    cand = pd.DataFrame({"twin_id": [0, 0, 0, 1, 1, 2, 2], "candidate": [0, 1, 2, 0, 1, 0, 1]})
    a = np.array([0.0, 1.0, 1.0, 1.0, 1.0, 0.0, np.nan])
    out = tw.choose_accepted(cand, a, seed=0).set_index("twin_id")
    assert out.loc[0, "chosen_candidate"] == 1 and out.loc[0, "n_tried"] == 2
    assert out.loc[1, "chosen_candidate"] == 0 and out.loc[1, "n_tried"] == 1
    assert np.isnan(out.loc[2, "chosen_candidate"]) and out.loc[2, "n_tried"] == 2
    # reproducible draws
    pd.testing.assert_frame_equal(tw.choose_accepted(cand, np.full(7, 0.5), seed=1), tw.choose_accepted(cand, np.full(7, 0.5), seed=1))


def test_selectors_per_type_and_fallback():
    rng = np.random.default_rng(0)
    from src.neuron_model.spine_generation.evaluation.density_ratio import METRICS

    def frame(n, shift, ctype):
        x = np.exp(rng.normal(0, 0.3, size=(n, len(METRICS))) + shift)
        f = pd.DataFrame(x, columns=list(METRICS))
        f["cell_type_binary"] = ctype
        return f

    real = pd.concat([frame(600, 0.0, "excitatory"), frame(600, -0.3, "inhibitory")], ignore_index=True)
    gen = pd.concat([frame(600, 0.25, "excitatory"), frame(600, -0.05, "inhibitory")], ignore_index=True)
    sel = tw.fit_selectors(real, gen, by="cell_type_binary", seed=0)
    assert set(sel) == {None, "excitatory", "inhibitory"}
    ev = pd.concat([frame(400, 0.25, "excitatory"), frame(5, 0.0, "unknown_type")], ignore_index=True)
    ev.loc[0, METRICS[0]] = np.nan                      # cannot be scored -> mean acceptance of its selector
    a = tw.score_with(sel, ev, "cell_type_binary")
    assert np.isfinite(a).all() and a[0] == pytest.approx(sel["excitatory"].mean_accept_)
    # the selector prefers the generated spines that look real: accepted ones are smaller on average
    big = ev.iloc[1:400]
    assert np.average(np.log(big[METRICS[1]]), weights=a[1:400]) < np.log(big[METRICS[1]]).mean()


def test_twin_noise_does_not_depend_on_batching():
    torch = pytest.importorskip("torch")
    from src.neuron_model.spine_generation.models.spine_mogen.infer import generate_point_clouds

    class Zero(torch.nn.Module):
        def forward(self, y, t, cond=None):
            return torch.zeros_like(y)

    kw = dict(n_points=16, coord_scale=1.0, n_steps=2, schedule="mogen_cosine", seed=5, device="cpu")
    idx = tw.noise_index(np.array([3, 3, 7]), np.array([0, 1, 0]), 4)
    assert list(idx) == [3, 100_003, 7]
    assert list(tw.noise_index(np.array([3, 7]), np.array([0, 0]), 1)) == [3, 7]           # candidate 0 does not depend on K
    assert list(tw.noise_index(np.array([3]), np.array([1]), 8)) == [100_003]               # nor does any other candidate
    with pytest.raises(ValueError):
        tw.noise_index(np.array([0]), np.array([0]), 11)
    with pytest.raises(ValueError):
        tw.noise_index(np.array([tw.CANDIDATE_STRIDE]), np.array([0]), 1)
    cond = np.eye(3, 4, dtype=np.float32)
    a = generate_point_clouds(Zero(), n_samples=3, batch_size=2, cond=cond, sample_indices=idx, **kw)
    b = generate_point_clouds(Zero(), n_samples=1, batch_size=1, cond=cond[2:], sample_indices=idx[2:], **kw)
    plain = generate_point_clouds(Zero(), n_samples=8, batch_size=8, **kw)
    assert np.allclose(a[2], b[0]) and np.allclose(a[0], plain[3]) and np.allclose(a[2], plain[7])


def test_match_manifest_links_twin_list_and_manifest_formats():
    from src.neuron_model.spine_generation.twins import match_manifest

    twins = pd.DataFrame({"twin_id": [0, 1, 2], "dataset": ["minnie65", "h01", "minnie65"],
                          "raw_neuron_id": ["864691134886335738", "neuron_546925828", "864691134886335738"],
                          "limb_id": [3, 0, 3], "branch_id": [12.0, 1.0, 99.0], "spine_id": ["spine_007", "spine_003", "spine_001"]})
    manifest = pd.DataFrame({"dataset": ["minnie65", "H01_Seg", "minnie65"],
                             "neuron_id": ["864691134886335738", "neuron_546925828", "864691134886335738"],
                             "limb_id": ["limb_003", "limb_000", "limb_003"], "branch_id": ["branch_012", "branch_001", "branch_012"],
                             "spine_id": ["spine_007", "spine_003", "spine_008"], "spine_key": ["a", "b", "c"],
                             "pointcloud_8192_path": ["pa", "pb", "pc"], "local_sealed_mesh_path": ["ma", "mb", "mc"]})
    out = match_manifest(twins, manifest)
    assert list(out["twin_id"]) == [0, 1, 2]
    assert list(out["pointcloud_8192_path"].iloc[:2]) == ["pa", "pb"]
    assert pd.isna(out["pointcloud_8192_path"].iloc[2])      # listed spine absent from the manifest: kept, not dropped


def test_sample_integrity_check_finds_truncated_and_empty_files(tmp_path):
    import trimesh
    from src.neuron_model.spine_generation.experiment.artifacts import write_json, write_mesh_off, write_pointcloud_ply
    from src.neuron_model.spine_generation.twins import check_sample, sample_complete

    def make(name):
        d = tmp_path / name
        write_pointcloud_ply(d / "generated_pointcloud.ply", np.random.default_rng(0).normal(size=(64, 3)))
        mesh = trimesh.creation.icosphere(subdivisions=1)
        write_mesh_off(d / "generated_mesh_raw.off", mesh)
        write_mesh_off(d / "generated_mesh_postprocessed.off", mesh)
        write_json(d / "mesh_validation_postprocessed.json", {"watertight": True})
        return d

    good = make("sample_00000")
    assert sample_complete(good) and check_sample(good) is None

    cut = make("sample_00001")
    off = cut / "generated_mesh_postprocessed.off"
    off.write_bytes(off.read_bytes()[: len(off.read_bytes()) // 2])
    assert sample_complete(cut) and check_sample(cut) is not None

    zeros = make("sample_00002")
    ply = zeros / "generated_pointcloud.ply"
    ply.write_bytes(b"\x00" * len(ply.read_bytes()))
    assert check_sample(zeros) is not None

    no_json = make("sample_00003")
    (no_json / "mesh_validation_postprocessed.json").unlink()
    assert not sample_complete(no_json) and check_sample(no_json) is not None

    empty = make("sample_00004")
    (empty / "generated_mesh_postprocessed.off").write_bytes(b"")
    assert not sample_complete(empty)
