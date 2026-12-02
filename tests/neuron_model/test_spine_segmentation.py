"""Spine segmentation pilot (src/neuron_model/segmentation): labels, operators, metrics, DiffusionNet on synthetic branches."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("manifold3d")
import trimesh

from src.neuron_model.segmentation.metrics import evaluate_prediction, instance_scores, instances_from_mask, pool_scores, vertex_adjacency
from src.neuron_model.segmentation.operators import compute_operators, hks
from src.neuron_model.segmentation.samples import attach_synapses, face_to_vertex_labels, load_sample, save_sample, submesh_vertex_labels, synthetic_sample

from test_branch_assembly import _spine, _trunk  # noqa: E402  (tests dir is on sys.path under pytest)


def _assembly(tmp_path, n=3):
    from src.neuron_model.branch_assembly import AssemblyConfig, SpinePool, assemble_branch

    pool = SpinePool.from_meshes([("a", _spine()), ("b", _spine(neck_r=80, neck_len=800, head_r=250))])
    out = tmp_path / "assembly"
    (out / "meshes").mkdir(parents=True)
    (out / "labels").mkdir()
    rows = []
    for i in range(n):
        rng = np.random.default_rng(i)
        s = np.sort(rng.uniform(600, 5400, 4))
        s = s[np.r_[True, np.diff(s) > 700]]
        res = assemble_branch(_trunk(), s, rng.uniform(-3, 3, len(s)), pool, AssemblyConfig(seed=i))
        trimesh.Trimesh(res.vertices, res.faces, process=False).export(out / "meshes" / f"branch_{i:05d}.ply")
        np.savez_compressed(out / "labels" / f"branch_{i:05d}.npz", face_label=res.face_labels)
        rows.append({"branch_index": i, "status": res.branch["status"], "labels_path": f"labels/branch_{i:05d}.npz"})
    pd.DataFrame(rows).to_parquet(out / "assembly_branches.parquet", index=False)
    return out


def test_face_to_vertex_labels_takes_the_larger_area():
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]])
    lab = face_to_vertex_labels(5, faces, np.array([1, 2, -1]), np.array([1.0, 3.0, 9.0]))
    assert lab.tolist() == [2, 1, 2, 2, -1]  # vertex 0: label 2 has the larger area; vertex 4 has only an unknown face


def test_submesh_labels_and_synapse_attachment(tmp_path):
    big = trimesh.creation.icosphere(2, 1000.0)
    piece = trimesh.Trimesh(big.vertices[big.faces[:10]].reshape(-1, 3), np.arange(30).reshape(10, 3), process=False)
    piece.export(tmp_path / "spine_000.off")
    r = submesh_vertex_labels(big.vertices, [tmp_path / "spine_000.off"])
    assert r["n_unmatched"] == 0 and r["labels"].max() == 1 and (r["labels"] > 0).sum() == len(np.unique(big.faces[:10]))
    a = {"vertices": big.vertices}
    b = {"vertices": big.vertices + [5000.0, 0, 0]}
    counts = attach_synapses([a, b], np.array([[1000.0, 0, 0], [6000.0, 0, 0], [9e4, 0, 0]]), np.array([1, 0, 1]))
    assert counts == [1, 1] and a["synapse_spine"].tolist() == [1] and b["synapse_spine"].tolist() == [0]  # the far point is dropped


def test_missing_neurd_folder_is_an_empty_labelling(tmp_path):
    """spines_neurd/ exists only where NEURD found spines: its absence is an empty second labelling (chain AX4, 2026-12-02),
    both for new exports and for samples exported before the fix (no vertex_label_alt in the file)."""
    from src.neuron_model.segmentation.samples import real_branch_sample

    big = trimesh.creation.icosphere(2, 1000.0)
    b = tmp_path / "limb_000" / "branch_000"
    (b / "spines").mkdir(parents=True)
    big.export(b / "branch_mesh.off")
    trimesh.Trimesh(big.vertices[big.faces[:10]].reshape(-1, 3), np.arange(30).reshape(10, 3), process=False).export(b / "spines" / "spine_000.off")
    s = real_branch_sample(b)
    assert s["vertex_label_alt"].shape == (len(big.vertices),) and s["vertex_label_alt"].max() == 0 and s["meta"]["alt_requested"]
    assert "vertex_label_alt" not in real_branch_sample(b, alt="") and real_branch_sample(b, alt="")["meta"]["alt_requested"] is False
    old_meta = {k: v for k, v in s["meta"].items() if k not in ("alt_requested", "alt_label_source", "n_spines_alt")}
    p = save_sample(tmp_path / "old.npz", s["vertices"], s["faces"], s["vertex_label"], old_meta)
    assert load_sample(p)["vertex_label_alt"].max() == 0
    p = save_sample(tmp_path / "synthetic.npz", s["vertices"], s["faces"], s["vertex_label"], {"source": "synthetic", "label_source": "provenance"})
    assert "vertex_label_alt" not in load_sample(p)


def test_instance_metrics_and_hungarian_matching():
    plane = trimesh.creation.box(extents=[10, 1, 1]).subdivide().subdivide()
    adj = vertex_adjacency(len(plane.vertices), plane.faces)
    true = np.zeros(len(plane.vertices), int)
    x = plane.vertices[:, 0]
    true[x < -3] = 1
    true[x > 3] = 2
    w = np.ones(len(true))
    pred_inst = instances_from_mask(true > 0, adj, min_vertices=1)
    s = instance_scores(pred_inst, true, w)
    assert s["tp"] == 2 and s["f1"] == 1.0
    half = instances_from_mask(x < -3, adj, min_vertices=1)  # one spine found, one missed
    s = instance_scores(half, true, w)
    assert s["tp"] == 1 and s["precision"] == 1.0 and s["recall"] == 0.5
    sample = {"faces": plane.faces, "vertices": plane.vertices, "vertex_label": true,
              "synapse_xyz": np.array([[-4.5, 0, 0], [0.0, 0, 0]]), "synapse_spine": np.array([1, 0])}
    r = evaluate_prediction(true > 0, sample, w, adjacency=adj, min_vertices=1)
    assert r["iou_spine"] == 1.0 and r["syn_spine_hit"] == 1 and r["syn_shaft_hit"] == 0
    pooled = pool_scores([r, r])
    assert pooled["syn_recall"] == 1.0 and pooled["syn_false_rate"] == 0.0 and pooled["inst_f1"] == 1.0


def test_hks_is_invariant_to_rotation():
    m = trimesh.creation.capsule(height=2000.0, radius=300.0, count=[16, 16])
    ops = compute_operators(m.vertices, m.faces, k_eig=24)
    rot = trimesh.transformations.random_rotation_matrix(np.random.default_rng(0).random(3))[:3, :3]
    ops_r = compute_operators(m.vertices @ rot.T, m.faces, k_eig=24)
    t = np.geomspace(1e-3, 1.0, 6)
    assert np.allclose(hks(ops["evals"], ops["evecs"], t), hks(ops_r["evals"], ops_r["evecs"], t), atol=1e-3)


def test_diffusionnet_learns_spines_on_synthetic_branches(tmp_path):
    torch = pytest.importorskip("torch")
    from src.neuron_model.segmentation.train import build, evaluate_set, make_loss_fn

    asm = _assembly(tmp_path, n=3)
    rows = []
    for i in range(3):
        s = synthetic_sample(asm, i, {"neuron_id": "syn", "branch": f"b{i}", "split": "train"})
        assert set(np.unique(s["vertex_label"])) >= {0, 1}  # exact labels: trunk and at least one spine
        p = save_sample(tmp_path / "samples" / f"b{i}.npz", s["vertices"], s["faces"], s["vertex_label"], s["meta"])
        rows.append({"path": p.name, "source": "synthetic", "neuron_id": "syn", "split": "train", "n_vertices": len(s["vertices"]),
                     "n_spines": int(len(np.unique(s["vertex_label"][s["vertex_label"] > 0])))})
    assert json.loads(json.dumps(load_sample(tmp_path / "samples" / "b0.npz")["meta"]))["source"] == "synthetic"
    pd.DataFrame(rows).to_parquet(tmp_path / "samples" / "index.parquet", index=False)
    cfg = {"seed": 0, "data": {"label_key": "vertex_label", "operator_cache": str(tmp_path / "ops"),
                               "train": {"indexes": [str(tmp_path / "samples" / "index.parquet")], "split": "train", "min_spines": 1}},
           "model": {"inputs": ["hks"], "k_eig": 48, "width": 32, "n_blocks": 2}, "evaluation": {"label_keys": ["vertex_label"], "min_instance_vertices": 5}}
    torch.manual_seed(0)
    parts = build(cfg, torch.device("cpu"))
    model, data = parts["model"], parts["train"]
    before = evaluate_set(model, parts["train_eval"], range(3), torch.device("cpu"), cfg, 2.0, ("vertex_label",))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = make_loss_fn(torch.device("cpu"), 2.0)
    model.train()
    items = [data.load(i) for i in range(3)]
    for step in range(150):
        loss, _ = loss_fn(model, items[step % 3], step)
        opt.zero_grad()
        loss.backward()
        opt.step()
    after = evaluate_set(model, parts["train_eval"], range(3), torch.device("cpu"), cfg, 2.0, ("vertex_label",))
    assert after["loss"] < 0.5 * before["loss"]
    assert after["iou_spine"] > 0.8 and after["inst_f1"] > 0.7, after


def test_evaluation_scores_labellings_against_synapses_with_neuron_bootstrap(tmp_path):
    from src.neuron_model.segmentation.evaluate import bootstrap_summary, label_predictions, paired_difference, per_sample_rows

    asm = _assembly(tmp_path, n=3)
    paths, neurons = [], []
    for i in range(3):
        s = synthetic_sample(asm, i)
        lab = s["vertex_label"]
        spine_v = s["vertices"][lab > 0][:4]
        trunk_v = s["vertices"][lab == 0][:4]
        alt = np.where(lab > 0, 0, lab)  # a labelling that misses every spine
        p = save_sample(tmp_path / "ev" / f"b{i}.npz", s["vertices"], s["faces"], lab, s["meta"], vertex_label_alt=alt,
                        synapse_xyz=np.vstack([spine_v, trunk_v]), synapse_spine=np.r_[np.ones(len(spine_v)), np.zeros(len(trunk_v))].astype(np.int8))
        paths.append(str(p))
        neurons.append(f"n{i % 2}")
    preds = {"good": label_predictions(paths, "vertex_label"), "none": label_predictions(paths, "vertex_label_alt")}
    rows = per_sample_rows(paths, neurons, preds, ["vertex_label", "synapse"], operator_cache=str(tmp_path / "ops"), k_eig=16, min_vertices=5)
    summ = bootstrap_summary(rows, n_boot=50)
    get = lambda pred, ref, m: float(summ[(summ.predictor == pred) & (summ.reference == ref) & (summ.metric == m)]["value"].iloc[0])
    assert get("good", "synapse", "syn_recall") == 1.0 and get("good", "synapse", "syn_false_rate") == 0.0
    assert get("none", "synapse", "syn_recall") == 0.0 and get("good", "vertex_label", "iou_spine") == 1.0
    pairs = paired_difference(rows, "good", "none", n_boot=50)
    d = pairs[(pairs.reference == "synapse") & (pairs.metric == "syn_recall")].iloc[0]
    assert d["diff"] == 1.0 and d["lo"] == 1.0 and d["n_neurons"] == 2


def test_label_transfer_to_a_coarser_mesh(tmp_path):
    """Remeshing is pymeshlab (Windows); the label transfer is checked here with a coarser re-triangulation of the same shape."""
    from src.neuron_model.segmentation.samples import transfer_face_labels

    fine = trimesh.creation.icosphere(5, 1000.0)
    lab = (fine.triangles_center[:, 2] > 300.0).astype(np.int32)  # a cap = "spine"
    coarse = trimesh.creation.icosphere(3, 1000.0)
    got = transfer_face_labels(fine.vertices, fine.faces, lab, coarse.triangles_center)
    want = (coarse.triangles_center[:, 2] > 300.0).astype(np.int32)
    assert (got != want).mean() < 0.03  # only faces straddling the boundary can differ


def test_parametric_spines_match_the_real_sizes_and_assemble():
    from src.neuron_model.branch_assembly import AssemblyConfig, SpinePool, assemble_branch
    from src.neuron_model.segmentation.parametric_spines import head_radius, sample_parametric_pool

    assert head_radius(1000.0, 1e9, 50.0) == 500.0  # infeasible volume -> clipped to L / 2
    rng = np.random.default_rng(0)
    table = pd.DataFrame({"Length": rng.uniform(600, 1800, 30), "Volume": rng.uniform(2e7, 1.2e8, 30), "JunctionArea": rng.uniform(5e3, 4e4, 30)})
    pool = sample_parametric_pool(table, 8, seed=1)
    for mesh, p in pool:
        assert mesh.is_watertight and p["head_radius_nm"] >= p["neck_radius_nm"]
        ext = mesh.vertices[:, 1].max() - mesh.vertices[:, 1].min()
        assert abs(ext - (p["length_nm"])) < 0.05 * p["length_nm"] + 5  # length along +y (incl. the 20 nm sunk base)
        assert abs(p["volume_mesh_nm3"] / p["volume_target_nm3"] - 1) < 0.35  # tessellated sphere + overlap
    sp = SpinePool.from_meshes([(f"p{i}", m) for i, (m, _) in enumerate(pool)])
    res = assemble_branch(_trunk(), np.array([1500.0, 3500.0]), np.array([0.0, 2.0]), sp, AssemblyConfig(seed=1))
    assert res.branch["n_spines_placed"] >= 1 and set(np.unique(res.face_labels)) >= {0, 1}


def test_denspine_crop_becomes_a_closed_labelled_mesh(tmp_path):
    """A DenSpineEM-like solid cloud (voxels of a cylinder + a ball, nm, axis order z, y, x, a third of the voxels kept)."""
    from src.neuron_model.segmentation.external import denspine_crop_sample

    rng = np.random.default_rng(0)
    g = np.stack(np.meshgrid(np.arange(-800, 800, 30.0), np.arange(-800, 1400, 8.0), np.arange(0, 5000, 8.0), indexing="ij"), -1).reshape(-1, 3)  # z, y, x
    trunk = (g[:, 0] ** 2 + g[:, 1] ** 2) < 400.0 ** 2
    head = ((g[:, 0]) ** 2 + (g[:, 1] - 950.0) ** 2 + (g[:, 2] - 2500.0) ** 2) < 300.0 ** 2
    neck = (g[:, 0] ** 2 + (g[:, 2] - 2500.0) ** 2 < 80.0 ** 2) & (g[:, 1] > 350) & (g[:, 1] < 700)
    keep = (trunk | head | neck) & (rng.random(len(g)) < 1 / 3)
    lab = np.where(trunk[keep], 0, 5).astype(np.uint16)
    np.savez(tmp_path / "0.npz", pc=g[keep].astype(np.int64), label=lab, trunk_id=np.array(1), trunk_pc=np.array([[0, 0, x] for x in range(0, 5000, 100)], float))
    s = denspine_crop_sample(tmp_path / "0.npz", "mouse", n_eval_points=5000)
    m = trimesh.Trimesh(s["vertices"], s["faces"], process=False)
    assert m.is_watertight and m.volume > 0
    vl = s["vertex_label"]
    assert set(np.unique(vl)) == {0, 5} and 0.05 < (vl == 5).mean() < 0.5
    near_head = np.linalg.norm(s["vertices"] - [2500.0, 950.0, 0.0], axis=1) < 250.0  # (x, y, z) after the axis swap
    assert (vl[near_head] == 5).all()


@pytest.mark.parametrize("mode", ["exact", "confocal"])
def test_spinetool2_volumes_have_true_shaft_and_spines(tmp_path, mode):
    pytest.importorskip("tifffile")
    from src.neuron_model.segmentation.volumes import labelled_volumes, write_item

    asm = _assembly(tmp_path, n=1)
    m = trimesh.load(asm / "meshes" / "branch_00000.ply", process=False, force="mesh")
    lab = np.load(asm / "labels" / "branch_00000.npz")["face_label"]
    vol = labelled_volumes(m.vertices, m.faces, lab, mode=mode, seed=0)
    z, y, x = vol["mask"].shape
    assert x > y >= z  # the branch lies in the imaging plane, the optical axis (z) across it
    true_vol = (vol["shaft"].sum() + vol["spine"].sum()) * np.prod(vol["scale_um"]) * 1e9  # nm^3
    assert abs(true_vol / m.volume - 1) < 0.1  # voxelised truth keeps the mesh volume
    assert vol["spine"].sum() > 0 and not (vol["shaft"] & vol["spine"]).any()
    assert len(np.unique(vol["instances"][vol["spine"] > 0])) == len(np.unique(lab[lab > 0]))
    if mode == "exact":
        assert (vol["mask"] == ((vol["shaft"] | vol["spine"]) > 0)).all()
    entry = write_item(vol, tmp_path / "items" / "b0", "b0")
    assert entry["scale"] == vol["scale_um"] and Path(entry["spine_mask"]).exists() and entry["shaft_vsot"].endswith("vsot_dendrite.tif")


def test_operator_cache_keeps_same_named_samples_of_different_neurons_apart(tmp_path):
    """Chain AX5a (2026-12-02): in a flat cache folder the real samples of different neurons share the file name
    ``limb_000__branch_000``; the cache must not hand the operators of one mesh to another."""
    from src.neuron_model.segmentation.operators import operators_for

    small, big = trimesh.creation.icosphere(1, 1000.0), trimesh.creation.icosphere(3, 1000.0)
    cache = tmp_path / "ops"
    a = operators_for(tmp_path / "n1" / "limb_000__branch_000.npz", small.vertices, small.faces, 16, cache)
    b = operators_for(tmp_path / "n2" / "limb_000__branch_000.npz", big.vertices, big.faces, 16, cache)
    assert len(a["mass"]) == len(small.vertices) and len(b["mass"]) == len(big.vertices)
    assert len(list(cache.glob("*.npz"))) == 2
    again = operators_for(tmp_path / "n1" / "limb_000__branch_000.npz", small.vertices, small.faces, 16, cache)  # from the cache
    assert again["gradX"].shape == (len(small.vertices),) * 2 and np.allclose(again["evals"], a["evals"])
    other = operators_for(tmp_path / "n1" / "limb_000__branch_000.npz", big.vertices, big.faces, 16, cache)  # same name, other mesh
    assert len(other["mass"]) == len(big.vertices)
