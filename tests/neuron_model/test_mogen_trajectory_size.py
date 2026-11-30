"""Energy-distance size penalty on the sampling trajectory (flow.trajectory_size_loss, train.make_loss_fn with flow.size_energy)."""

import torch

from src.neuron_model.spine_generation.models.spine_mogen.flow import (
    SizeReference,
    energy_distance_terms,
    sample_midpoint,
    sample_with_grad,
    size_stats,
    trajectory_size_loss,
)


class _Field(torch.nn.Module):
    """dx/dt = (a + b t) x: a smooth field with two parameters; the end point of the sampler is x_0 times a factor."""

    def __init__(self, a=0.8, b=0.0):
        super().__init__()
        self.a = torch.nn.Parameter(torch.tensor(float(a)))
        self.b = torch.nn.Parameter(torch.tensor(float(b)))

    def forward(self, x, t, cond=None):
        return (self.a + self.b * t.view(-1, 1, 1)) * x


def test_sampler_with_grad_matches_the_generation_sampler():
    m = _Field(0.5, 0.3)
    x0 = torch.randn(3, 200, 3)
    with torch.no_grad():
        a = sample_with_grad(m, x0, n_steps=12)
    b = sample_midpoint(m, x0, n_steps=12)
    assert torch.allclose(a, b, atol=1e-6)


def test_checkpointed_gradients_equal_plain_ones_and_truncation_drops_early_steps():
    x0 = torch.randn(2, 100, 3)
    grads = []
    for ckpt in (True, False):
        m = _Field(0.5, 0.3)
        sample_with_grad(m, x0, n_steps=8, checkpoint=ckpt).pow(2).mean().backward()
        grads.append(torch.stack([m.a.grad, m.b.grad]))
    assert torch.allclose(grads[0], grads[1], rtol=1e-5)
    m = _Field(0.5, 0.3)
    sample_with_grad(m, x0, n_steps=8, grad_steps=2).pow(2).mean().backward()
    assert 0 < m.a.grad.abs() < grads[1][0].abs()  # only the last 2 steps carry the gradient


def test_energy_distance_sees_the_spread_not_only_the_mean():
    torch.manual_seed(0)
    ref = SizeReference(torch.randn(4000, 2), ("radial", "axial"))
    same = torch.randn(400, 2)
    narrow = 0.2 * torch.randn(400, 2)  # same mean, collapsed spread: what the mean penalty of AQ allowed
    shifted = torch.randn(400, 2) + 0.5
    ed = {k: float(ref.energy_distance(v)) for k, v in {"same": same, "narrow": narrow, "shifted": shifted}.items()}
    assert abs(ed["same"]) < 0.02 and ed["narrow"] > 0.1 and ed["shifted"] > 0.1
    assert float(energy_distance_terms(same[:2], ref.z)) == float(energy_distance_terms(same[:2], ref.z))


def test_penalty_moves_the_sampler_size_to_the_reference():
    torch.manual_seed(1)
    names = ("radial", "axial")
    real = torch.randn(64, 300, 3) * 0.4  # real clouds ~ 0.4 x noise size
    ref = SizeReference(size_stats(real.double(), names).float(), names)
    m = _Field(0.0, 0.0)
    opt = torch.optim.Adam(m.parameters(), lr=0.05)
    gap0 = trajectory_size_loss(m, ref, n_gen=8, n_points=300, n_steps=6, generator=torch.Generator().manual_seed(0))[1]["size_gap_radial"]
    for _ in range(150):
        loss, _ = trajectory_size_loss(m, ref, n_gen=8, n_points=300, n_steps=6)
        opt.zero_grad()
        loss.backward()
        opt.step()
    gap1 = trajectory_size_loss(m, ref, n_gen=8, n_points=300, n_steps=6, generator=torch.Generator().manual_seed(0))[1]["size_gap_radial"]
    assert gap0 > 0.8 and abs(gap1) < 0.1


def test_loss_fn_balances_the_penalty_gradient(fake_dataset):
    from src.neuron_model.spine_generation.data.datasets import make_loader
    from src.neuron_model.spine_generation.data.index import load_spine_index
    from src.neuron_model.spine_generation.data.splits import build_group_split
    from src.neuron_model.spine_generation.models.spine_mogen.train import (
        build_model,
        build_size_reference,
        make_loss_fn,
        make_validate_fn,
        point_cloud_datasets,
        size_reference_settings,
    )

    tiny = {"point_dim": 16, "latent_dim": 32, "n_latents": 8, "n_blocks": 1, "n_subblocks": 1, "n_heads": 4, "k_nn": 4, "coord_dim": 3, "cond_dim": 6}
    data = {"n_points": 2048, "coord_scale": 1e-2, "jitter_std": 1.0, "batch_size": 4, "subsample_points": 256}
    flow = {"time_schedule": "mogen_cosine", "inference_schedule": "mogen_cosine", "inference_steps": 3,
            "size_energy": {"ratio": 0.5, "every": 2, "n_gen": 3, "n_steps": 3, "n_ref": 8},
            "size_sample_monitor": {"n_samples": 4, "batch": 2}}
    frame = load_spine_index([fake_dataset / "manifest.parquet"]).frame
    index = load_spine_index([fake_dataset / "manifest.parquet"]).with_split(build_group_split(frame, seed=1))
    train_ds, val_ds = point_cloud_datasets(index, data)
    settings = size_reference_settings(flow)
    ref = build_size_reference(train_ds, stats=settings["stats"], n_ref=settings["n_ref"], seed=0)
    torch.manual_seed(0)
    model = build_model({"init": "random", "architecture": tiny})
    batch = next(iter(make_loader(train_ds, batch_size=4, shuffle=True, seed=0)))
    loss_fn = make_loss_fn(flow, torch.device("cpu"), size_reference=ref, accumulation_steps=4, n_points=256)
    loss, metrics = loss_fn(model, batch, 0)
    assert {"size_ed", "size_gap_radial", "size_lambda", "size_grad_fm", "size_grad_energy"} <= set(metrics)
    assert abs(metrics["size_lambda"] * metrics["size_grad_energy"] - 0.5 * 4 * metrics["size_grad_fm"]) < 1e-4 * metrics["size_grad_fm"] * 4
    assert abs(float(loss) - metrics["fm_loss"]) < 1e-6  # the surrogate changes the gradient, not the value
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert "size_ed" not in loss_fn(model, batch, 0)[1]  # once per optimizer step
    assert "size_ed" not in loss_fn(model, batch, 1)[1]  # every 2 steps
    ref_val = build_size_reference(val_ds, stats=settings["stats"], n_ref=8, seed=0)
    val = make_validate_fn(val_ds, flow, torch.device("cpu"), batch_size=2, seed=0, max_batches=1, size_reference=ref, n_points=256,
                           size_reference_val=ref_val)(model, 0)
    assert {"val_sample_size_ed", "val_sample_size_ed_se", "val_sample_gap_radial", "val_sample_gap_axial",
            "val_sample_size_ed_val", "val_sample_size_ed_val_se", "val_sample_gap_val_radial"} <= set(val)
    assert val["val_sample_size_ed_se"] > 0


def test_jackknife_se_shrinks_with_the_sample():
    torch.manual_seed(2)
    ref = SizeReference(torch.randn(3000, 2), ("radial", "axial"))
    se_small = ref.energy_distance_jackknife(torch.randn(16, 2) + 0.3)[1]
    se_large = ref.energy_distance_jackknife(torch.randn(256, 2) + 0.3)[1]
    assert 0 < se_large < se_small


def _fake_run(root, steps, ed, ed_se, val_loss, val_loss_se=0.001, latest=None):
    import json

    import pandas as pd

    (root / "logs").mkdir(parents=True)
    (root / "checkpoints").mkdir()
    (root / "training_curves").mkdir()
    with open(root / "logs" / "metrics_val.jsonl", "w") as fd:
        for st, e in zip(steps, ed):
            fd.write(json.dumps({"step": st, "val_sample_size_ed_val": e, "val_sample_size_ed_val_se": ed_se}) + "\n")
    for st in steps[1:]:
        (root / "checkpoints" / f"step_{st}.pt").write_bytes(b"")
    (root / "checkpoints" / "index.json").write_text(json.dumps({"latest": {"step": latest or steps[-1]}}))
    pd.DataFrame({"step": steps, "val_loss": val_loss, "val_loss_se": val_loss_se}).to_csv(root / "training_curves" / "curves.csv", index=False)
    return root


def test_selection_rule(tmp_path):
    from src.neuron_model.spine_generation.evaluation.checkpoint_selection import aw_lines, load_run, select_variant

    steps = [0, 1000, 2000, 3000]
    ctrl = load_run("ctrl", _fake_run(tmp_path / "c", steps, [0.20, 0.20, 0.20, 0.20], 0.01, [0.30, 0.299, 0.299, 0.299]))
    # weak: last step good, an earlier step only marginally better -> keep the last
    weak = load_run("w", _fake_run(tmp_path / "w", steps, [0.20, 0.12, 0.10, 0.11], 0.01, [0.30, 0.299, 0.299, 0.300]))
    # strong: lowest distance at step 2000 but its FM loss is worse beyond noise -> not admissible; last step is
    strong = load_run("s", _fake_run(tmp_path / "s", steps, [0.20, 0.08, 0.02, 0.09], 0.01, [0.30, 0.300, 0.320, 0.300]))
    sel = select_variant([weak, strong], ctrl)
    by = {v["label"]: v for v in sel["variants"]}
    assert by["w"]["step"] == 3000 and by["w"]["effective"]
    assert by["s"]["step"] == 3000 and not by["s"]["table"][1]["admissible"]
    assert sel["best"] == "w"  # 0.11 vs 0.09 is a tie within noise -> the weaker penalty
    assert sel["start"]["ed"] == 0.20 and len(aw_lines(sel)) == 2
    # nothing beats the control -> no full evaluation
    none = load_run("n", _fake_run(tmp_path / "n", steps, [0.20, 0.19, 0.19, 0.19], 0.01, [0.30, 0.299, 0.299, 0.299]))
    sel2 = select_variant([none], ctrl)
    assert not sel2["go_full_evaluation"] and aw_lines(sel2) == [] and len(aw_lines(sel2, force=True)) == 2
