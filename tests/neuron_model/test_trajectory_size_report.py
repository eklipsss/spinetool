"""Page of chain AV (reports/trajectory_size_report.py) and the per-key averaging of the training log."""

import json

import numpy as np
import pandas as pd
import torch

from src.neuron_model.reports.trajectory_size_report import build_html, build_payload, load_cloud_summary, load_run_data, rescale_old_train_log
from src.neuron_model.spine_generation.evaluation.checkpoint_selection import load_run, select_variant


def make_fake_run(root, *, every, ed0=0.2, ed_end=0.05, seed=0, old_log=True):
    rng = np.random.default_rng(seed)
    (root / "logs").mkdir(parents=True)
    (root / "checkpoints").mkdir()
    (root / "training_curves").mkdir()
    flow = f"flow:\n  size_energy: {{ratio: 1.0, every: {every}}}\n" if every else "flow: {}\n"
    (root / "config.yaml").write_text("name: t\n" + flow)
    steps = list(range(0, 6001, 1000))
    with open(root / "logs" / "metrics_val.jsonl", "w") as fd:
        for k, s in enumerate(steps):
            ed = ed0 + (ed_end - ed0) * k / (len(steps) - 1)
            fd.write(json.dumps({"step": s, "val_sample_size_ed": ed * 0.9, "val_sample_size_ed_se": 0.01, "val_sample_size_ed_val": ed,
                                 "val_sample_size_ed_val_se": 0.012, "val_sample_gap_val_radial": 0.11 * ed / ed0,
                                 "val_sample_gap_val_axial": 0.03, "val_sample_gap_radial": 0.1, "val_sample_gap_axial": 0.02}) + "\n")
    for s in steps[1:]:
        (root / "checkpoints" / f"step_{s}.pt").write_bytes(b"")
    pd.DataFrame({"step": steps, "val_loss": 0.3 + rng.normal(0, 1e-4, len(steps)), "val_loss_se": 0.001,
                  "train_loss": 0.29, "train_loss_se": 0.001}).to_csv(root / "training_curves" / "curves.csv", index=False)
    with open(root / "logs" / "metrics_train.jsonl", "w") as fd:
        for s in range(100, 6001, 100):
            rec = {"step": s, "fm_loss": 0.3, "grad_norm": 0.2}
            if every:
                n_pen = sum(1 for t in range(s - 100, s) if t % every == 0)
                true = {"size_ed": 0.1, "size_grad_fm": 0.25, "size_grad_energy": 5.0, "size_lambda": 0.2}
                rec.update({k: v * (n_pen / 100 if old_log else 1) for k, v in true.items()})
            if not old_log:
                rec["per_key_mean"] = True
            fd.write(json.dumps(rec) + "\n")
    return root


def test_old_logs_are_rescaled_exactly(tmp_path):
    run = make_fake_run(tmp_path / "a", every=8)
    d = load_run_data("traj1", run)
    assert d["rescaled"] and d["penalty_every"] == 8
    assert np.allclose(d["train"]["size_lambda"], 0.2) and np.allclose(d["train"]["size_grad_energy"], 5.0)
    new = load_run_data("traj1", make_fake_run(tmp_path / "b", every=8, old_log=False))
    assert not new["rescaled"] and np.allclose(new["train"]["size_lambda"], 0.2)
    ctrl = load_run_data("ctrl", make_fake_run(tmp_path / "c", every=None))
    assert ctrl["penalty_every"] is None and ctrl["train"]["size_lambda"] is None
    assert rescale_old_train_log(pd.DataFrame(), 8).empty


def test_page_builds(tmp_path):
    runs = {"traj1": make_fake_run(tmp_path / "t1", every=8, ed_end=0.04), "traj3": make_fake_run(tmp_path / "t3", every=8, ed_end=0.03, seed=1),
            "ctrl": make_fake_run(tmp_path / "c", every=None, ed_end=0.19, seed=2)}
    sel = json.loads(json.dumps(select_variant([load_run("traj1", runs["traj1"]), load_run("traj3", runs["traj3"])], load_run("ctrl", runs["ctrl"])), default=str))
    assert sel["best"] == "traj1" and sel["go_full_evaluation"]
    clouds = tmp_path / "clouds"
    clouds.mkdir()
    pd.DataFrame([{"set": s, "measure": "radial_rms_nm", "n": 300, "median": 1.0, "p90": 1.0, "p99": 1.0, "ratio_to_ref": r, "ratio_lo": r - 0.03,
                   "ratio_hi": r + 0.03, "p99_ratio_to_ref": 0.95} for s, r in (("A", 1.12), ("traj1-step_6000", 1.02))]).to_csv(clouds / "summary.csv", index=False)
    payload = build_payload([load_run_data(k, v) for k, v in runs.items()], sel, load_cloud_summary(clouds), load_cloud_summary(None))
    page = build_html(payload)
    assert "p_ed_val" in page and "traj1-step_6000" in page and "пересчитаны" in page
    (tmp_path / "page.html").write_text(page, encoding="utf-8")


def test_loop_averages_each_metric_over_its_own_steps(tmp_path):
    from src.neuron_model.spine_generation.experiment.loop import LoopConfig, run_training
    from src.neuron_model.spine_generation.experiment.run import create_run

    run = create_run({"name": "t", "seed": 1}, experiment_id="avg", runs_root=tmp_path)
    data = [torch.randn(8, 4) for _ in range(4)]

    def loss_fn(model, batch, step):
        loss = model(batch).pow(2).mean()
        logs = {"loss": float(loss)}
        if step % 4 == 0:
            logs["sparse"] = 2.0
        return loss, logs

    torch.manual_seed(0)
    m = torch.nn.Linear(4, 1)
    run_training(run, LoopConfig.from_mapping({"max_steps": 8, "log_every": 8, "checkpoint_every": 8, "validate_every": 100, "sample_every": 100}),
                 m, torch.optim.AdamW(m.parameters(), lr=1e-3), data, loss_fn, device=torch.device("cpu"))
    rec = json.loads((run.logs / "metrics_train.jsonl").read_text().splitlines()[-1])
    assert rec["sparse"] == 2.0 and rec["per_key_mean"] is True
