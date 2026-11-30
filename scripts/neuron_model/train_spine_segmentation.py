"""Train the spine segmenter (DiffusionNet on branch meshes): ``src/neuron_model/segmentation/train.py``.

    python scripts/neuron_model/train_spine_segmentation.py --config configs/neuron-model/segmentation/diffusionnet.yaml \
        "data.train.indexes=[<samples>/index_minnie65.parquet]" "data.val.indexes=[<samples>/index_minnie65.parquet]"

Operators (Laplacian eigenbasis, gradients) are computed once per sample and cached next to it before training.
Every 1000 steps the same estimator runs on a fixed training subset and on the validation samples (loss, area IoU,
per-spine F1, VORTEX synapse recall / false rate; for real Minnie65 also against the NEURD labels) -> logs/metrics_val.jsonl.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

if sys.platform == "win32":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # noqa: E402  (first on Windows, see CLAUDE.md)

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.neuron_model.segmentation.train import build, make_loss_fn, make_validate_fn, precompute_operators  # noqa: E402
from src.neuron_model.spine_generation.experiment.config import load_config, resolve_path  # noqa: E402
from src.neuron_model.spine_generation.experiment.loop import LoopConfig, run_training  # noqa: E402
from src.neuron_model.spine_generation.experiment.run import create_run, open_run  # noqa: E402
from src.neuron_model.spine_generation.experiment.seed import seed_everything  # noqa: E402
from src.neuron_model.spine_generation.experiment.training import count_parameters, get_device  # noqa: E402
from src.neuron_model.spine_generation.experiment.artifacts import write_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    if bool(args.config) == bool(args.resume):
        ap.error("give exactly one of --config / --resume")
    run = open_run(args.resume) if args.resume else None
    cfg = run.load_config() if run else load_config(args.config, args.overrides)
    seed_everything(int(cfg["seed"]))
    device = get_device(cfg.get("device", "auto"))
    if device.type == "mps":  # sparse COO tensors (gradient operators) are not implemented on MPS
        print("MPS has no sparse tensors: training on CPU", flush=True)
        device = torch.device("cpu")
    parts = build(cfg, device)
    if run is None:
        run = create_run(cfg, runs_root=resolve_path(cfg["runs_root"]), extra_info={"n_train": len(parts["train"]), "n_val": len(parts["val"] or [])})
    parts["train_rows"].to_parquet(run.root / "train_samples.parquet", index=False)
    if len(parts["val_rows"]):
        parts["val_rows"].to_parquet(run.root / "val_samples.parquet", index=False)
    write_json(run.root / "model_config.json", parts["model"].config)
    print(f"run {run.root}\ndevice {device}; params {count_parameters(parts['model']):,}; train {len(parts['train'])} meshes "
          f"({parts['train_rows']['neuron_id'].nunique()} neurons / sets) / val {len(parts['val'] or [])}", flush=True)
    precompute_operators(parts["train"], "train")
    if parts["val"] is not None:
        precompute_operators(parts["val"], "val")
    opt_cfg = cfg["optimizer"]
    optimizer = torch.optim.AdamW(parts["model"].parameters(), lr=float(opt_cfg["lr"]), weight_decay=float(opt_cfg.get("weight_decay", 0.0)))
    spine_weight = float(cfg.get("loss", {}).get("spine_weight", 1.0))
    loop = LoopConfig.from_mapping({**cfg["train"], "precision": cfg.get("precision")})
    result = run_training(run, loop, parts["model"], optimizer, parts["cycle"], make_loss_fn(device, spine_weight), device=device,
                          validate_fn=make_validate_fn(parts["train_eval"], parts["val"], device, cfg, int(cfg["seed"]), spine_weight),
                          resume=bool(args.resume))
    print("finished", result)


if __name__ == "__main__":
    main()
