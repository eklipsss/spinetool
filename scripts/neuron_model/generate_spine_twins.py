"""Generate the spine twins of a twin list with a conditional MoGen run (protocol v2, stage 4; src/neuron_model/spine_generation/twins.py).
GPU; run on Windows. Point clouds -> normals -> Screened Poisson with the reconstruction config of the run (as generate_mogen.py).

    python scripts\\neuron_model\\generate_spine_twins.py --run runs\\training\\neuron-model\\<conditional run> --checkpoint latest ^
        --list runs\\analysis\\neuron-model\\protocol_v2\\twins_val.parquet --candidates 4 --seed 1 --guidance 1.25

Every twin gets ``--candidates`` samples with the conditions of its neuron (blocks of ``--blocks``, default every block the model
has enabled; the others unknown). Candidate k of twin t = sample ``k * 100000 + t`` (noise index of the same number; twins.noise_index:
independent of K, so a larger --candidates later only adds samples to the same folder), written to
``<run>/meshes/<tag>/sample_<index>`` (the layout of generate_mogen.py, read by evaluate_generators.py) and listed in
``<tag>/twins.parquet`` (sample, twin, candidate, neuron, conditions). Resumable: samples whose point cloud, postprocessed mesh
and its validation JSON exist and are not empty (twins.sample_complete) are skipped, so the same command continues an interrupted run. ``mogen`` = candidate 0; ``mogen_drs`` = first accepted candidate
(select_spine_twins.py).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if sys.platform == "win32":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.neuron_model.spine_generation.conditioning import ConditionEncoder  # noqa: E402
from src.neuron_model.spine_generation.experiment.artifacts import write_json  # noqa: E402
from src.neuron_model.spine_generation.experiment.checkpoint import CheckpointManager  # noqa: E402
from src.neuron_model.spine_generation.experiment.config import load_config, resolve_path  # noqa: E402
from src.neuron_model.spine_generation.experiment.run import open_run  # noqa: E402
from src.neuron_model.spine_generation.experiment.training import get_device  # noqa: E402
from src.neuron_model.spine_generation.models.spine_mogen.infer import generate_point_clouds, reconstruct_and_write_sample  # noqa: E402
from src.neuron_model.spine_generation.models.spine_mogen.pointinfinity import PointInfinity, PointInfinityConfig  # noqa: E402
from src.neuron_model.spine_generation.reconstruction.screened_poisson import PoissonParams  # noqa: E402
from src.neuron_model.spine_generation.twins import noise_index, sample_complete, twin_conditions  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="conditional MoGen training run (condition_encoder.json)")
    ap.add_argument("--checkpoint", default="latest")
    ap.add_argument("--list", type=Path, required=True, help="twin list (make_spine_twin_list.py)")
    ap.add_argument("--candidates", type=int, default=4, help="samples per twin (density-ratio selection needs > 1; acceptance ~0.45)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--blocks", nargs="*", help="condition blocks to set (default: every enabled block of the model)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=256, help="samples per generation call (progress is saved after each)")
    ap.add_argument("--steps", type=int, help="override flow.inference_steps")
    ap.add_argument("--poisson-config", type=Path, help="reconstruction config (default: reconstruction.poisson_config of the run, which for "
                    "the MoGen runs is the pre-calibration poisson.yaml; the chosen chain is poisson_sweep/d8_pw8.yaml, chain R)")
    ap.add_argument("--tag", help="output folder name (default twins_<list>_k<K>_g<w>_seed_<s>)")
    ap.add_argument("--limit", type=int, help="only the first N twins (smoke test)")
    ap.add_argument("--workers", type=int, default=0, help="reconstruction (normals + Poisson) in this many processes, overlapped with "
                    "the GPU generation of the next chunk; 0 = serial as before 2026-12-13. The same meshes either way")
    args = ap.parse_args()

    run = open_run(args.run)
    cfg = run.load_config()
    enc_path = args.run / "condition_encoder.json"
    if not enc_path.exists():
        raise SystemExit(f"{args.run} is not a conditional run (no condition_encoder.json)")
    encoder = ConditionEncoder.load(enc_path)
    twins = pd.read_parquet(args.list)
    if args.limit:
        twins = twins.iloc[: args.limit]
    blocks = args.blocks or [b for b in encoder.names if encoder.is_enabled(b)]
    cond = twin_conditions(twins, blocks)
    vectors = encoder.encode_frame(cond)
    K = int(args.candidates)
    tag = args.tag or f"twins_{args.list.stem}_g{args.guidance:g}_seed_{args.seed}"   # no K: a larger K extends the same folder
    out = run.meshes / tag
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for k in range(K):
        idx = noise_index(twins["twin_id"].to_numpy(), np.full(len(twins), k), K)
        rows.append(twins.assign(sample_index=idx, candidate=k, **{f"cond_{c}": cond[c] for c in cond.columns}))
    table = pd.concat(rows, ignore_index=True).sort_values("sample_index").reset_index(drop=True)
    vec_of = {int(t): v for t, v in zip(twins["twin_id"], vectors)}
    table_path = out / "twins.parquet"
    if table_path.exists():
        old = pd.read_parquet(table_path)
        key = ["sample_index", "twin_id", "candidate"]
        known = set(map(tuple, table[key].to_numpy().tolist()))
        if not set(map(tuple, old[key].to_numpy().tolist())) <= known or set(old["twin_id"]) != set(table["twin_id"]):
            raise SystemExit(f"{table_path} belongs to another list (or a larger K): choose another --tag")
        if len(old) < len(table):
            print(f"{tag}: K raised, {len(table) - len(old)} new candidate samples are added to the existing ones", flush=True)
    table.to_parquet(table_path, index=False)

    model = PointInfinity(PointInfinityConfig(**json.loads((run.root / "model_config.json").read_text())))
    payload = CheckpointManager(run.checkpoints).load(args.checkpoint, restore_rng=False)
    model.load_state_dict(payload["state"]["ema"]["model"] if "ema" in payload["state"] else payload["state"]["model"])
    checkpoint_id = f"{run.experiment_id}:{args.checkpoint}:step{payload['step']}"
    device = get_device(cfg.get("device", "auto"))
    model.to(device)
    flow = cfg["flow"]
    steps = int(args.steps or flow["inference_steps"])
    poisson_config = args.poisson_config or resolve_path(cfg["reconstruction"]["poisson_config"])
    rec_cfg = load_config(Path(poisson_config))
    poisson = PoissonParams.from_mapping(rec_cfg["poisson"])
    k_normal = int(rec_cfg["normals"]["k_normal"])
    base_config = {"solver": flow.get("inference_solver", "midpoint"), "n_steps": steps, "schedule": flow.get("inference_schedule", "mogen_cosine"),
                   "coord_scale": float(cfg["data"]["coord_scale"]), "n_points": int(cfg["data"]["n_points"]), "generation_seed": args.seed,
                   "checkpoint_id": checkpoint_id, "guidance": args.guidance, "blocks": blocks, "twin_list": str(args.list), "candidates": K,
                   "poisson_config": str(poisson_config)}
    write_json(out / "twins_generation.json", base_config)

    def done(i: int) -> bool:
        return sample_complete(out / f"sample_{i:05d}")

    todo = table[[not done(int(i)) for i in table["sample_index"]]]
    started = time.perf_counter()
    print(f"{tag}: {len(twins)} twins x {K} = {len(table)} samples, {len(todo)} to do; blocks {blocks}; device {device}; "
          f"reconstruction workers {args.workers or 'none (serial)'}", flush=True)
    pool = None
    if args.workers > 0 and len(todo):
        # the children inherit this environment: one BLAS / OpenMP thread each (the normals, Poisson), not workers x all cores
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[var] = "1"
        pool = ProcessPoolExecutor(int(args.workers))
    pending = []   # reconstruction futures of the previous chunk: they run while the GPU generates the next one
    t_gpu = t_wait = 0.0
    try:
        for start in range(0, len(todo), int(args.chunk)):
            part = todo.iloc[start:start + int(args.chunk)]
            t0 = time.perf_counter()
            points = generate_point_clouds(model, n_samples=len(part), n_points=base_config["n_points"], coord_scale=base_config["coord_scale"],
                                           n_steps=steps, schedule=base_config["schedule"], seed=args.seed, device=device, batch_size=args.batch_size,
                                           cond=np.stack([vec_of[int(t)] for t in part["twin_id"]]), guidance=args.guidance,
                                           sample_indices=part["sample_index"].to_numpy())
            t1 = time.perf_counter()
            t_gpu += t1 - t0
            jobs = []
            for row, cloud in zip(part.itertuples(), points):
                conf = {**base_config, "twin_id": int(row.twin_id), "candidate": int(row.candidate), "neuron_id": str(row.neuron_id),
                        "condition": {c: getattr(row, f"cond_{c}") for c in cond.columns}}
                jobs.append({"root": str(run.meshes), "tag": tag, "index": int(row.sample_index), "points": np.asarray(cloud), "seed": args.seed,
                             "checkpoint_id": checkpoint_id, "inference_config": conf, "poisson": poisson, "k_normal": k_normal,
                             "postprocess_cfg": dict(rec_cfg["postprocess"])})
            if pool is None:
                for job in jobs:
                    reconstruct_and_write_sample(job)
            else:
                for f in pending:
                    f.result()   # the previous chunk is written before this one is queued (progress = written samples)
                pending = [pool.submit(reconstruct_and_write_sample, job) for job in jobs]
            t_wait += time.perf_counter() - t1
            n_done = start + len(part) - len(pending)
            rate = n_done / max(time.perf_counter() - started, 1e-9)
            print(f"[{time.perf_counter() - started:7.0f} s] {n_done}/{len(todo)} samples ({rate:.2f}/s; point clouds {t_gpu:.0f} s, "
                  f"reconstruction outside the overlap {t_wait:.0f} s)", flush=True)
        for f in pending:
            f.result()
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    if len(todo):
        print(f"[{time.perf_counter() - started:7.0f} s] {len(todo)}/{len(todo)} samples written", flush=True)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
