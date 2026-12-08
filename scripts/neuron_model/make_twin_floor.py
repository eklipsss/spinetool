"""Reconstruction floor of the S twins (protocol v2, stage 4): the LISTED real spines through the generator's surface chain.
CPU (Poisson + CGAL morphometrics, --workers processes); run on Windows.

    python scripts\\neuron_model\\make_twin_floor.py --twins-list runs\\analysis\\neuron-model\\protocol_v2\\twins_v3_val.parquet ^
        --manifest-absolute cache\\manifest_minnie65_full.parquet --manifest cache\\h01_v1\\manifest.parquet ^
        --poisson-config configs\\neuron-model\\reconstruction\\poisson_sweep\\d8_pw8.yaml --workers 8 ^
        --out runs\\analysis\\neuron-model\\protocol_v2\\twins_v3_val_floor_d8_pw8

Why. A generated twin is judged on a mesh made from a point cloud by normal estimation + Screened Poisson, and its base is found by
``DownFacingCapFinder``; the real spine keeps its stage-1 mesh and base. Both steps move the morphometrics (chain R: AUC of real
spines through d8_pw8 against the originals 0.71), so a stage-4 shift of the generator mixes the generator's error with the chain's.
The floor is the SAME listed spine (same neuron, same conditions) passed through the SAME chain: real 8192-point cloud of the
preprocessing (variant 1, points only, as a MoGen sample) -> estimated normals -> Screened Poisson -> postprocess, with the config the
twins were generated with (``--poisson-config``, d8_pw8), and measured by the same code as the twins (``twins.twin_morphometrics``).
protocol_stage4.py ``--floor <out>`` then reports (a) floor vs real = the shift of the chain itself and (b) generator vs floor = the
shift of the generator with the chain on both sides.

Output (generator layout, read by evaluate_generators.py too): ``<out>/sample_<twin_id>/...``, ``twins.parquet`` (the list with
``sample_index`` = ``twin_id``, ``candidate`` 0, manifest key and paths, ``floor_error``), ``twins_floor.parquet`` (morphometrics,
``valid``, ``mesh_present``), ``twins_generation.json``. Resumable: twins whose ``mesh_validation_postprocessed.json`` exists are not
redone (the Poisson chain is deterministic). A listed spine missing from the manifests stays in the table with NaN metrics and is
counted. Manifests: ``--manifest`` = paths relative to the manifest (local caches, e.g. ``cache\\h01_v1``), ``--manifest-absolute`` =
stored absolute paths (the full Minnie65 manifest, point clouds on the NAS).
"""

from __future__ import annotations

import argparse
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

import pandas as pd  # noqa: E402

from src.neuron_model.spine_generation.data.index import load_spine_index  # noqa: E402
from src.neuron_model.spine_generation.evaluation.real_controls import run_control  # noqa: E402
from src.neuron_model.spine_generation.experiment.artifacts import write_json  # noqa: E402
from src.neuron_model.spine_generation.experiment.config import load_config  # noqa: E402
from src.neuron_model.spine_generation.twins import match_manifest, twin_morphometrics  # noqa: E402

DONE_FILE = "mesh_validation_postprocessed.json"


def load_manifests(relative, absolute) -> pd.DataFrame:
    frames = []
    for paths, mode in ((relative, "relative"), (absolute, "absolute")):
        for p in paths or ():
            frames.append(load_spine_index([Path(p)], path_mode=mode, check_files=()).frame)
    if not frames:
        raise SystemExit("give at least one --manifest or --manifest-absolute")
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--twins-list", type=Path, required=True)
    ap.add_argument("--manifest", nargs="*", default=[], help="manifests with paths relative to the manifest file")
    ap.add_argument("--manifest-absolute", nargs="*", default=[], help="manifests whose stored paths are used as they are")
    ap.add_argument("--poisson-config", type=Path, required=True, help="the reconstruction config of the twins (d8_pw8)")
    ap.add_argument("--variant", type=int, default=1, help="point-cloud variant of the preprocessing (as the real_poisson controls)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, help="only the first N twins (smoke test)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()

    twins = pd.read_parquet(args.twins_list)
    if args.limit:
        twins = twins.iloc[: args.limit]
    table = match_manifest(twins, load_manifests(args.manifest, args.manifest_absolute))
    table = table.assign(sample_index=table["twin_id"].astype(int), candidate=0)
    no_row = table["pointcloud_8192_path"].isna()
    print(f"{len(table)} listed spines, {int(no_row.sum())} not in the manifests", flush=True)
    if no_row.all():
        raise SystemExit("no listed spine found in the manifests (dataset / neuron id format?)")

    pc = load_config(args.poisson_config)
    kwargs = {"k_normal": int(pc["normals"]["k_normal"]), "poisson": dict(pc["poisson"]), "postprocess_cfg": dict(pc["postprocess"]),
              "variant": int(args.variant), "check_self_intersections": False}
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for row in table[~no_row].itertuples(index=False):
        sample_dir = args.out / f"sample_{int(row.sample_index):05d}"
        if (sample_dir / DONE_FILE).exists():
            continue
        spine = {"spine_key": str(row.spine_key), "local_sealed_mesh_path": None if pd.isna(row.local_sealed_mesh_path) else str(row.local_sealed_mesh_path),
                 "pointcloud_8192_path": str(row.pointcloud_8192_path)}
        jobs.append({"control": "poisson", "seed": 0, "spine": spine, "kwargs": kwargs, "sample_dir": str(sample_dir)})
    write_json(args.out / "twins_generation.json", {"kind": "reconstruction floor (real listed spines -> point cloud -> normals -> Poisson)",
                                                    "generation_seed": None, "twin_list": str(args.twins_list), "poisson_config": str(args.poisson_config),
                                                    "variant": int(args.variant), "control_config": kwargs})
    print(f"{len(jobs)} spines to reconstruct ({int((~no_row).sum()) - len(jobs)} done before) -> {args.out}", flush=True)

    rows, step = [], max(1, len(jobs) // 20)

    def collect(results) -> None:
        for k, r in enumerate(results, 1):
            rows.append(r)
            if k % step == 0 or k == len(jobs):
                print(f"  [{time.time() - t0:6.0f} s] {k}/{len(jobs)}", flush=True)

    if args.workers > 1 and jobs:
        with ProcessPoolExecutor(args.workers) as pool:
            collect(pool.map(run_control, jobs, chunksize=4))
    else:
        collect(map(run_control, jobs))
    errors = pd.DataFrame(rows)
    err_path = args.out / "floor_errors.csv"
    if len(errors):
        old = pd.read_csv(err_path) if err_path.exists() else pd.DataFrame()
        errors = pd.concat([old, errors], ignore_index=True).drop_duplicates("sample", keep="last")
        errors.to_csv(err_path, index=False)
        for message, count in errors["error"].dropna().str.slice(0, 200).value_counts().head(3).items():
            print(f"    {count} x {message}", flush=True)
    err_of = dict(zip(errors["spine_key"], errors["error"])) if len(errors) else {}
    table["floor_error"] = [("not in the manifests" if pd.isna(k) else err_of.get(k)) for k in table["spine_key"]]
    table.to_parquet(args.out / "twins.parquet", index=False)

    floor = twin_morphometrics(args.out, args.workers)
    floor.to_parquet(args.out / "twins_floor.parquet", index=False)
    by = floor.groupby("dataset").agg(listed=("twin_id", "size"), mesh=("mesh_present", "mean"), valid=("valid", "mean"))
    print(by.to_string())
    print(f"-> {args.out}/twins_floor.parquet ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
