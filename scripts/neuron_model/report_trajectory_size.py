"""HTML page of chain AV (size penalty on the sampling trajectory): ``src/neuron_model/reports/trajectory_size_report.py``.

    python scripts/neuron_model/report_trajectory_size.py --run traj1=<run> --run traj3=<run> --run ctrl=<run> \
        --selection runs/analysis/neuron-model/2026-11-30_AV_selection \
        --clouds runs/analysis/neuron-model/2026-11-30_trajectory-size-clouds \
        --steps32 runs/analysis/neuron-model/2026-11-30_steps32-size --out runs/analysis/neuron-model/2026-11-30_AV_selection

Writes ``<out>/<date>_trajectory-size-penalty.html``. Everything except ``--run`` is optional (the page shows "нет данных").
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.neuron_model.reports.trajectory_size_report import build_html, build_payload, load_cloud_summary, load_run_data  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="label=<run> (control: a label with 'ctrl', drawn grey)")
    ap.add_argument("--selection", type=Path, help="folder of select_size_checkpoint.py (selection.json)")
    ap.add_argument("--clouds", type=Path, help="folder of cloud_size_diagnostics.py for the chosen checkpoints (summary.csv)")
    ap.add_argument("--steps32", type=Path, help="folder of cloud_size_diagnostics.py of AV0 (32 against 100 steps)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    runs = []
    for value in args.run:
        label, sep, path = value.partition("=")
        if not sep:
            ap.error(f"expected label=path, got {value!r}")
        runs.append(load_run_data(label, Path(path)))
    selection = None
    if args.selection and (args.selection / "selection.json").exists():
        selection = json.loads((args.selection / "selection.json").read_text(encoding="utf-8"))
    payload = build_payload(runs, selection, load_cloud_summary(args.clouds), load_cloud_summary(args.steps32))
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"{dt.date.today():%Y-%m-%d}_trajectory-size-penalty.html"
    out.write_text(build_html(payload), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
