"""HTML page of stage 4 of the evaluation protocol v2 from a protocol_stage4.py output folder (src/neuron_model/reports/stage4_report.py).

    python scripts/neuron_model/report_protocol_stage4.py --dir runs/analysis/neuron-model/<time>_protocol-stage4

Writes ``<dir>/<date>_protocol-stage4.html`` (one offline file): metric shifts of the twins in units of the protocol threshold,
the reconstruction floor of S, factor reproduction against the stage-1 verdicts, seeds. protocol_stage4.py builds it itself at the
end; this script rebuilds it (e.g. after a change of the page) without recomputing the tables.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.neuron_model.reports.stage4_report import write_report  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True, help="protocol_stage4.py output folder")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    print(f"-> {write_report(args.dir, args.out)}")


if __name__ == "__main__":
    main()
