"""Choose the checkpoint of each size-penalty run and the variant for the full evaluation, by the rule fixed in advance
(``evaluation/checkpoint_selection.py``; chain AV -> AW, 2026-11-30).

    python scripts/neuron_model/select_size_checkpoint.py --variant traj1=<run> --variant traj3=<run> --control ctrl=<run> \
        --out runs/analysis/neuron-model/<date>_AV_selection

List the variants from the weaker to the stronger penalty (ties go to the first). Needs ``training_curves/curves.csv``
of every run (``eval_training_curves.py``) and the size monitor in ``logs/metrics_val.jsonl``. Writes ``selection.json``,
``selection.md`` and ``aw_models.txt`` (``label|run|checkpoint`` per line; empty when no variant is effective, unless
``--force``), ``checkpoints.txt`` (the chosen checkpoint of every run, same format) and ``go.txt`` (``yes`` / ``no``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.neuron_model.spine_generation.evaluation.checkpoint_selection import Z, aw_lines, load_run, select_variant, summary_markdown  # noqa: E402


def labelled(value: str, ap):
    label, sep, path = value.partition("=")
    if not sep:
        ap.error(f"expected label=path, got {value!r}")
    return label, Path(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", action="append", required=True, help="label=<run>, weaker penalty first")
    ap.add_argument("--control", required=True, help="label=<run>")
    ap.add_argument("--z", type=float, default=Z)
    ap.add_argument("--force", action="store_true", help="write aw_models.txt even when no variant is effective (lowest distance)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    variants = [load_run(*labelled(v, ap)) for v in args.variant]
    control = load_run(*labelled(args.control, ap))
    sel = select_variant(variants, control, args.z)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "selection.json").write_text(json.dumps(sel, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    md = summary_markdown(sel)
    (args.out / "selection.md").write_text(md, encoding="utf-8")
    (args.out / "aw_models.txt").write_text("\n".join(aw_lines(sel, args.force)) + "\n", encoding="utf-8")
    chosen = [f"{v['label']}|{v['run']}|{v['tag']}" for v in sel["variants"]] + [f"{sel['control']['label']}|{sel['control']['run']}|{sel['control']['tag']}"]
    (args.out / "checkpoints.txt").write_text("\n".join(chosen) + "\n", encoding="utf-8")
    (args.out / "go.txt").write_text("yes\n" if sel["go_full_evaluation"] or args.force else "no\n", encoding="utf-8")
    print(md)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
