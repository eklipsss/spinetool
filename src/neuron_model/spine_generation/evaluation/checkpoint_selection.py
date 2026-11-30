"""Checkpoint and variant selection for the size penalty of MoGen (chain AV, 2026-11-30), by a rule fixed in advance.

Inputs per run: the in-loop validation log (``logs/metrics_val.jsonl``: ``val_sample_size_ed_val`` and its jackknife SE,
64 clouds from fixed noise by the generation sampler against real VALIDATION clouds of the dev split) and the loss
curves (``training_curves/curves.csv``: ``val_loss`` +- SE, one estimator for all kept checkpoints).

Rule (z = 2, about a two-sided 95 % interval; SE of a difference = sqrt(se_a^2 + se_b^2), conservative because the
fixed noise makes the checkpoints positively correlated):

1. A checkpoint k of a penalty run is ADMISSIBLE if its Flow Matching validation loss is not worse than the control's
   at the same step beyond noise: val_loss(k) - val_loss_control(k) <= z * SE.
2. Within a run the LAST checkpoint is taken by default; an earlier admissible checkpoint replaces it only if its size
   distance is lower by more than z * SE (the lowest such). If the last one is not admissible, the latest admissible one
   is the default; with none admissible the last one is kept and flagged.
3. A variant is EFFECTIVE if its chosen checkpoint has a size distance lower than the control's last checkpoint by more
   than z * SE. Among effective variants the lowest distance wins; variants within z * SE of the best are ties, and the
   first listed (the weaker penalty) is preferred. No effective variant -> the full mesh evaluation is not recommended.

The selection uses the dev validation neurons; the final evaluation is on other neurons (val of splits_v1 minus dev),
so choosing here does not leak into it.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

Z = 2.0
SIZE_KEY = "val_sample_size_ed_val"


@dataclass
class RunTable:
    label: str
    root: Path
    table: pd.DataFrame  # step, ed, ed_se, val_loss, val_loss_se, has_checkpoint


def checkpoint_tag(root: Path, step: int) -> Optional[str]:
    ckpt = Path(root) / "checkpoints"
    if (ckpt / f"step_{step}.pt").exists():
        return f"step_{step}"
    index = ckpt / "index.json"
    if index.exists() and json.loads(index.read_text(encoding="utf-8")).get("latest", {}).get("step") == step:
        return "latest"
    return None


def load_run(label: str, root: Path, size_key: str = SIZE_KEY) -> RunTable:
    root = Path(root)
    rows = [json.loads(line) for line in (root / "logs" / "metrics_val.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    val = pd.DataFrame(rows)
    if size_key not in val:
        raise ValueError(f"{root}: no {size_key} in the validation log (run without flow.size_sample_monitor / validation reference?)")
    val = val.dropna(subset=[size_key]).drop_duplicates("step", keep="last")[["step", size_key, f"{size_key}_se"]]
    val.columns = ["step", "ed", "ed_se"]
    curves_path = root / "training_curves" / "curves.csv"
    if curves_path.exists():
        curves = pd.read_csv(curves_path)[["step", "val_loss", "val_loss_se"]].drop_duplicates("step", keep="last")
        val = val.merge(curves, on="step", how="left")
    else:
        val["val_loss"], val["val_loss_se"] = math.nan, math.nan
    val["tag"] = [checkpoint_tag(root, int(s)) for s in val["step"]]
    return RunTable(label, root, val.sort_values("step").reset_index(drop=True))


def _lower(a: float, a_se: float, b: float, b_se: float, z: float = Z) -> bool:
    """a < b beyond noise."""
    return a < b - z * math.sqrt(a_se ** 2 + b_se ** 2)


def select_checkpoint(run: RunTable, control: RunTable, z: float = Z) -> Dict:
    t = run.table[run.table["tag"].notna() & (run.table["step"] > 0)].copy()
    if t.empty:
        raise ValueError(f"{run.label}: no saved checkpoint with a size measurement")
    ctrl = control.table.set_index("step")
    admissible, fm_diff = [], []
    for _, r in t.iterrows():
        if r["step"] in ctrl.index and pd.notna(r["val_loss"]) and pd.notna(ctrl.loc[r["step"], "val_loss"]):
            c = ctrl.loc[r["step"]]
            d = float(r["val_loss"] - c["val_loss"])
            tol = z * math.sqrt(r["val_loss_se"] ** 2 + c["val_loss_se"] ** 2)
            admissible.append(d <= tol)
            fm_diff.append(d)
        else:  # no curves: the FM condition cannot be checked, the step is not excluded by it
            admissible.append(True)
            fm_diff.append(math.nan)
    t["admissible"], t["fm_diff_vs_control"] = admissible, fm_diff
    flag = None
    pool = t[t["admissible"]]
    if pool.empty:
        default, flag = t.iloc[-1], "no admissible checkpoint: the Flow Matching loss is worse than the control at every step"
    else:
        default = pool.iloc[-1]
        if int(default["step"]) != int(t.iloc[-1]["step"]):
            flag = "the last checkpoint is not admissible"
    chosen = default
    better = pool[[_lower(r["ed"], r["ed_se"], default["ed"], default["ed_se"], z) for _, r in pool.iterrows()]] if not pool.empty else pool
    if not better.empty:
        chosen = better.loc[better["ed"].idxmin()]
    return {"label": run.label, "run": str(run.root), "step": int(chosen["step"]), "tag": chosen["tag"], "ed": float(chosen["ed"]),
            "ed_se": float(chosen["ed_se"]), "default_step": int(default["step"]), "flag": flag, "table": t.to_dict(orient="records")}


def select_variant(variants: Sequence[RunTable], control: RunTable, z: float = Z) -> Dict:
    ctrl_last = control.table[control.table["step"] > 0].iloc[-1]
    chosen = [select_checkpoint(v, control, z) for v in variants]
    for c in chosen:
        c["effective"] = _lower(c["ed"], c["ed_se"], float(ctrl_last["ed"]), float(ctrl_last["ed_se"]), z)
    effective = [c for c in chosen if c["effective"]]
    best = None
    if effective:
        lowest = min(effective, key=lambda c: c["ed"])
        ties = [c for c in effective if not _lower(lowest["ed"], lowest["ed_se"], c["ed"], c["ed_se"], z)]
        best = ties[0]  # listed order = weaker penalty first
    start = control.table[control.table["step"] == 0]
    return {"rule_z": z, "size_key": SIZE_KEY, "variants": chosen, "best": None if best is None else best["label"],
            "control": {"label": control.label, "run": str(control.root), "step": int(ctrl_last["step"]), "tag": ctrl_last["tag"] or "latest",
                        "ed": float(ctrl_last["ed"]), "ed_se": float(ctrl_last["ed_se"])},
            "start": None if start.empty else {"ed": float(start.iloc[0]["ed"]), "ed_se": float(start.iloc[0]["ed_se"])},
            "go_full_evaluation": best is not None}


def summary_markdown(sel: Dict) -> str:
    lines = [f"# Выбор контрольной точки и варианта штрафа (правило z = {sel['rule_z']})", ""]
    if sel["start"]:
        lines.append(f"Старт (шаг 0, модель A): расстояние до проверочных облаков {sel['start']['ed']:.4f} ± {sel['start']['ed_se']:.4f}.")
    c = sel["control"]
    lines += [f"Контроль `{c['label']}`, шаг {c['step']}: {c['ed']:.4f} ± {c['ed_se']:.4f}.", "",
              "| вариант | выбранный шаг | по умолчанию | расстояние ± SE | эффект против контроля | пометка |", "|---|---|---|---|---|---|"]
    for v in sel["variants"]:
        lines.append(f"| {v['label']} | {v['step']} | {v['default_step']} | {v['ed']:.4f} ± {v['ed_se']:.4f} | {'да' if v['effective'] else 'нет'} | {v['flag'] or ''} |")
    lines += ["", f"Лучший вариант: **{sel['best'] or 'нет'}**; полная оценка сеток: **{'да' if sel['go_full_evaluation'] else 'не рекомендуется'}**."]
    return "\n".join(lines) + "\n"


def aw_lines(sel: Dict, force: bool = False) -> List[str]:
    """``label|run|tag`` lines for chain AW: the chosen variant (or, with ``force``, the lowest distance) and the control."""
    best = next((v for v in sel["variants"] if v["label"] == sel["best"]), None)
    if best is None and force:
        best = min(sel["variants"], key=lambda v: v["ed"])
    if best is None:
        return []
    c = sel["control"]
    return [f"{best['label']}|{best['run']}|{best['tag']}", f"{c['label']}|{c['run']}|{c['tag']}"]
