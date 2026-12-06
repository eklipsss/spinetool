"""Unified evaluation protocol, version 2: stage 0 (data freeze, volume table), stage 1 (table of real effects with three verdicts)
and stage 2 (choice of the conditions of every module by a fixed rule). Design: docs/neuron-model/specs/evaluation-protocol-v2-draft.md.

Stage 1 reuses the significance engine of the global report (``significance.run_comparisons``: permutation test with the neuron as
the unit, bootstrap interval of the effect over units, minimal detectable effect) and adds what the protocol needs on top of it:

- the family of the Benjamini-Hochberg correction is (dataset, factor, MODULE, stratum): S, T and P are separate families, so a
  module's verdicts do not depend on how many metrics another module has;
- the practical threshold of every metric (``thresholds`` of the protocol config): relative for size-like metrics, absolute for
  shares, g(r) and the other ``"diff": "abs"`` metrics;
- three verdicts instead of "significant / not significant":
    ``effect``        q < alpha;
    ``no_effect``     not significant AND the whole 95 % interval lies inside +-threshold (equivalence shown);
    ``undetermined``  neither (the minimal detectable effect is reported next to it);
    ``not_tested``    too few units for the test;
  and ``relevant`` = ``effect`` with |effect| >= threshold (a significant but practically negligible difference is not relevant).

Stage 2 (``select_conditions``): a factor is a condition of a module when at least one metric of the module is ``relevant`` in at
least one dataset and the factor is known at generation. The decision lists the rows it rests on. The confounded factor
``dataset`` follows the same rule: for conditioning it only matters that the data differ, not why.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

VERDICTS = ("effect", "no_effect", "undetermined", "not_tested")
VERDICT_RU = {"effect": "есть эффект", "no_effect": "эффекта нет", "undetermined": "не определено", "not_tested": "не проверялось"}
FAMILY = ["dataset", "factor", "module", "stratum"]


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------


def load_protocol(path: Path) -> Dict[str, Any]:
    """The protocol config (``configs/neuron-model/evaluation/protocol_v2.yaml``) through the project's YAML loader."""
    from ..spine_generation.experiment.config import load_config

    cfg = dict(load_config(Path(path)))
    for key in ("metrics", "factors", "thresholds", "known_at_generation", "statistics", "split_part"):
        if key not in cfg:
            raise ValueError(f"{path}: protocol config without '{key}'")
    return cfg


def metric_module(metric: str, level: str) -> Optional[str]:
    """S for the spine level, T / P from ``branch_statistics.METRIC_INFO`` for the branch level."""
    if level == "spine":
        return "S"
    from ..branch_statistics import METRIC_INFO

    return METRIC_INFO.get(metric, {}).get("module")


def is_absolute(metric: str, cfg: Mapping[str, Any]) -> bool:
    from ..branch_statistics import METRIC_INFO

    return metric in cfg["thresholds"].get("absolute", {}) or METRIC_INFO.get(metric, {}).get("diff") == "abs"


# The protocol factor "dataset" (Minnie65 vs H01) is the engine factor "species": the engine factor "dataset" compares only with
# LabID and skips the H01 / Minnie65 pair on purpose (it is the "species" row). Results are renamed back to "dataset".
ENGINE_FACTOR = {"dataset": "species"}
SPECIES_DATASET = {"human": "h01", "mouse": "minnie65"}  # levels of the engine factor species as dataset names


def engine_factors(cfg: Mapping[str, Any]):
    """Engine ``Factor`` objects of the protocol factors (``dataset`` -> the plain ``species`` contrast H01 vs Minnie65)."""
    from .factors import FACTORS

    wanted = {ENGINE_FACTOR.get(f, f) for f in cfg["factors"]}
    return tuple(f for f in FACTORS if f.name in wanted)


def protocol_factor_names(results: pd.DataFrame) -> pd.DataFrame:
    """Engine factor names of ``results`` -> protocol names (``species`` -> ``dataset``)."""
    if not len(results) or "factor" not in results.columns:
        return results
    back = {v: k for k, v in ENGINE_FACTOR.items()}
    out = results.assign(factor=results["factor"].map(lambda f: back.get(f, f)))
    if {"a", "b"} <= set(out.columns):  # the engine compares the species values; the protocol names the datasets
        m = results["factor"].isin(list(ENGINE_FACTOR.values()))
        for col in ("a", "b"):
            out.loc[m, col] = out.loc[m, col].map(lambda v: SPECIES_DATASET.get(v, v))
    return out


def drop_compartments(frame: pd.DataFrame, cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Rows of ``frame`` whose ``compartment`` is not in ``cfg["exclude_compartments"]`` (default: none left out)."""
    out = set(cfg.get("exclude_compartments") or [])
    if not out or "compartment" not in frame.columns:
        return frame
    return frame[~frame["compartment"].astype(str).isin(out)].reset_index(drop=True)


def threshold(metric: str, cfg: Mapping[str, Any]) -> float:
    """Practical threshold of ``metric``: absolute (its own value) or relative (``thresholds.relative``). An absolute metric
    without a value in the config has no threshold (NaN): its verdict can be ``effect`` / ``undetermined`` but never ``no_effect``."""
    absolute = cfg["thresholds"].get("absolute", {})
    if metric in absolute:
        return float(absolute[metric])
    if is_absolute(metric, cfg):
        return float("nan")
    return float(cfg["thresholds"]["relative"])


# ---------------------------------------------------------------------------
# stage 0: data freeze
# ---------------------------------------------------------------------------


def file_sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def table_files(path: Path) -> List[Path]:
    """A stage table and its parts (``<name>.parquet`` + ``<name>.parquet.parts/*.parquet``)."""
    path = Path(path)
    parts = Path(f"{path}.parts")
    return [path] + (sorted(parts.glob("*.parquet")) if parts.exists() else [])


def fingerprint(paths: Iterable[Path]) -> Dict[str, Any]:
    """``{file: {sha256, bytes}}`` of every existing file (sorted), plus one digest of all of them."""
    files = {}
    for p in sorted({Path(x) for x in paths}, key=str):
        if p.is_file():
            files[str(p)] = {"sha256": file_sha256(p), "bytes": p.stat().st_size}
    digest = hashlib.sha256("\n".join(f"{k} {v['sha256']}" for k, v in files.items()).encode("utf-8")).hexdigest()
    return {"files": files, "digest": digest}


def metadata_files(metadata_root: Path) -> List[Path]:
    """The reference tables ``metadata.load_metadata_tables`` reads (cell types, layers, default compartments, merge mappings)."""
    from ..metadata import h01_metadata_file

    root = Path(metadata_root)
    out = [root / "minnie65" / "cell_types_with_nucleus.csv", root / "minnie65" / "minnie65_limb_compartments_length_rule.parquet",
           root / "minnie65" / "merged_branches" / "single_child_merge_mapping.parquet"]
    for name in ("h01_celltype.csv", "h01_layer.csv"):
        p = h01_metadata_file(root, name)
        if p is not None:
            out.append(Path(p))
    return [p for p in out if p.exists()]


def freeze_record(*, spines: Mapping[str, Path], branches: Mapping[str, Path], compartment_tables: Mapping[str, Path],
                  splits: Path, exclude_keys: Sequence[Path], metadata_root: Path, pack_dirs: Mapping[str, Path],
                  protocol: Path) -> Dict[str, Any]:
    """The content of ``data_freeze_v1.json``: every input path with its fingerprint. Branch roots are fingerprinted by their two
    tables (``branches.parquet``, ``branch_spines.parquet``: the geometry files are fixed by the config hash written in them)."""
    rec: Dict[str, Any] = {"protocol": {"path": str(protocol), **fingerprint([protocol])},
                           "splits": {"path": str(splits), **fingerprint([splits])},
                           "metadata_root": {"path": str(metadata_root), **fingerprint(metadata_files(metadata_root))},
                           "spines": {}, "branches": {}, "compartment_tables": {}, "exclude_keys": [], "pack_dirs": {k: str(v) for k, v in pack_dirs.items()}}
    for k, p in spines.items():
        rec["spines"][k] = {"path": str(p), **fingerprint(table_files(p))}
    for k, p in branches.items():
        rec["branches"][k] = {"path": str(p), **fingerprint([Path(p) / "branches.parquet", Path(p) / "branch_spines.parquet"])}
    for k, p in compartment_tables.items():
        rec["compartment_tables"][k] = {"path": str(p), **fingerprint([p])}
    for p in exclude_keys:
        rec["exclude_keys"].append({"path": str(p), **fingerprint([p])})
    return rec


def check_freeze(freeze: Mapping[str, Any]) -> List[str]:
    """Inputs whose files changed since the freeze (empty list = all unchanged)."""
    changed = []

    def check(name, entry, paths):
        now = fingerprint(paths)
        if now["digest"] != entry["digest"]:
            changed.append(f"{name}: {entry['path']}")

    check("protocol", freeze["protocol"], [Path(freeze["protocol"]["path"])])
    check("splits", freeze["splits"], [Path(freeze["splits"]["path"])])
    check("metadata", freeze["metadata_root"], metadata_files(Path(freeze["metadata_root"]["path"])))
    for k, e in freeze["spines"].items():
        check(f"spines {k}", e, table_files(Path(e["path"])))
    for k, e in freeze["branches"].items():
        check(f"branches {k}", e, [Path(e["path"]) / "branches.parquet", Path(e["path"]) / "branch_spines.parquet"])
    for k, e in freeze["compartment_tables"].items():
        check(f"compartments {k}", e, [Path(e["path"])])
    for e in freeze["exclude_keys"]:
        check("exclude keys", e, [Path(e["path"])])
    return changed


def split_neurons(splits: Path) -> Dict[str, str]:
    """``{raw neuron id: split}`` of a ``splits_*.parquet`` (all datasets; ids of different datasets do not collide)."""
    from ..branch_preprocessing.inputs import neuron_split_lookup

    return neuron_split_lookup(Path(splits))


def tidy_branch_rows(branches: pd.DataFrame, kind: str, meta: Mapping[str, Any]) -> pd.DataFrame:
    """One row per branch of ``branches.parquet`` with dataset, neuron, cell types, compartment (as the global report assigns
    them; ``axon_like`` kept so the volume table shows it)."""
    from ..metadata import cell_type_binary, dataset_kind, labid_source_id
    from .datasets import _limb_number

    kind = dataset_kind(kind)
    b = branches.copy()
    b["neuron_id"] = b["neuron_id"].astype(str)
    raw_neuron = b["neuron_id"]
    if kind == "labid":
        b["neuron_id"] = b["neuron_id"].map(labid_source_id)
    b["limb_id"] = _limb_number(b["limb_id"]).fillna(0).astype(int)
    comps = meta.get("compartments", {}).get(kind, {})
    types = meta.get("cell_types", {}).get(kind, {})
    b["dataset"] = kind
    b["raw_neuron_id"] = raw_neuron
    b["cell_type"] = b["neuron_id"].map(types) if kind != "labid" else None
    b["cell_type_binary"] = b["cell_type"].map(lambda t: cell_type_binary(t) if isinstance(t, str) else None)
    b["compartment"] = [comps.get((n, int(l))) for n, l in zip(b["neuron_id"], b["limb_id"])]
    return b


def volume_table(spines: Optional[pd.DataFrame], branches: Optional[pd.DataFrame], split_of: Mapping[str, str]) -> pd.DataFrame:
    """Neurons / branches (all ok, eligible for T, for P) / spines per split part x dataset x binary type x compartment.
    ``spines``: tidy spine frame (``datasets.load_spine_frame``, unit ids ``<dataset>:<raw>``); ``branches``: ``tidy_branch_rows``."""
    keys = ["split", "dataset", "cell_type_binary", "compartment"]
    parts = []
    if spines is not None and len(spines):
        s = spines.assign(split=spines["neuron_id"].astype(str).str.split(":", n=1).str[1].map(split_of))
        g = s.fillna({k: "none" for k in keys}).groupby(keys, dropna=False)
        parts.append(g.agg(neurons_S=("neuron_id", "nunique"), spines=("neuron_id", "size")))
    if branches is not None and len(branches):
        b = branches.assign(split=branches["raw_neuron_id"].map(split_of))
        ok = b["status"].astype(str) == "ok"
        b = b.assign(ok=ok, T=ok & b["train_eligible_T"].fillna(False).astype(bool), P=ok & b["train_eligible_P"].fillna(False).astype(bool))
        g = b.fillna({k: "none" for k in keys}).groupby(keys, dropna=False)
        parts.append(g.agg(neurons_branches=("neuron_id", "nunique"), branches_ok=("ok", "sum"), branches_T=("T", "sum"), branches_P=("P", "sum")))
    if not parts:
        return pd.DataFrame(columns=keys)
    out = pd.concat(parts, axis=1).reset_index()
    for c in out.columns:
        if c not in keys:
            out[c] = out[c].fillna(0).astype(int)
    return out.sort_values(keys).reset_index(drop=True)


# ---------------------------------------------------------------------------
# stage 1: verdicts
# ---------------------------------------------------------------------------


def apply_verdicts(results: pd.DataFrame, cfg: Mapping[str, Any], *, level: str) -> pd.DataFrame:
    """``significance.run_comparisons`` results -> the protocol table: only the protocol metrics of the module, BH within
    (dataset, factor, module, stratum), the practical threshold, equivalence, verdict, relevance."""
    from ..spine_generation.evaluation.morphology_by_condition import bh_qvalues

    alpha = float(cfg["statistics"]["alpha"])
    r = results.copy()
    if not len(r):
        return r
    r["module"] = [metric_module(m, level) for m in r["metric"]]
    wanted = {(mod, m) for mod, ms in cfg["metrics"].items() for m in ms}
    r = r[[(mod, m) in wanted for mod, m in zip(r["module"], r["metric"])]].copy()
    if "stratum" not in r.columns:
        r["stratum"] = None
    r["threshold"] = [threshold(m, cfg) for m in r["metric"]]
    r["threshold_kind"] = ["abs" if is_absolute(m, cfg) else "rel" for m in r["metric"]]
    # an absolute metric must be reported as an absolute difference; the engine falls back to "abs" only for near-zero medians
    # (rows the engine could not test have no effect_kind: they become not_tested, not an error; 2026-12-06)
    kind = r["effect_kind"] if "effect_kind" in r.columns else pd.Series("abs", index=r.index)
    bad = (r["threshold_kind"] == "abs") & kind.notna() & (kind != "abs")
    if bad.any():
        raise ValueError(f"absolute metrics compared as relative: {sorted(set(r.loc[bad, 'metric']))} (pass them in abs_metrics)")
    r["q"] = np.nan
    has_p = r["p"].notna() if "p" in r.columns else pd.Series(False, index=r.index)
    for _, idx in r[has_p].groupby(FAMILY, dropna=False).groups.items():
        r.loc[idx, "q"] = bh_qvalues(r.loc[idx, "p"].to_numpy(float))
    eff, lo, hi, thr = (r[c].to_numpy(float) for c in ("effect", "ci_low", "ci_high", "threshold"))
    sig = np.isfinite(r["q"].to_numpy(float)) & (r["q"].to_numpy(float) < alpha)
    inside = np.isfinite(thr) & (lo > -thr) & (hi < thr)
    verdict = np.where(~has_p.to_numpy(), "not_tested", np.where(sig, "effect", np.where(inside, "no_effect", "undetermined")))
    r["verdict"] = verdict
    r["relevant"] = (verdict == "effect") & np.isfinite(thr) & (np.abs(eff) >= thr)
    # an undetermined verdict needs its minimal detectable effect: "could not have seen an effect smaller than this"
    r["mde_exceeds_threshold"] = np.isfinite(r["mde"].to_numpy(float)) & np.isfinite(thr) & (r["mde"].to_numpy(float) > thr)
    keep = ["dataset", "factor", "module", "stratum", "a", "b", "mode", "causal", "metric", "n_a", "n_b", "effect_kind", "effect", "ci_low",
            "ci_high", "mde", "threshold", "threshold_kind", "p", "q", "verdict", "relevant", "mde_exceeds_threshold", "interpretation", "warnings"]
    return r[[c for c in keep if c in r.columns]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# stage 2: conditions
# ---------------------------------------------------------------------------


def select_conditions(table: pd.DataFrame, cfg: Mapping[str, Any]) -> pd.DataFrame:
    """One row per (module, factor): ``decision`` = condition / not_condition / unknown_at_generation, the rule's reason, and the
    rows it rests on (``evidence``: metric, dataset, levels, effect, interval)."""
    rows = []
    for module in cfg["metrics"]:
        known = set(cfg["known_at_generation"].get(module, []))
        for factor in cfg["factors"]:
            t = table[(table["module"] == module) & (table["factor"] == factor)] if len(table) else table
            counts = {v: int((t["verdict"] == v).sum()) for v in VERDICTS} if len(t) else {v: 0 for v in VERDICTS}
            rel = t[t["relevant"]] if len(t) else t
            evidence = [f"{x.metric} ({x.dataset}" + ("" if x.dataset == f"{x.a} vs {x.b}" else f", {x.a} vs {x.b}")
                        + f"): {x.effect:+.3g} [{x.ci_low:+.3g}; {x.ci_high:+.3g}]"
                        for x in rel.sort_values("q").itertuples()] if len(rel) else []
            if factor not in known:
                decision, reason = "unknown_at_generation", "factor is not known when the module generates"
            elif len(rel):
                decision, reason = "condition", f"{len(rel)} relevant effect(s)"
            elif counts["effect"]:
                decision, reason = "not_condition", "significant effects only below the practical threshold"
            elif counts["undetermined"]:
                decision, reason = "not_condition", "no relevant effect shown; undetermined metrics remain (see the MDE)"
            elif counts["no_effect"]:
                decision, reason = "not_condition", "equivalence shown for every tested metric"
            else:
                decision, reason = "not_condition", "not testable on these data"
            rows.append({"module": module, "factor": factor, "decision": decision, "reason": reason, **{f"n_{v}": counts[v] for v in VERDICTS},
                         "evidence": " | ".join(evidence)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# markdown
# ---------------------------------------------------------------------------


def metric_name(metric: str) -> str:
    from ..branch_statistics import METRIC_INFO
    from ..quality_report import S_NAMES

    if metric in S_NAMES:
        n = S_NAMES[metric]
        return n[:1].upper() + n[1:]
    return METRIC_INFO.get(metric, {}).get("name", metric)


def _fmt(x: float, kind: str) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    if kind == "rel":
        return f"{100 * x:+.1f} %".replace(".", ",")
    return f"{x:+.3g}".replace(".", ",")


def _cell(row: Mapping[str, Any]) -> str:
    kind = row.get("effect_kind", "rel")
    v = row["verdict"]
    if v == "not_tested":
        return "не проверялось"
    text = f"{_fmt(row['effect'], kind)} [{_fmt(row['ci_low'], kind)}; {_fmt(row['ci_high'], kind)}]"
    mark = {"effect": "**есть**" + ("" if row.get("relevant") else " (ниже порога)"), "no_effect": "нет", "undetermined": f"? (МОЭ {_fmt(row['mde'], kind)})"}[v]
    return f"{text} {mark}"


def markdown_tables(table: pd.DataFrame, conditions: pd.DataFrame, cfg: Mapping[str, Any], *, title: str = "") -> str:
    """Markdown for the documentation: per module one table metric x (factor, levels, dataset), then the condition decisions."""
    lines = [f"# {title or 'Таблица реальных эффектов (протокол v2, этап 1)'}", ""]
    lines.append(f"Часть разбиения: **{cfg['split_part']}**. Ячейка: эффект (уровень a против b; относительный — в %, абсолютный — разность) "
                 "с 95 % интервалом бутстрэпа по нейронам и вердикт: **есть** — q < 0,05 (BH внутри датасет × фактор × модуль); "
                 "нет — интервал внутри практического порога; ? — не определено, рядом минимальный обнаружимый эффект (МОЭ). "
                 f"Порог: {100 * float(cfg['thresholds']['relative']):.0f} % для размерных метрик, абсолютные — "
                 + ", ".join(f"{metric_name(m)} {str(v).replace('.', ',')}" for m, v in cfg["thresholds"].get("absolute", {}).items()) + ".")
    lines.append("")
    for module in cfg["metrics"]:
        t = table[table["module"] == module]
        if not len(t):
            continue
        t = t.assign(column=t["factor"].astype(str) + ": " + t["a"].astype(str) + " / " + t["b"].astype(str)
                     + t["stratum"].map(lambda s: f" | {s}" if isinstance(s, str) and s else "") + " (" + t["dataset"].astype(str) + ")")
        cols = list(dict.fromkeys(t["column"]))
        lines += [f"## Модуль {module}", "", "| Метрика | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for m in cfg["metrics"][module]:
            tm = t[t["metric"] == m]
            if not len(tm):
                continue
            by = {r["column"]: _cell(r) for r in tm.to_dict("records")}
            lines.append(f"| {metric_name(m)} | " + " | ".join(by.get(c, "—") for c in cols) + " |")
        lines.append("")
    if conditions is not None and len(conditions):
        ru = {"condition": "условие", "not_condition": "не условие", "unknown_at_generation": "неизвестен при генерации"}
        lines += ["## Выбор условий (этап 2)", "", "| Модуль | Фактор | Решение | Основание | есть / нет / ? / не пров. |", "|---|---|---|---|---|"]
        for r in conditions.to_dict("records"):
            lines.append(f"| {r['module']} | {r['factor']} | {ru.get(r['decision'], r['decision'])} | {r['reason']}"
                         + (f": {r['evidence']}" if r["evidence"] else "") + f" | {r['n_effect']} / {r['n_no_effect']} / {r['n_undetermined']} / {r['n_not_tested']} |")
        lines.append("")
    return "\n".join(lines)


def write_json(path: Path, obj: Any) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


__all__ = ["FAMILY", "VERDICTS", "VERDICT_RU", "apply_verdicts", "check_freeze", "drop_compartments", "engine_factors", "protocol_factor_names", "file_sha256", "fingerprint", "freeze_record", "is_absolute",
           "load_protocol", "markdown_tables", "metadata_files", "metric_module", "metric_name", "select_conditions", "split_neurons",
           "table_files", "threshold", "tidy_branch_rows", "volume_table", "write_json"]
