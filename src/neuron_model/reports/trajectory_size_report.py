"""Page of chain AV (size penalty of MoGen on the sampling trajectory, 2026-11-30): monitor curves of the size distance
against the training and the validation real clouds, median size ratios, Flow Matching loss curves, penalty diagnostics
(gradient norms and the balancing factor), the checkpoint selection and the cloud size of the chosen checkpoints.

Data: ``<run>/logs/metrics_{val,train}.jsonl``, ``<run>/training_curves/curves.csv``, ``<run>/config.yaml``, the
selection folder of ``select_size_checkpoint.py`` and ``summary.csv`` of ``cloud_size_diagnostics.py``.

Training logs written before 2026-12-01 averaged every metric over ALL steps of the logging window, so the metrics of
a penalty computed once per ``every`` steps are too small by (window steps / penalty steps); they are rescaled here
(the penalty steps of a window are known exactly: optimizer steps t in [previous log step, log step) with t % every == 0).
Logs with ``per_key_mean`` are already right.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from . import html_kit as K

PENALTY_KEYS = ("size_ed", "size_gap_radial", "size_gap_axial", "size_gap_radial_median", "size_grad_fm", "size_grad_energy", "size_lambda")
CLOUD_MEASURES = (("radial_rms_nm", "Расстояние от оси (rms)"), ("length_nm", "Длина"), ("hull_volume_nm3", "Объём оболочки"),
                  ("surface_noise_nm", "Шум поверхности"), ("head_radius_nm", "Радиус головки"), ("neck_radius_nm", "Радиус шейки"))


def _jsonl(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.DataFrame([json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()])


def penalty_every(run: Path) -> Optional[int]:
    cfg_path = Path(run) / "config.yaml"
    if not cfg_path.exists():
        return None
    from ..spine_generation.experiment.config import load_config

    energy = (load_config(cfg_path).get("flow") or {}).get("size_energy") or {}
    return int(energy.get("every", 8)) if energy and float(energy.get("ratio", 0) or 0) > 0 else None


def rescale_old_train_log(train: pd.DataFrame, every: Optional[int]) -> pd.DataFrame:
    """Undo the dilution of penalty metrics in logs without ``per_key_mean`` (see the module docstring)."""
    if train.empty or every is None or ("per_key_mean" in train and train["per_key_mean"].fillna(False).all()):
        return train
    t = train.sort_values("step").reset_index(drop=True).copy()
    prev = np.concatenate([[0], t["step"].to_numpy()[:-1]])
    steps = t["step"].to_numpy()
    n_window = steps - prev
    n_pen = np.array([sum(1 for s in range(a, b) if s % every == 0) for a, b in zip(prev, steps)])
    factor = np.where(n_pen > 0, n_window / np.maximum(n_pen, 1), np.nan)
    for key in PENALTY_KEYS:
        if key in t:
            t[key] = t[key] * factor
    t["rescaled_penalty_metrics"] = True
    return t


def load_run_data(label: str, run: Path) -> Dict[str, Any]:
    run = Path(run)
    val = _jsonl(run / "logs" / "metrics_val.jsonl")
    if not val.empty:
        val = val.drop_duplicates("step", keep="last").sort_values("step")
    every = penalty_every(run)
    train = rescale_old_train_log(_jsonl(run / "logs" / "metrics_train.jsonl"), every)
    curves_path = run / "training_curves" / "curves.csv"
    curves = pd.read_csv(curves_path) if curves_path.exists() else pd.DataFrame()

    def cols(frame, names):
        return {n: K.clean_floats(frame[n].tolist()) if n in frame else None for n in names}

    val_names = ["val_loss", "val_sample_size_ed", "val_sample_size_ed_se", "val_sample_size_ed_val", "val_sample_size_ed_val_se",
                 "val_sample_gap_radial", "val_sample_gap_axial", "val_sample_gap_val_radial", "val_sample_gap_val_axial"]
    return {
        "label": label, "run": str(run), "penalty_every": every,
        "val": {"step": val["step"].tolist() if not val.empty else [], **(cols(val, val_names) if not val.empty else {})},
        "curves": {"step": curves["step"].tolist() if not curves.empty else [],
                   **(cols(curves, ["val_loss", "val_loss_se", "train_loss", "train_loss_se"]) if not curves.empty else {})},
        "train": {"step": train["step"].tolist() if not train.empty else [],
                  **(cols(train, ["fm_loss", "grad_norm", *PENALTY_KEYS]) if not train.empty else {})},
        "rescaled": bool(not train.empty and "rescaled_penalty_metrics" in train),
    }


def load_cloud_summary(folder: Optional[Path]) -> List[Dict[str, Any]]:
    if folder is None or not (Path(folder) / "summary.csv").exists():
        return []
    t = pd.read_csv(Path(folder) / "summary.csv")
    keep = [m for m, _ in CLOUD_MEASURES]
    t = t[t["measure"].isin(keep)]
    return [{k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in r.items()} for r in t.to_dict(orient="records")]


def build_payload(runs: Sequence[Mapping[str, Any]], selection: Optional[Mapping[str, Any]], clouds: List[Dict[str, Any]],
                  steps32: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {"runs": list(runs), "selection": selection, "clouds": clouds, "steps32": steps32,
            "measures": [{"key": k, "title": t} for k, t in CLOUD_MEASURES]}


def _fmt(v, d=4):
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{d}f}".replace(".", ",")


def build_html(payload: Mapping[str, Any], *, title: str = "Штраф на размер по траектории выборки") -> str:
    sel = payload.get("selection")
    tile_items = []
    if sel:
        if sel.get("start"):
            tile_items.append({"label": "Старт: модель A", "value": _fmt(sel["start"]["ed"]), "note": f"± {_fmt(sel['start']['ed_se'])}, расстояние до проверочных облаков"})
        c = sel["control"]
        tile_items.append({"label": f"Контроль, шаг {c['step']}", "value": _fmt(c["ed"]), "note": f"± {_fmt(c['ed_se'])}"})
        for v in sel["variants"]:
            tile_items.append({"label": f"{v['label']}, шаг {v['step']}", "value": _fmt(v["ed"]),
                               "note": f"± {_fmt(v['ed_se'])}; эффект {'есть' if v['effective'] else 'не доказан'}",
                               "accent": "green" if v["effective"] else "pink"})
        tile_items.append({"label": "Полная оценка сеток (AW)", "value": "да" if sel["go_full_evaluation"] else "нет",
                           "note": f"лучший вариант: {sel['best'] or 'нет'}", "accent": "green" if sel["go_full_evaluation"] else "pink"})
    rescaled = [r["label"] for r in payload["runs"] if r.get("rescaled")]
    intro = K.note([
        "Модель A продолжена 6000 шагов в трёх вариантах: со штрафом на размер силы 1 и 3 и без штрафа (контроль). Штраф сравнивает "
        "распределение логарифмов радиального и осевого размера облаков, полученных из чистого шума тем же решателем, что и генерация, "
        "с распределением у реальных обучающих облаков. Мера сравнения **энергетическое расстояние**: оно равно нулю только при совпадении "
        "распределений, поэтому, в отличие от штрафа на среднее (цепочка AQ), не допускает решения, при котором все облака одного размера.",
        "Монитор на шаге 0 и каждые 1000 шагов генерирует 64 облака из фиксированного шума обычным решателем (100 шагов) и считает "
        "расстояние до обучающих и до проверочных реальных облаков с погрешностью складного ножа по облакам. **Если штраф подгоняет размер "
        "под обучающие облака, а не под совокупность, кривая до проверочных облаков отстанет от кривой до обучающих.**",
        "Контрольная точка и вариант выбраны правилом, заявленным до запуска (z = 2): последняя точка, если более ранняя не лучше по расстоянию "
        "до проверочных облаков сверх 2 SE при проверочной потере FM не хуже контроля сверх 2 SE; вариант засчитан, если лучше контроля сверх 2 SE.",
    ], title="Что показано")
    rescale_note = K.note([
        "Журналы обучения " + ", ".join(rescaled) + " записаны до исправления усреднения (2026-12-01): метрики штрафа делились на число всех "
        "шагов окна, а не шагов со штрафом. На графиках они **пересчитаны** умножением на отношение этих чисел, которое известно точно.",
    ], tone="pink") if rescaled else ""

    def plot_card(pid, card_title, hint=""):
        return K.card(card_title, f'<div id="{pid}" class="plot"></div>', hint=hint)

    body = [
        K.header(title, "Цепочка AV: MoGen A, продолжение 6000 шагов, dev-разбиение", [f"прогонов: {len(payload['runs'])}"]),
        K.tiles(tile_items) if tile_items else "",
        intro, rescale_note,
        K.section("Расстояние до реальных облаков по шагам", "64 облака из фиксированного шума, 100 шагов решателя; полоса — ±1 SE (складной нож).",
                  '<div class="grid2">' + plot_card("p_ed_val", "До проверочных облаков (dev val)", "по нему выбирается точка")
                  + plot_card("p_ed_train", "До обучающих облаков") + "</div>"
                  + K.note(["Ноль соответствует генератору с реальным распределением размеров; ниже кривая — ближе распределение. Сравнивать "
                            "варианты нужно с контролем на тех же шагах: часть изменения даёт само продолжение обучения."],
                           title="Как читать", collapsible=True), anchor="sec-ed"),
        K.section("Медианный размер относительно реальных облаков", "exp(медиана log размера − реальная медиана); 1 — совпадение. У A радиальный ×1,12.",
                  '<div class="grid2">' + plot_card("p_gap_radial", "Радиальный размер") + plot_card("p_gap_axial", "Осевой размер") + "</div>",
                  anchor="sec-gap"),
        K.section("Потеря flow matching", "Одна оценка для всех сохранённых точек (eval_training_curves.py): сплошная — проверочная, пунктир — обучающая; полоса ±1 SE.",
                  plot_card("p_fm", "Потеря flow matching") + K.note([
                      "Штраф не должен ухудшать основную потерю сверх шума: в AQ проверочная потеря росла (0,2935 → 0,299). Точка, у которой "
                      "проверочная потеря хуже контроля на том же шаге больше чем на 2 SE, правилом выбора не допускается."], title="Как читать", collapsible=True),
                  anchor="sec-fm"),
        K.section("Диагностика штрафа", "Средние по окнам журнала обучения (100 шагов) только по шагам со штрафом.",
                  '<div class="grid2">' + plot_card("p_grad", "Нормы градиентов", "лог. шкала") + plot_card("p_lambda", "Множитель уравнивания λ", "лог. шкала") + "</div>"
                  + plot_card("p_train_ed", "Энергетическое расстояние на шагах обучения (4 облака, 32 шага)")
                  + K.note(["Норма градиента штрафа после уравнивания равна ratio × норма градиента FM той же порции (в AQ без уравнивания она была "
                            "в 30–1000 раз больше и после отсечения до 0,1 почти вытесняла основную потерю). λ показывает, во сколько раз пришлось "
                            "уменьшить или увеличить исходный градиент штрафа. Расстояние на шагах обучения шумное: 4 облака на шаг."],
                           title="Как читать", collapsible=True), anchor="sec-diag"),
        K.section("Выбор контрольной точки", "Правило z = 2, заявленное до запуска (select_size_checkpoint.py).", '<div id="t_sel"></div>', anchor="sec-sel"),
        K.section("Размер облаков выбранных точек", "300 облаков на модель (AV6) против реальных облаков тех же тестовых шипиков; 95 % интервал — бутстрэп с перевыборкой нейронов.",
                  '<div id="t_clouds"></div>' + K.note(["Отношение медиан 1 — совпадение; p99 / реальный p99 ниже 1 означает сжатый верхний хвост "
                                                        "(в AQ 0,4–0,5 — схлопывание распределения)."], title="Как читать", collapsible=True), anchor="sec-clouds"),
        K.section("Проверка: 32 шага решателя против 100", "Размер облаков модели A (AV0): штраф видит размер того решателя, которым генерируют, если отношения совпадают.",
                  '<div id="t_steps32"></div>', anchor="sec-steps32"),
    ]
    css = "<style>.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:16px}.plot{height:340px}" \
          "table.t{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}" \
          "table.t th,table.t td{border-bottom:1px solid var(--border,#e6e6ea);padding:6px 8px;text-align:right}" \
          "table.t th:first-child,table.t td:first-child{text-align:left}</style>"
    return K.page(title, css + "".join(body), payload, PAGE_JS)


PAGE_JS = r"""
const RUNS = PAYLOAD.runs;
const COLORS = [P.series_1, P.series_2, P.series_3, P.reference];
function color(i, r) { return /ctrl|control|контроль/i.test(r.label) ? P.reference : COLORS[i % 3]; }
function hexA(h, a) { const n = parseInt(h.slice(1), 16); return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`; }
function band(x, y, se, c, name, dash) {
  const out = [];
  if (se) {
    const xs = [], up = [], lo = [];
    x.forEach((v, i) => { if (y[i] !== null && se[i] !== null) { xs.push(v); up.push(y[i] + se[i]); lo.push(y[i] - se[i]); } });
    out.push({x: xs.concat(xs.slice().reverse()), y: up.concat(lo.slice().reverse()), fill: 'toself', fillcolor: hexA(c, 0.15),
              mode: 'lines', line: {width: 0}, hoverinfo: 'skip', showlegend: false, type: 'scatter'});
  }
  out.push({x: x, y: y, name: name, type: 'scatter', mode: 'lines+markers', line: {color: c, width: 2, dash: dash || 'solid'},
            marker: {size: 8, color: c}, hovertemplate: name + '<br>шаг %{x}<br>%{y:.4f}<extra></extra>'});
  return out;
}
function draw(id, traces, ytitle, extra) {
  if (!traces.length) { $(id).textContent = 'нет данных'; return; }
  Plotly.newPlot(id, traces, layout(Object.assign({xaxis: {title: axisTitle('Шаг')}, yaxis: {title: axisTitle(ytitle)}}, extra || {})), PLOT_CONFIG);
}
const tr = (key, sekey, src, transform) => RUNS.flatMap((r, i) => {
  const d = r[src]; if (!d || !d[key]) return [];
  const y = transform ? d[key].map(v => v === null ? null : transform(v)) : d[key];
  return band(d.step, y, sekey ? d[sekey] : null, color(i, r), r.label);
});
draw('p_ed_val', tr('val_sample_size_ed_val', 'val_sample_size_ed_val_se', 'val'), 'Энергетическое расстояние');
draw('p_ed_train', tr('val_sample_size_ed', 'val_sample_size_ed_se', 'val'), 'Энергетическое расстояние');
const one = {shapes: [{type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 1, y1: 1, line: {color: P.ink_muted, dash: 'dot', width: 1}}]};
draw('p_gap_radial', tr('val_sample_gap_val_radial', null, 'val', Math.exp), 'Медиана / реальная медиана', one);
draw('p_gap_axial', tr('val_sample_gap_val_axial', null, 'val', Math.exp), 'Медиана / реальная медиана', one);
draw('p_fm', RUNS.flatMap((r, i) => {
  const d = r.curves; if (!d || !d.val_loss) return [];
  return band(d.step, d.val_loss, d.val_loss_se, color(i, r), r.label + ': проверка').concat(
         d.train_loss ? band(d.step, d.train_loss, d.train_loss_se, color(i, r), r.label + ': обучение', 'dash') : []);
}), 'Потеря flow matching');
const pen = RUNS.map((r, i) => [r, i]).filter(([r]) => r.train && r.train.size_lambda);
draw('p_grad', pen.flatMap(([r, i]) => [
  {x: r.train.step, y: r.train.size_grad_fm, name: r.label + ': FM', type: 'scatter', mode: 'lines', line: {color: color(i, r), width: 2}},
  {x: r.train.step, y: r.train.size_grad_energy, name: r.label + ': штраф (до уравнивания)', type: 'scatter', mode: 'lines', line: {color: color(i, r), width: 2, dash: 'dot'}}]),
  'Норма градиента', {yaxis: {type: 'log', title: axisTitle('Норма градиента')}});
draw('p_lambda', pen.map(([r, i]) => ({x: r.train.step, y: r.train.size_lambda, name: r.label, type: 'scatter', mode: 'lines', line: {color: color(i, r), width: 2}})),
  'λ', {yaxis: {type: 'log', title: axisTitle('λ')}});
draw('p_train_ed', pen.map(([r, i]) => ({x: r.train.step, y: r.train.size_ed, name: r.label, type: 'scatter', mode: 'lines', line: {color: color(i, r), width: 2}})),
  'Энергетическое расстояние');

function table(id, head, rows) {
  if (!rows.length) { $(id).textContent = 'нет данных'; return; }
  const t = el('table', {class: 't'});
  t.append(el('tr', {}, head.map(h => el('th', {text: h}))));
  for (const r of rows) t.append(el('tr', {}, r.map(c => el('td', {text: c}))));
  $(id).append(t);
}
const SEL = PAYLOAD.selection;
if (SEL) {
  const rows = [];
  for (const v of SEL.variants) for (const r of v.table) rows.push([v.label, r.step, fmt(r.ed, 4) + ' ± ' + fmt(r.ed_se, 4),
    r.fm_diff_vs_control === null ? '—' : fmt(r.fm_diff_vs_control, 4), r.admissible ? 'да' : 'нет', r.step === v.step ? 'выбрана' : '']);
  table('t_sel', ['Вариант', 'Шаг', 'Расстояние ± SE', 'Потеря FM − контроль', 'Допустима', ''], rows);
} else { $('t_sel').textContent = 'нет данных выбора'; }
function cloudTable(id, data) {
  const rows = [];
  for (const m of PAYLOAD.measures) for (const r of data.filter(r => r.measure === m.key))
    rows.push([m.title, r.set, fmt(r.ratio_to_ref, 3), '[' + fmt(r.ratio_lo, 3) + '; ' + fmt(r.ratio_hi, 3) + ']', fmt(r.p99_ratio_to_ref, 3), r.n]);
  table(id, ['Мера', 'Набор', 'Медиана / реальная', '95 % интервал', 'p99 / реальный p99', 'n'], rows);
}
cloudTable('t_clouds', PAYLOAD.clouds);
cloudTable('t_steps32', PAYLOAD.steps32);
"""
