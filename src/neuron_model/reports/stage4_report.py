"""HTML page of stage 4 of the evaluation protocol v2 (``scripts/neuron_model/protocol_stage4.py`` output folder).

Reads ``metric_shifts.csv``, ``factor_reproduction.csv``, ``seeds.csv`` and ``run_info.json`` and draws four blocks:

1. metric shifts of the twins (generator vs real, or vs the reconstruction floor) per generator x dataset x stratum: a forest plot
   with the shift in units of the practical threshold of the protocol (the band +-1 is the threshold, so relative and absolute
   metrics share one axis; the values themselves are in the hover and the table) and the verdict as colour AND word;
2. the reconstruction floor of S: for every S metric the shift of the floor (real spines through the d8_pw8 chain vs real), of the
   generator vs real and of the generator vs the floor side by side, so a shift the chain has as well is visible as such;
3. factor reproduction: effect in the generated data against the effect in the real data on the same neurons (diagonal = reproduced,
   band = +-threshold), with the stage-1 (train) verdict of the same effect;
4. seeds: the shift of the stratum "all" per seed and its range.

The page is one offline file in the project style (``html_kit``); its name is ``<date>_protocol-stage4.html``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd

from . import html_kit as K

VERDICT_RU = {"differs": "отличается", "equivalent": "совпадает", "undetermined": "не определено", "not_tested": "не проверялось",
              "descriptive": "описательно", "reproduced": "воспроизведён", "not_reproduced": "не воспроизведён"}
STRATUM_RU = {"all": "все нейроны", "cell_type_binary": "двоичный тип", "cell_type": "подробный тип", "compartment": "компартмент"}
FLOOR_NAME = "floor_d8_pw8"


def _num(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _read(folder: Path, name: str) -> pd.DataFrame:
    p = folder / name
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _metric_name(metric: str) -> str:
    try:
        from ..global_report.protocol import metric_name

        return str(metric_name(metric))
    except Exception:  # noqa: BLE001 - a missing label must not stop the page
        return metric


def _records(t: pd.DataFrame, cols: List[str]) -> List[Dict[str, Any]]:
    out = []
    for r in t.to_dict("records"):
        row = {}
        for c in cols:
            v = r.get(c)
            if isinstance(v, (float, np.floating)):
                row[c] = _num(v)
            elif isinstance(v, (np.integer,)):
                row[c] = int(v)
            elif isinstance(v, (np.bool_,)):
                row[c] = bool(v)
            elif v is None or (isinstance(v, float) and math.isnan(v)):
                row[c] = None
            else:
                row[c] = v
        out.append(row)
    return out


def load_stage4(folder: Path) -> Dict[str, Any]:
    folder = Path(folder)
    info = json.loads((folder / "run_info.json").read_text(encoding="utf-8")) if (folder / "run_info.json").exists() else {}
    return {"shifts": _read(folder, "metric_shifts.csv"), "factors": _read(folder, "factor_reproduction.csv"),
            "seeds": _read(folder, "seeds.csv"), "info": info, "folder": str(folder)}


def _scaled(value: Any, thr: Any) -> Optional[float]:
    v, t = _num(value), _num(thr)
    return v / t if v is not None and t is not None and t > 0 else None


def build_payload(tables: Mapping[str, Any]) -> Dict[str, Any]:
    sh = tables["shifts"].copy()
    fa = tables["factors"].copy()
    names: Dict[str, str] = {}
    for t in (sh, fa):
        if len(t):
            if "reference" not in t.columns:
                t["reference"] = "real"
            t["reference"] = t["reference"].fillna("real")
            for m in t["metric"].unique():
                names.setdefault(str(m), _metric_name(str(m)))
    if len(sh):
        for c in ("shift", "ci_low", "ci_high"):
            sh[f"{c}_thr"] = [_scaled(v, t) for v, t in zip(sh.get(c, pd.Series(np.nan, index=sh.index)), sh["threshold"])]
    if len(fa):
        for c in ("effect_real", "effect_generated", "difference", "ci_low", "ci_high"):
            if c in fa.columns:
                fa[f"{c}_thr"] = [_scaled(v, t) for v, t in zip(fa[c], fa["threshold"])]
    shift_cols = ["generator", "reference", "dataset", "module", "stratum_column", "stratum", "metric", "n_neurons", "threshold", "effect_kind",
                  "median_real", "median_generated", "shift", "ci_low", "ci_high", "min_margin", "q", "verdict", "relevant", "ks_p",
                  "shift_thr", "ci_low_thr", "ci_high_thr"]
    factor_cols = ["generator", "reference", "dataset", "module", "factor", "mode", "a", "b", "metric", "n_a", "n_b", "threshold", "effect_kind",
                   "effect_real", "effect_real_low", "effect_real_high", "effect_generated", "effect_generated_low", "effect_generated_high",
                   "difference", "ci_low", "ci_high", "q", "verdict", "share_reproduced", "stage1_verdict", "stage1_relevant", "stage1_effect",
                   "effect_real_thr", "effect_generated_thr", "difference_thr"]
    seeds = tables["seeds"]
    info = tables.get("info") or {}
    return {
        "shifts": _records(sh, [c for c in shift_cols if c in sh.columns]) if len(sh) else [],
        "factors": _records(fa, [c for c in factor_cols if c in fa.columns]) if len(fa) else [],
        "seeds": _records(seeds, list(seeds.columns)) if len(seeds) else [],
        "seed_columns": [c for c in seeds.columns if c.startswith("shift_")] if len(seeds) else [],
        "metric_names": names, "verdict_ru": VERDICT_RU, "stratum_ru": STRATUM_RU, "floor_name": FLOOR_NAME,
        "info": {"created": info.get("created"), "freeze": info.get("freeze"), "protocol": info.get("protocol"), "folder": tables.get("folder")},
    }


def _counts(rows: List[Mapping[str, Any]], key: str = "verdict") -> Dict[str, int]:
    out: Dict[str, int] = {}
    for r in rows:
        out[str(r.get(key))] = out.get(str(r.get(key)), 0) + 1
    return out


def summary_tiles(payload: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """One tile per generator compared with the real side (stratum "all", datasets with verdicts), and the floor if present."""
    items = []
    rows = [r for r in payload["shifts"] if r.get("stratum_column") == "all" and r.get("verdict") not in ("descriptive", "not_tested")]
    for gen in dict.fromkeys(r["generator"] for r in rows):
        g = [r for r in rows if r["generator"] == gen]
        c = _counts(g)
        note = f"совпадает {c.get('equivalent', 0)}, не определено {c.get('undetermined', 0)} из {len(g)} метрик"
        label = "пол цепочки" if gen == FLOOR_NAME else (str(gen)[:-len("_vs_floor")] + " против пола" if str(gen).endswith("_vs_floor") else str(gen))
        items.append({"label": label + ": отличается", "value": str(c.get("differs", 0)),
                      "note": note, "accent": "pink" if c.get("differs", 0) else "green"})
    fac = [r for r in payload["factors"] if r.get("verdict") not in ("descriptive", "not_tested") and r.get("reference") != "floor"]
    if fac:
        c = _counts(fac)
        items.append({"label": "эффекты факторов: не воспроизведены", "value": str(c.get("not_reproduced", 0)),
                      "note": f"воспроизведены {c.get('reproduced', 0)}, не определено {c.get('undetermined', 0)} из {len(fac)}",
                      "accent": "pink" if c.get("not_reproduced", 0) else "green"})
    return items


def report_name(payload: Mapping[str, Any]) -> str:
    import time

    date = str(payload.get("info", {}).get("created") or time.strftime("%Y-%m-%d"))[:10]
    return f"{date}_protocol-stage4.html"


def build_html(payload: Mapping[str, Any], *, title: str = "Этап 4 протокола v2: двойники против реальных") -> str:
    info = payload.get("info", {})
    meta = [x for x in (f"создано {info.get('created')}" if info.get("created") else "", f"заморозка: {Path(str(info['freeze'])).name}" if info.get("freeze") else "") if x]
    has_floor = any(r.get("generator") == FLOOR_NAME for r in payload["shifts"])
    controls = ('<div class="row ctl"><label>генератор <select id="c_gen"></select></label><label>набор данных <select id="c_ds"></select></label>'
                '<label>срез <select id="c_strat"></select></label><label class="check"><input type="checkbox" id="c_only"> только «отличается»'
                ' и «не определено»</label></div>')
    body = [
        K.header(title, "Каждый сгенерированный объект — двойник реального проверочного объекта (тот же нейрон-источник и те же условия); "
                 "модули T, P и S проверяются одними и теми же тестами с нейроном как единицей.", meta),
        K.tiles(summary_tiles(payload)) if payload["shifts"] or payload["factors"] else '<div class="empty">нет таблиц этапа 4</div>',
        K.note([
            "**Сдвиг метрики** — отношение медиан значений нейронов (сгенерированные / реальные − 1) или разность для метрик с абсолютным "
            "порогом; только нейроны, у которых есть обе стороны, поэтому сравнение парное по нейрону-источнику. Интервал 95 % — бутстрэп нейронов, "
            "q — поправка Бенджамини–Хохберга по метрикам одного генератора, набора данных, модуля и среза.",
            "Вердикт сравнивается с **практическим порогом протокола**, а не с шумом: «отличается» при q < α, «совпадает», если весь интервал "
            "внутри ±порога, иначе «не определено» (тогда min_margin — порог, при котором совпадение было бы доказано). Строки H01 описательные "
            "(решение 4 протокола): по 9 проверочным нейронам вердикт отражал бы их число, а не модель.",
            "На графике сдвиг показан **в единицах порога**: полоса ±1 — порог, поэтому относительные и абсолютные метрики стоят на одной оси. "
            "Сами значения — во всплывающей подсказке и в таблице под графиком.",
        ], title="Как читать", collapsible=True),
        K.section("Сдвиги метрик двойников", "Генератор против реальных или против пола цепочки реконструкции; точка — сдвиг, отрезок — 95 % интервал.",
                  controls + K.card("Сдвиг в единицах порога", '<div id="p_shift" class="plot l"></div><div class="legend" id="lg_shift"></div>')
                  + '<div id="t_shift" class="tablewrap"></div>', anchor="sec-shifts"),
    ]
    if has_floor:
        body.append(K.section(
            "Пол цепочки реконструкции шипиков", "Реальные шипики списка, пропущенные через ту же цепочку d8_pw8, что и двойники.",
            '<div class="row ctl"><label>генератор <select id="c_fgen"></select></label><label>набор данных <select id="c_fds"></select></label></div>'
            + K.card("Сдвиг относительно реальных и относительно пола", '<div id="p_floor" class="plot l"></div>')
            + K.note(["Серый — сдвиг самой цепочки (пол против реальных), розовый — генератор против реальных, зелёный — генератор против пола "
                      "(цепочка с обеих сторон). Если розовый и серый совпадают, а зелёный около нуля, расхождение даёт обработка, а не генератор. "
                      "Если зелёный остаётся за порогом, расхождение принадлежит генератору."], title="Как читать", collapsible=True),
            anchor="sec-floor"))
    body += [
        K.section("Воспроизведение эффектов факторов", "Эффект фактора у реальных и у сгенерированных на одних и тех же проверочных нейронах.",
                  '<div class="row ctl"><label>генератор <select id="c_agen"></select></label><label>набор данных <select id="c_ads"></select></label>'
                  '<label>фактор <select id="c_fac"></select></label></div>'
                  + K.card("Эффект модели против эффекта данных", '<div id="p_factor" class="plot l"></div><div class="legend" id="lg_factor"></div>',
                           hint="в единицах порога")
                  + K.note(["Диагональ — эффект воспроизведён в точности, полоса — ±порог вокруг неё. «Воспроизведён»: интервал разности "
                            "«модель − данные» внутри ±порога; «не воспроизведён»: разность значима. Колонка «этап 1» — вердикт того же эффекта "
                            "на обучающих нейронах: эффект, которого нет в данных, генератор не должен создавать."], title="Как читать", collapsible=True)
                  + '<div id="t_factor" class="tablewrap"></div>', anchor="sec-factors"),
        K.section("Устойчивость к зерну генерации", "Сдвиг среза «все нейроны» по каждому зерну и размах между зёрнами.",
                  '<div id="t_seeds" class="tablewrap"></div>', anchor="sec-seeds"),
        f'<footer class="page">Папка этапа 4: <span class="mono">{K.esc(info.get("folder") or "")}</span></footer>',
    ]
    css = ("<style>.ctl{margin:4px 0 12px;gap:14px}.ctl label{font-size:13px;color:var(--ink-2)}.ctl select{width:auto;min-width:150px;margin-left:6px}"
           ".tablewrap{margin-top:14px;overflow-x:auto}table.metrics td.v-differs,table.metrics td.v-not_reproduced{color:var(--bad);font-weight:600}"
           "table.metrics td.v-equivalent,table.metrics td.v-reproduced{color:var(--good)}table.metrics td{white-space:nowrap}</style>")
    return K.page(title, css + "".join(body), payload, PAGE_JS)


PAGE_JS = r"""
const SH = PAYLOAD.shifts, FA = PAYLOAD.factors, NAMES = PAYLOAD.metric_names, VRU = PAYLOAD.verdict_ru, SRU = PAYLOAD.stratum_ru;
const FLOOR = PAYLOAD.floor_name;
const VCOL = {differs: P.series_1, not_reproduced: P.series_1, equivalent: P.series_2, reproduced: P.series_2,
              undetermined: P.reference, descriptive: P.series_3, not_tested: P.muted_points};
const VSYM = {differs: 'diamond', not_reproduced: 'diamond', equivalent: 'circle', reproduced: 'circle', undetermined: 'circle-open',
              descriptive: 'square-open', not_tested: 'x'};
const uniq = a => [...new Set(a.filter(v => v !== null && v !== undefined))];
const DESC = new Set(SH.concat(FA).filter(r => r.verdict === 'descriptive').map(r => r.dataset));
const dsOrder = a => uniq(a).sort((x, y) => (DESC.has(x) - DESC.has(y)) || x.localeCompare(y));
const genLabel = g => g === FLOOR ? 'пол цепочки (реальные через d8_pw8)' : (g.endsWith('_vs_floor') ? g.replace('_vs_floor', ' против пола') : g);
function fill(sel, values, labels) {
  const s = $(sel), keep = s.value; s.innerHTML = '';
  values.forEach(v => s.append(el('option', {value: v, text: labels ? labels(v) : v})));
  if (values.includes(keep)) s.value = keep;
}
function val(r, k) { const v = r[k]; return (v === null || v === undefined) ? null : v; }
function fmtEff(v, kind) {
  if (v === null || v === undefined) return '—';
  return kind === 'rel' ? (v >= 0 ? '+' : '−') + fmt(Math.abs(100 * v), 1) + ' %' : (v >= 0 ? '+' : '−') + fmt(Math.abs(v));
}
function thrText(r) { const t = r.threshold; if (t === null) return '—'; return r.effect_kind === 'rel' ? '±' + fmt(100 * t, 0) + ' %' : '±' + fmt(t); }
function verdictCell(v) { return `<td class="v-${v}">${VRU[v] || v || '—'}</td>`; }
function legend(id, verdicts) {
  const box = $(id); box.innerHTML = '';
  verdicts.forEach(v => { const s = el('span'); s.append(swatch(VCOL[v]), document.createTextNode(VRU[v])); box.append(s); });
}
function table(id, head, rows) {
  $(id).innerHTML = rows.length ? `<table class="metrics"><thead><tr>${head.map(h => `<th>${h}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody></table>`
                                : '<div class="empty">нет строк</div>';
}
function bandShapes(y0, y1) {
  return [{type: 'rect', xref: 'x', yref: 'paper', x0: -1, x1: 1, y0: 0, y1: 1, fillcolor: P.tint_green, opacity: 0.45, line: {width: 0}, layer: 'below'},
          {type: 'line', xref: 'x', yref: 'paper', x0: 0, x1: 0, y0: 0, y1: 1, line: {color: P.ink_muted, width: 1}}];
}

// ---- 1. metric shifts
function stratumKey(r) { return r.stratum_column === 'all' ? 'all' : r.stratum_column + '=' + r.stratum; }
function stratumLabel(k) {
  if (k === 'all') return SRU.all;
  const [c, v] = k.split('='); return (SRU[c] || c) + ': ' + v;
}
function initShifts() {
  if (!SH.length) { $('p_shift').innerHTML = '<div class="empty">нет таблицы сдвигов</div>'; return; }
  fill('c_gen', uniq(SH.map(r => r.generator)), genLabel);
  const upd = () => {
    const g = $('c_gen').value;
    fill('c_ds', dsOrder(SH.filter(r => r.generator === g).map(r => r.dataset)));
    const d = $('c_ds').value;
    const keys = uniq(SH.filter(r => r.generator === g && r.dataset === d).map(stratumKey));
    keys.sort((a, b) => (a === 'all' ? -1 : b === 'all' ? 1 : a.localeCompare(b)));
    fill('c_strat', keys, stratumLabel);
    drawShifts();
  };
  $('c_gen').onchange = upd; $('c_ds').onchange = () => { const g = $('c_gen').value, d = $('c_ds').value;
    const keys = uniq(SH.filter(r => r.generator === g && r.dataset === d).map(stratumKey)).sort((a, b) => (a === 'all' ? -1 : b === 'all' ? 1 : a.localeCompare(b)));
    fill('c_strat', keys, stratumLabel); drawShifts(); };
  $('c_strat').onchange = drawShifts; $('c_only').onchange = drawShifts;
  upd();
}
function drawShifts() {
  const g = $('c_gen').value, d = $('c_ds').value, s = $('c_strat').value, only = $('c_only').checked;
  let rows = SH.filter(r => r.generator === g && r.dataset === d && stratumKey(r) === s);
  if (only) rows = rows.filter(r => r.verdict === 'differs' || r.verdict === 'undetermined');
  rows.sort((a, b) => (a.module + NAMES[a.metric]).localeCompare(b.module + NAMES[b.metric]));
  const y = rows.map(r => r.module + ' · ' + (NAMES[r.metric] || r.metric));
  const traces = [];
  for (const v of uniq(rows.map(r => r.verdict))) {
    const rr = rows.filter(r => r.verdict === v && r.shift_thr !== null);
    traces.push({type: 'scatter', mode: 'markers', name: VRU[v] || v, x: rr.map(r => r.shift_thr),
      y: rr.map(r => r.module + ' · ' + (NAMES[r.metric] || r.metric)),
      error_x: {type: 'data', symmetric: false, array: rr.map(r => r.ci_high_thr - r.shift_thr), arrayminus: rr.map(r => r.shift_thr - r.ci_low_thr),
                color: VCOL[v], thickness: 1.6, width: 0},
      marker: {color: VCOL[v], symbol: VSYM[v], size: 10, line: {color: VCOL[v], width: 1.5}},
      customdata: rr.map(r => [fmtEff(r.shift, r.effect_kind), fmtEff(r.ci_low, r.effect_kind), fmtEff(r.ci_high, r.effect_kind), thrText(r), r.n_neurons,
                               VRU[r.verdict] || r.verdict, r.q === null ? '—' : fmt(r.q)]),
      hovertemplate: '%{y}<br>сдвиг %{customdata[0]} [%{customdata[1]}; %{customdata[2]}]<br>порог %{customdata[3]}, нейронов %{customdata[4]}' +
                     '<br>%{customdata[5]}, q %{customdata[6]}<extra></extra>', showlegend: false});
  }
  const h = Math.max(240, 30 * y.length + 90);
  $('p_shift').style.height = h + 'px';
  Plotly.react('p_shift', traces, layout({margin: {l: 300, r: 24, t: 10, b: 48}, shapes: bandShapes(),
    xaxis: {title: axisTitle('Сдвиг / порог (полоса ±1 — порог протокола)'), zeroline: false},
    yaxis: {categoryorder: 'array', categoryarray: y.slice().reverse(), automargin: true}}), PLOT_CONFIG);
  legend('lg_shift', uniq(rows.map(r => r.verdict)));
  const ref = rows.length && rows[0].reference === 'floor' ? 'пол' : 'реальные';
  table('t_shift', ['модуль', 'метрика', 'нейронов', ref, 'сгенерированные', 'сдвиг [95 %]', 'порог', 'min_margin', 'q', 'вердикт', 'КС p'],
    rows.map(r => `<tr><td>${r.module}</td><td>${NAMES[r.metric] || r.metric}</td><td>${r.n_neurons}</td><td>${fmt(r.median_real)}</td>` +
      `<td>${fmt(r.median_generated)}</td><td>${fmtEff(r.shift, r.effect_kind)} [${fmtEff(r.ci_low, r.effect_kind)}; ${fmtEff(r.ci_high, r.effect_kind)}]</td>` +
      `<td>${thrText(r)}</td><td>${r.min_margin === null || r.min_margin === undefined ? '—' : (r.effect_kind === 'rel' ? fmt(100 * r.min_margin, 1) + ' %' : fmt(r.min_margin))}</td>` +
      `<td>${r.q === null || r.q === undefined ? '—' : fmt(r.q)}</td>${verdictCell(r.verdict)}<td>${r.ks_p === null || r.ks_p === undefined ? '—' : fmt(r.ks_p)}</td></tr>`));
}

// ---- 2. reconstruction floor of S
function initFloor() {
  if (!$('p_floor')) return;
  const gens = uniq(SH.filter(r => r.generator.endsWith('_vs_floor')).map(r => r.generator.replace('_vs_floor', '')));
  fill('c_fgen', gens);
  fill('c_fds', dsOrder(SH.filter(r => r.generator === FLOOR).map(r => r.dataset)));
  $('c_fgen').onchange = drawFloor; $('c_fds').onchange = drawFloor;
  drawFloor();
}
function drawFloor() {
  const g = $('c_fgen').value, d = $('c_fds').value;
  const pick = name => SH.filter(r => r.generator === name && r.dataset === d && r.stratum_column === 'all');
  const sets = [[FLOOR, 'пол против реальных', P.reference], [g, g + ' против реальных', P.series_1], [g + '_vs_floor', g + ' против пола', P.series_2]];
  const metrics = uniq(pick(FLOOR).map(r => r.metric)).sort((a, b) => (NAMES[a] || a).localeCompare(NAMES[b] || b));
  const y = metrics.map(m => NAMES[m] || m);
  const traces = sets.map(([name, label, c], i) => {
    const rows = metrics.map(m => pick(name).find(r => r.metric === m) || null);
    const ok = rows.map(r => r && r.shift_thr !== null);
    return {type: 'scatter', mode: 'markers', name: label, x: rows.map(r => r ? r.shift_thr : null), y: metrics.map((m, j) => metrics.length - 1 - j + (1 - i) * 0.22),
      marker: {color: c, size: 9, symbol: ['square', 'diamond', 'circle'][i]},
      error_x: {type: 'data', symmetric: false, array: rows.map(r => r ? r.ci_high_thr - r.shift_thr : null),
                arrayminus: rows.map(r => r ? r.shift_thr - r.ci_low_thr : null), color: c, thickness: 1.4, width: 0},
      customdata: rows.map(r => r ? [fmtEff(r.shift, r.effect_kind), fmtEff(r.ci_low, r.effect_kind), fmtEff(r.ci_high, r.effect_kind), VRU[r.verdict] || r.verdict] : ['—', '—', '—', '—']),
      text: y, hovertemplate: label + '<br>%{text}: %{customdata[0]} [%{customdata[1]}; %{customdata[2]}]<br>%{customdata[3]}<extra></extra>'};
  });
  const h = Math.max(260, 44 * y.length + 120);
  $('p_floor').style.height = h + 'px';
  Plotly.react('p_floor', traces, layout({margin: {l: 220, r: 24, t: 36, b: 48}, shapes: bandShapes(),
    legend: Object.assign({}, THEME.legend, {orientation: 'h', x: 0, y: 1.0, yanchor: 'bottom'}),
    xaxis: {title: axisTitle('Сдвиг / порог'), zeroline: false},
    yaxis: {tickmode: 'array', tickvals: metrics.map((m, j) => metrics.length - 1 - j), ticktext: y, range: [-0.6, metrics.length - 0.4], automargin: true, zeroline: false}}), PLOT_CONFIG);
}

// ---- 3. factor reproduction
function initFactors() {
  const rows = FA.filter(r => r.verdict !== 'not_tested');
  if (!rows.length) { $('p_factor').innerHTML = '<div class="empty">нет таблицы эффектов факторов</div>'; return; }
  fill('c_agen', uniq(rows.map(r => r.generator)), genLabel);
  const upd = () => {
    const g = $('c_agen').value;
    fill('c_ads', dsOrder(rows.filter(r => r.generator === g).map(r => r.dataset)));
    const d = $('c_ads').value;
    fill('c_fac', ['все'].concat(uniq(rows.filter(r => r.generator === g && r.dataset === d).map(r => r.factor))));
    drawFactors();
  };
  $('c_agen').onchange = upd;
  $('c_ads').onchange = () => { const g = $('c_agen').value, d = $('c_ads').value;
    fill('c_fac', ['все'].concat(uniq(rows.filter(r => r.generator === g && r.dataset === d).map(r => r.factor)))); drawFactors(); };
  $('c_fac').onchange = drawFactors;
  upd();
}
function drawFactors() {
  const g = $('c_agen').value, d = $('c_ads').value, f = $('c_fac').value;
  const rows = FA.filter(r => r.verdict !== 'not_tested' && r.generator === g && r.dataset === d && (f === 'все' || r.factor === f));
  const pts = rows.filter(r => r.effect_real_thr !== null && r.effect_generated_thr !== null);
  let lim = 2;
  pts.forEach(r => { lim = Math.max(lim, Math.abs(r.effect_real_thr) * 1.1, Math.abs(r.effect_generated_thr) * 1.1); });
  const traces = [{type: 'scatter', mode: 'lines', x: [-lim, lim, lim, -lim, -lim], y: [-lim - 1, lim - 1, lim + 1, -lim + 1, -lim - 1], fill: 'toself',
                   fillcolor: P.tint_green, opacity: 0.5, line: {width: 0}, hoverinfo: 'skip', showlegend: false},
                  {type: 'scatter', mode: 'lines', x: [-lim, lim], y: [-lim, lim], line: {color: P.ink_muted, width: 1, dash: 'dot'}, hoverinfo: 'skip', showlegend: false}];
  for (const v of uniq(pts.map(r => r.verdict))) {
    const rr = pts.filter(r => r.verdict === v);
    traces.push({type: 'scatter', mode: 'markers', name: VRU[v] || v, x: rr.map(r => r.effect_real_thr), y: rr.map(r => r.effect_generated_thr),
      marker: {color: VCOL[v], symbol: VSYM[v], size: 10, line: {color: VCOL[v], width: 1.5}}, showlegend: false,
      customdata: rr.map(r => [r.module, r.factor, r.a + ' / ' + r.b, NAMES[r.metric] || r.metric, fmtEff(r.effect_real, r.effect_kind),
                               fmtEff(r.effect_generated, r.effect_kind), fmtEff(r.difference, r.effect_kind), VRU[r.verdict] || r.verdict, r.stage1_verdict || '—']),
      hovertemplate: '%{customdata[0]} · %{customdata[1]} %{customdata[2]}<br>%{customdata[3]}<br>данные %{customdata[4]}, модель %{customdata[5]}' +
                     ' (разность %{customdata[6]})<br>%{customdata[7]}; этап 1: %{customdata[8]}<extra></extra>'});
  }
  Plotly.react('p_factor', traces, layout({xaxis: {title: axisTitle('Эффект в реальных данных / порог'), range: [-lim, lim], zeroline: true},
    yaxis: {title: axisTitle('Эффект у сгенерированных / порог'), range: [-lim, lim], zeroline: true, scaleanchor: 'x'}}), PLOT_CONFIG);
  legend('lg_factor', uniq(pts.map(r => r.verdict)));
  const order = {not_reproduced: 0, undetermined: 1, descriptive: 2, reproduced: 3};
  const sorted = rows.slice().sort((a, b) => (order[a.verdict] ?? 9) - (order[b.verdict] ?? 9) || (a.module + a.factor + a.metric).localeCompare(b.module + b.factor + b.metric));
  table('t_factor', ['модуль', 'фактор', 'a / b', 'метрика', 'данные [95 %]', 'модель [95 %]', 'разность [95 %]', 'порог', 'вердикт', 'этап 1'],
    sorted.map(r => `<tr><td>${r.module}</td><td>${r.factor}</td><td>${r.a} / ${r.b}</td><td>${NAMES[r.metric] || r.metric}</td>` +
      `<td>${fmtEff(r.effect_real, r.effect_kind)} [${fmtEff(r.effect_real_low, r.effect_kind)}; ${fmtEff(r.effect_real_high, r.effect_kind)}]</td>` +
      `<td>${fmtEff(r.effect_generated, r.effect_kind)} [${fmtEff(r.effect_generated_low, r.effect_kind)}; ${fmtEff(r.effect_generated_high, r.effect_kind)}]</td>` +
      `<td>${fmtEff(r.difference, r.effect_kind)} [${fmtEff(r.ci_low, r.effect_kind)}; ${fmtEff(r.ci_high, r.effect_kind)}]</td><td>${thrText(r)}</td>` +
      `${verdictCell(r.verdict)}<td>${(r.stage1_verdict || '—') + (r.stage1_relevant ? ' (сущ.)' : '')}</td></tr>`));
}

// ---- 4. seeds
function drawSeeds() {
  const S = PAYLOAD.seeds, cols = PAYLOAD.seed_columns;
  if (!S.length) { $('t_seeds').innerHTML = '<div class="empty">одно зерно или таблица зёрен не строилась</div>'; return; }
  const kind = r => { const m = SH.find(x => x.generator === r.generator && x.dataset === r.dataset && x.metric === r.metric && x.stratum_column === 'all'); return m ? m.effect_kind : 'rel'; };
  table('t_seeds', ['генератор', 'набор', 'модуль', 'метрика'].concat(cols.map(c => c.replace('shift_', ''))).concat(['размах']),
    S.map(r => `<tr><td>${genLabel(r.generator)}</td><td>${r.dataset}</td><td>${r.module}</td><td>${NAMES[r.metric] || r.metric}</td>` +
      cols.map(c => `<td>${fmtEff(r[c], kind(r))}</td>`).join('') + `<td>${fmtEff(r.seed_range, kind(r))}</td></tr>`));
}

initShifts(); initFloor(); initFactors(); drawSeeds();
"""


def write_report(folder: Path, out: Optional[Path] = None) -> Path:
    payload = build_payload(load_stage4(Path(folder)))
    path = Path(out) if out is not None else Path(folder) / report_name(payload)
    path.write_text(build_html(payload), encoding="utf-8")
    return path


__all__ = ["build_html", "build_payload", "load_stage4", "report_name", "summary_tiles", "write_report"]
