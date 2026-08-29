"""
Phase 1 / Deliverable 4 — Mini HTML reporting skill.

This is a trimmed adaptation of the team's htmlify skill
(/mnt/skills/user/htmlify/scripts/htmlify.py) — same core mechanics
(auto field classification, sortable/filterable/searchable table,
auto-generated glossary, fully self-contained dark-theme HTML, no CDN,
no server, no build step) — plus one addition htmlify doesn't need
since it handles arbitrary JSON rather than a fixed report shape: a
stat-card header for at-a-glance summary numbers (pass rate, priority
breakdown, quality-gate result).

Pure code, no LLM calls — the deliberate "library" half of the
agentic/code mix (Guideline 1). Deliverable 3 (test plan) and
Deliverable 5 (execution report) both render through this module
instead of each hand-rolling HTML, which is the "automate repetitive
reporting" proof of capability.

FDE/SA references (technical-teachings.md):
  - "Design for deployments in private networks and air-gapped
    environments." — self-contained, no external asset loads.
  - "Use deterministic checks for schema, correctness, citations, policy
    compliance, and other machine-verifiable requirements."
"""

from __future__ import annotations

import html as _html
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ── field classification (same patterns as htmlify) ──────────────────────────
JUSTIFICATION_KEYS = re.compile(
    r"^(justification|reason|rationale|why|decision|verdict|comment|explanation)$", re.I
)
DESCRIPTION_KEYS = re.compile(
    r"^(description|summary|details?|body|overview|about|blurb)$", re.I
)
RECENCY_KEYS = re.compile(
    r"(updated_at|last_updated|last_touch|last_modified|modified_at|created_at|"
    r"date|timestamp|time|when|at)$", re.I
)
QUANTITY_KEYS = re.compile(
    r"(_count|_num|_total|_size|_length|_score|count$|num$|total$|size$|score$)", re.I
)
CATEGORICAL_MAX_UNIQUE = 20


def _humanize(key: str) -> str:
    key = re.sub(r"([A-Z])", r" \1", key)
    key = key.replace("_", " ").replace("-", " ")
    return " ".join(w.capitalize() for w in key.split())


def _is_categorical(values: list) -> bool:
    non_null = [v for v in values if v is not None and v != ""]
    if not non_null:
        return False
    if not all(isinstance(v, (str, bool)) for v in non_null):
        return False
    return len(set(str(v) for v in non_null)) <= CATEGORICAL_MAX_UNIQUE


def _classify_key(key: str) -> str:
    if JUSTIFICATION_KEYS.match(key):
        return "justification"
    if DESCRIPTION_KEYS.match(key):
        return "description"
    if RECENCY_KEYS.search(key):
        return "recency"
    if QUANTITY_KEYS.search(key):
        return "quantity"
    return "normal"


@dataclass
class StatCard:
    label: str
    value: str
    tone: str = "neutral"  # neutral | good | bad


CSS = """
<style>
:root{--bg:#0f1117;--surface:#161622;--border:#252540;--text:#e0e0e0;
  --muted:#888;--accent:#3b7dd8;--just-bg:#1a2520;--just-fg:#7ecea0;
  --badge-bg:#252540;--badge-fg:#aaa;--pass:#1f8a5a;--fail:#c0392b;
  --font:system-ui,sans-serif}
*{box-sizing:border-box;margin:0;padding:0}
body{font:14px/1.6 var(--font);background:var(--bg);color:var(--text);padding:24px}
h1{font-size:22px;font-weight:700;color:#fff;margin-bottom:4px}
.subtitle{color:var(--muted);font-size:13px;margin-bottom:20px}
.topbar{display:flex;align-items:center;justify-content:space-between;margin-bottom:20px}
.glossary-link{color:var(--accent);font-size:13px;text-decoration:none}
.glossary-link:hover{text-decoration:underline}
/* stat cards */
.stat-grid{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:20px}
.stat-card{background:var(--surface);border-radius:8px;padding:14px 18px;
  border-top:3px solid var(--accent);min-width:150px;flex:1}
.stat-card.good{border-top-color:var(--pass)}
.stat-card.bad{border-top-color:var(--fail)}
.stat-value{font-size:24px;font-weight:700;color:#fff}
.stat-card.good .stat-value{color:var(--pass)}
.stat-card.bad .stat-value{color:var(--fail)}
.stat-label{font-size:12px;color:var(--muted);margin-top:2px}
/* filters */
.filters{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:16px}
.filter-group{display:flex;flex-direction:column;gap:2px}
.filter-label{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.05em}
select{background:var(--surface);color:var(--text);border:1px solid var(--border);
  padding:5px 10px;border-radius:5px;font-size:13px;cursor:pointer}
select:focus{outline:1px solid var(--accent)}
.search{padding:7px 12px;background:var(--surface);border:1px solid var(--border);
  border-radius:5px;color:var(--text);font-size:13px;width:280px;margin-bottom:12px}
.table-wrap{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:13px}
th{background:var(--surface);padding:9px 12px;text-align:left;color:var(--muted);
   font-size:11px;text-transform:uppercase;letter-spacing:.05em;cursor:pointer;
   white-space:nowrap;border-bottom:1px solid var(--border)}
th:hover{color:var(--text)}
th.sort-asc::after{content:" ↑"}
th.sort-desc::after{content:" ↓"}
td{padding:8px 12px;border-bottom:1px solid var(--border);vertical-align:top}
tr:hover td{background:rgba(255,255,255,.02)}
td.just{background:var(--just-bg);color:var(--just-fg);font-size:12px}
td.null{color:var(--muted)}
td.num{text-align:right;font-variant-numeric:tabular-nums}
tr.status-pass td:first-child{border-left:3px solid var(--pass)}
tr.status-fail td:first-child{border-left:3px solid var(--fail)}
details summary.desc-toggle{cursor:pointer;color:var(--muted);font-size:12px;list-style:none}
details summary.desc-toggle:hover{color:var(--text)}
.desc-body,.json-body{margin-top:6px;font-size:12px;color:var(--text);
  white-space:pre-wrap;line-height:1.5}
.badge{display:inline-block;padding:1px 6px;border-radius:8px;font-size:11px;
  background:var(--badge-bg);color:var(--badge-fg);margin-left:4px}
.count{font-size:12px;color:var(--muted);margin-bottom:10px}
.glossary{margin-top:48px;border-top:1px solid var(--border);padding-top:24px}
.glossary h2{font-size:15px;margin-bottom:12px;color:var(--text)}
.glossary-grid{display:grid;grid-template-columns:200px 1fr;gap:6px 16px;font-size:13px}
.gl-key{color:var(--accent);font-weight:500}
.gl-val{color:var(--muted)}
footer{margin-top:32px;font-size:12px;color:var(--muted)}
footer ul{padding-left:18px;margin-top:6px}
</style>
"""

JS_TEMPLATE = """
<script>
const ALL = __ROWS_JSON__;
let filtered = ALL.slice();
let sortCol = null, sortAsc = true;

function getVal(row, col) {
  const v = row[col];
  if (v === null || v === undefined) return '';
  if (typeof v === 'object') return JSON.stringify(v);
  return String(v);
}

function render() {
  const tbody = document.getElementById('tbody');
  const cols = __COLS_JSON__;
  const kinds = __KINDS_JSON__;
  const statusField = __STATUS_FIELD_JSON__;
  tbody.innerHTML = filtered.map(row => {
    let rowClass = '';
    if (statusField) {
      const s = String(row[statusField] || '').toLowerCase();
      if (s === 'pass' || s === 'true' || s === 'correct') rowClass = ' class="status-pass"';
      else if (s === 'fail' || s === 'false' || s === 'incorrect') rowClass = ' class="status-fail"';
    }
    return '<tr' + rowClass + '>' + cols.map(c => renderCell(row[c], kinds[c])).join('') + '</tr>';
  }).join('');
  document.getElementById('count').textContent = filtered.length + ' of ' + ALL.length + ' rows';
}

function renderCell(value, kind) {
  if (value === null || value === undefined || value === '') return '<td class="null">—</td>';
  const esc = String(value).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  if (kind === 'justification') return '<td class="just">' + esc + '</td>';
  if (kind === 'description') {
    const short = esc.length > 80 ? esc.slice(0,80) + '…' : esc;
    return '<td><details><summary class="desc-toggle">' + short + '</summary><div class="desc-body">' + esc + '</div></details></td>';
  }
  if (kind === 'recency') {
    const badge = daysAgo(esc);
    return '<td>' + esc + (badge ? ' <span class="badge">' + badge + '</span>' : '') + '</td>';
  }
  if (kind === 'quantity') {
    const n = parseFloat(esc);
    return '<td class="num">' + (isNaN(n) ? esc : n.toLocaleString(undefined,{maximumFractionDigits:2})) + '</td>';
  }
  if (typeof value === 'object') {
    const pretty = JSON.stringify(value, null, 2).replace(/&/g,'&amp;').replace(/</g,'&lt;');
    return '<td><details><summary class="desc-toggle">[expand]</summary><pre class="json-body">' + pretty + '</pre></details></td>';
  }
  return '<td>' + esc + '</td>';
}

function daysAgo(s) {
  const d = new Date(s);
  if (isNaN(d)) return null;
  const days = Math.floor((Date.now() - d) / 86400000);
  if (days < 0 || days > 3650) return null;
  return days === 0 ? 'today' : days + 'd ago';
}

function applyFilters() {
  const q = document.getElementById('search').value.toLowerCase();
  const selects = document.querySelectorAll('.dim-filter');
  const dims = {};
  selects.forEach(s => { if (s.value) dims[s.dataset.col] = s.value.toLowerCase(); });

  filtered = ALL.filter(row => {
    if (q && !JSON.stringify(row).toLowerCase().includes(q)) return false;
    for (const [col, val] of Object.entries(dims)) {
      if (String(row[col] ?? '').toLowerCase() !== val) return false;
    }
    return true;
  });
  render();
}

function sortBy(col) {
  if (sortCol === col) { sortAsc = !sortAsc; }
  else { sortCol = col; sortAsc = true; }
  document.querySelectorAll('th').forEach(th => {
    th.classList.remove('sort-asc','sort-desc');
    if (th.dataset.col === col) th.classList.add(sortAsc ? 'sort-asc' : 'sort-desc');
  });
  filtered.sort((a,b) => {
    const av = getVal(a,col), bv = getVal(b,col);
    const n = parseFloat(av) - parseFloat(bv);
    const cmp = isNaN(n) ? av.localeCompare(bv) : n;
    return sortAsc ? cmp : -cmp;
  });
  render();
}

document.getElementById('search').addEventListener('input', applyFilters);
document.querySelectorAll('.dim-filter').forEach(s => s.addEventListener('change', applyFilters));
render();
</script>
"""


def _stat_card_html(card: StatCard) -> str:
    cls = f" {card.tone}" if card.tone in ("good", "bad") else ""
    return (
        f'<div class="stat-card{cls}">'
        f'<div class="stat-value">{_html.escape(card.value)}</div>'
        f'<div class="stat-label">{_html.escape(card.label)}</div>'
        f"</div>"
    )


def render_html_report(
    *,
    title: str,
    subtitle: str,
    stat_cards: list[StatCard],
    rows: list[dict[str, Any]],
    footer_notes: list[str],
    output_path: str | Path,
    status_field: str | None = None,
    dimension_filter_fields: list[str] | None = None,
    glossary_overrides: dict[str, str] | None = None,
    hide_fields: list[str] | None = None,
) -> Path:
    """
    rows: flat list of dicts, same shape htmlify expects — one row per test
    case. Columns, filters, sorting, and the glossary are all derived from
    the row keys automatically, exactly like the parent skill.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    hide = set(hide_fields or [])
    glossary_overrides = glossary_overrides or {}

    if not rows:
        rows = [{}]

    all_keys = [k for k in rows[0].keys() if k not in hide]
    kinds = {k: _classify_key(k) for k in all_keys}

    forced_dims = set(dimension_filter_fields or [])
    dim_cols = []
    for k in all_keys:
        vals = [row.get(k) for row in rows]
        if k in forced_dims or (_is_categorical(vals) and kinds[k] == "normal"):
            dim_cols.append(k)

    filter_html = ""
    if dim_cols:
        filter_html = '<div class="filters">'
        for col in dim_cols:
            vals = sorted(set(str(r.get(col, "")) for r in rows if r.get(col) not in (None, "")))
            opts = '<option value="">All</option>' + "".join(
                f'<option value="{_html.escape(v)}">{_html.escape(v)}</option>' for v in vals
            )
            filter_html += (
                f'<div class="filter-group">'
                f'<span class="filter-label">{_humanize(col)}</span>'
                f'<select class="dim-filter" data-col="{_html.escape(col)}">{opts}</select>'
                f"</div>"
            )
        filter_html += "</div>"

    headers = "".join(
        f'<th data-col="{_html.escape(k)}" onclick="sortBy(\'{_html.escape(k)}\')">{_humanize(k)}</th>'
        for k in all_keys
    )

    gloss_items = ""
    for k in all_keys:
        desc = glossary_overrides.get(k, "")
        sample = ""
        for row in rows:
            v = row.get(k)
            if v not in (None, ""):
                sample = f"e.g. {str(v)[:60]}"
                break
        val_text = desc or sample or "—"
        gloss_items += (
            f'<span class="gl-key">{_html.escape(_humanize(k))}</span>'
            f'<span class="gl-val">{_html.escape(val_text)}</span>'
        )

    stat_html = "".join(_stat_card_html(c) for c in stat_cards)
    footer_items = "".join(f"<li>{_html.escape(n)}</li>" for n in footer_notes)

    rows_json = json.dumps(rows, ensure_ascii=False)
    cols_json = json.dumps(all_keys)
    kinds_json = json.dumps(kinds)
    status_json = json.dumps(status_field)

    js = (
        JS_TEMPLATE
        .replace("__ROWS_JSON__", rows_json)
        .replace("__COLS_JSON__", cols_json)
        .replace("__KINDS_JSON__", kinds_json)
        .replace("__STATUS_FIELD_JSON__", status_json)
    )

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_html.escape(title)}</title>
{CSS}
</head>
<body>
<div class="topbar">
  <div>
    <h1>{_html.escape(title)}</h1>
    <p class="subtitle">{_html.escape(subtitle)} · Generated {generated_at} · {len(rows)} rows</p>
  </div>
  <a class="glossary-link" href="#glossary">Glossary ↓</a>
</div>
<div class="stat-grid">{stat_html}</div>
<input class="search" id="search" type="text" placeholder="Search all fields…" />
{filter_html}
<p class="count" id="count"></p>
<div class="table-wrap">
<table>
  <thead><tr>{headers}</tr></thead>
  <tbody id="tbody"></tbody>
</table>
</div>
<section class="glossary" id="glossary">
  <h2>Glossary</h2>
  <div class="glossary-grid">{gloss_items}</div>
</section>
<footer>
  <strong>Design references</strong>
  <ul>{footer_items}</ul>
</footer>
{js}
</body>
</html>"""

    output_path.write_text(doc, encoding="utf-8")
    return output_path
