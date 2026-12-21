"""Load genuine experimental reports and build dependency-free SVG/HTML visualizations."""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any

from app import config

_SERIES_COLORS = (
    "#38bdf8",
    "#818cf8",
    "#34d399",
    "#fbbf24",
    "#f87171",
    "#c084fc",
    "#fb923c",
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _to_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value: Any) -> int | None:
    try:
        if value is None or value == "":
            return None
        return int(float(value))
    except (TypeError, ValueError):
        return None


def load_research_bundle(
    reports_dir: Path | None = None,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Load all genuine repository reports without fabricating missing values."""
    rdir = reports_dir or (config.REPOSITORY_DIR / "reports")
    mpath = manifest_path or config.RESEARCH_RESULTS_PATH

    audit_summary = _read_json(rdir / "audit" / "audit_summary.json")
    split_summary = _read_json(rdir / "speakers" / "split_summary.json")
    pilot_d_runs = _read_csv(rdir / "pilot" / "pilot_D_runs.csv")
    pilot_d_epochs = _read_csv(rdir / "pilot" / "pilot_D_epochs.csv")
    pilot_d_tta = _read_csv(rdir / "pilot" / "pilot_D_tta.csv")
    pilot_c_epochs = _read_csv(rdir / "pilot" / "pilot_C_epochs.csv")
    pilot_c_tsf = _read_csv(rdir / "pilot" / "pilot_C_timestamp_free.csv")
    manifest = _read_json(mpath)

    return {
        "audit_summary": audit_summary,
        "split_summary": split_summary,
        "pilot_d_runs": pilot_d_runs,
        "pilot_d_epochs": pilot_d_epochs,
        "pilot_d_tta": pilot_d_tta,
        "pilot_c_epochs": pilot_c_epochs,
        "pilot_c_tsf": pilot_c_tsf,
        "manifest": manifest,
    }


def build_line_chart_svg(
    title: str,
    series: dict[str, list[tuple[float, float]]],
    *,
    x_label: str = "Epoch",
    y_label: str = "Accuracy (%)",
    y_min: float | None = None,
    y_max: float | None = None,
) -> str:
    """Render a clean responsive dark-theme SVG line chart with zero external libraries."""
    if not series or not any(points for points in series.values()):
        return (
            '<div class="chart-placeholder" role="status">'
            f"<p>{html.escape(title)}</p><span>No data available.</span></div>"
        )

    width, height = 680, 300
    pad_l, pad_r, pad_t, pad_b = 54, 20, 26, 44
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_x = [p[0] for pts in series.values() for p in pts]
    all_y = [p[1] for pts in series.values() for p in pts]
    x_lo, x_hi = min(all_x), max(all_x)
    if x_hi == x_lo:
        x_hi = x_lo + 1.0
    y_lo = y_min if y_min is not None else max(0.0, min(all_y) - 3.0)
    y_hi = y_max if y_max is not None else min(100.0, max(all_y) + 2.0)
    if y_hi <= y_lo:
        y_hi = y_lo + 1.0

    def sx(x: float) -> float:
        return pad_l + ((x - x_lo) / (x_hi - x_lo)) * plot_w

    def sy(y: float) -> float:
        return pad_t + (1.0 - (y - y_lo) / (y_hi - y_lo)) * plot_h

    grid_lines: list[str] = []
    for step in range(5):
        frac = step / 4
        yv = y_lo + frac * (y_hi - y_lo)
        yp = sy(yv)
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{width - pad_r}" y2="{yp:.1f}" '
            'stroke="rgba(148,163,184,0.18)" stroke-dasharray="3,4"/>'
            f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" '
            f'fill="#94a3b8" font-size="11">{yv:.0f}</text>'
        )

    unique_x = sorted({int(x) for x in all_x})
    for xv in unique_x:
        xp = sx(float(xv))
        grid_lines.append(
            f'<text x="{xp:.1f}" y="{height - pad_b + 18}" text-anchor="middle" '
            f'fill="#94a3b8" font-size="11">{xv}</text>'
        )

    paths: list[str] = []
    legend: list[str] = []
    for idx, (label, pts) in enumerate(series.items()):
        if not pts:
            continue
        color = _SERIES_COLORS[idx % len(_SERIES_COLORS)]
        ordered = sorted(pts, key=lambda p: p[0])
        d = " ".join(
            f"{'M' if i == 0 else 'L'} {sx(x):.1f} {sy(y):.1f}"
            for i, (x, y) in enumerate(ordered)
        )
        paths.append(
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.2" '
            'stroke-linejoin="round" stroke-linecap="round"/>'
        )
        for x, y in ordered:
            paths.append(
                f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3" fill="{color}">'
                f'<title>{html.escape(label)} · epoch {int(x)}: {y:.2f}</title></circle>'
            )
        legend.append(
            '<span style="display:inline-flex;align-items:center;gap:6px;font-size:12px;color:#cbd5e1;">'
            f'<span style="width:10px;height:10px;border-radius:999px;background:{color};display:inline-block;"></span>'
            f"{html.escape(label)}</span>"
        )

    return (
        '<div style="background:rgba(15,23,42,0.55);border:1px solid rgba(148,163,184,0.16);'
        'border-radius:12px;padding:14px;">'
        f'<div style="font-weight:600;color:#e2e8f0;margin-bottom:8px;font-size:14px;">{html.escape(title)}</div>'
        f'<svg viewBox="0 0 {width} {height}" style="width:100%;height:auto;display:block;" '
        f'role="img" aria-label="{html.escape(title)}">'
        + "".join(grid_lines)
        + f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{height - pad_b}" stroke="rgba(148,163,184,0.35)"/>'
        + f'<line x1="{pad_l}" y1="{height - pad_b}" x2="{width - pad_r}" y2="{height - pad_b}" stroke="rgba(148,163,184,0.35)"/>'
        + "".join(paths)
        + f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 8}" text-anchor="middle" fill="#94a3b8" font-size="11">{html.escape(x_label)}</text>'
        + f'<text x="14" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" fill="#94a3b8" font-size="11" '
        f'transform="rotate(-90 14 {pad_t + plot_h / 2:.1f})">{html.escape(y_label)}</text>'
        + "</svg>"
        + '<div style="display:flex;flex-wrap:wrap;gap:12px;margin-top:8px;">'
        + "".join(legend)
        + "</div></div>"
    )


def build_bar_chart_svg(
    title: str,
    bars: list[tuple[str, float, str]],
    *,
    max_value: float = 100.0,
    suffix: str = "%",
) -> str:
    """Render a horizontal dark-theme SVG bar chart for comparisons."""
    if not bars:
        return (
            '<div class="chart-placeholder" role="status">'
            f"<p>{html.escape(title)}</p><span>No data available.</span></div>"
        )
    rows: list[str] = []
    for idx, (label, value, note) in enumerate(bars):
        pct = max(0.0, min(100.0, (value / max_value) * 100.0 if max_value > 0 else 0.0))
        color = _SERIES_COLORS[idx % len(_SERIES_COLORS)]
        rows.append(
            '<div style="display:grid;grid-template-columns:minmax(150px,1.4fr) 2.2fr auto;gap:10px;align-items:center;">'
            f'<span style="color:#e2e8f0;font-size:12.5px;">{html.escape(label)}</span>'
            '<div style="background:rgba(30,41,59,0.9);border-radius:999px;height:11px;overflow:hidden;">'
            f'<div style="width:{pct:.1f}%;height:100%;background:{color};border-radius:999px;"></div></div>'
            f'<span style="color:#cbd5e1;font-size:12px;font-family:monospace;white-space:nowrap;">'
            f"{value:.2f}{html.escape(suffix)}"
            + (f" <span style='color:#94a3b8'>({html.escape(note)})</span>" if note else "")
            + "</span></div>"
        )
    return (
        '<div style="background:rgba(15,23,42,0.55);border:1px solid rgba(148,163,184,0.16);'
        'border-radius:12px;padding:14px;">'
        f'<div style="font-weight:600;color:#e2e8f0;margin-bottom:10px;font-size:14px;">{html.escape(title)}</div>'
        '<div style="display:flex;flex-direction:column;gap:9px;">'
        + "".join(rows)
        + "</div></div>"
    )


def metric_series_from_epochs(
    rows: list[dict[str, str]],
    metric_key: str,
    *,
    scale: float = 100.0,
    run_filter: set[str] | None = None,
) -> dict[str, list[tuple[float, float]]]:
    """Group epoch CSV rows into {run_name: [(epoch, value), ...]}."""
    grouped: dict[str, list[tuple[float, float]]] = {}
    for row in rows:
        run_name = row.get("run", "")
        if not run_name or (run_filter is not None and run_name not in run_filter):
            continue
        epoch = _to_float(row.get("epoch"))
        val = _to_float(row.get(metric_key))
        if epoch is not None and val is not None:
            grouped.setdefault(run_name, []).append((epoch, val * scale))
    return grouped


def pilot_d_table_rows(runs: list[dict[str, str]]) -> list[list[object]]:
    """Format Pilot D summary rows for Dataframe display."""
    out: list[list[object]] = []
    for r in runs:
        best_t1 = _to_float(r.get("best_val_top1"))
        best_t5 = _to_float(r.get("val_top5_at_best"))
        final_t1 = _to_float(r.get("final_val_top1"))
        ep_sec = _to_float(r.get("mean_epoch_sec"))
        out.append([
            r.get("tag", ""),
            r.get("change", ""),
            _to_int(r.get("seed")) or 0,
            r.get("status", ""),
            round(best_t1 * 100, 2) if best_t1 is not None else None,
            _to_int(r.get("best_epoch")),
            round(best_t5 * 100, 2) if best_t5 is not None else None,
            round(final_t1 * 100, 2) if final_t1 is not None else None,
            round(ep_sec, 1) if ep_sec is not None else None,
        ])
    return out


def pilot_d_tta_rows(rows: list[dict[str, str]]) -> list[list[object]]:
    out: list[list[object]] = []
    for r in rows:
        t1 = _to_float(r.get("top1"))
        t5 = _to_float(r.get("top5"))
        f1 = _to_float(r.get("macro_f1"))
        out.append([
            r.get("mode", ""),
            round(t1 * 100, 2) if t1 is not None else None,
            round(t5 * 100, 2) if t5 is not None else None,
            round(f1 * 100, 2) if f1 is not None else None,
            _to_int(r.get("n")),
            _to_int(r.get("ckpt_epoch")),
        ])
    return out


def timestamp_free_rows(rows: list[dict[str, str]]) -> list[list[object]]:
    out: list[list[object]] = []
    for r in rows:
        wc = _to_float(r.get("word_centred_top1"))
        fc = _to_float(r.get("fixed_centre_top1"))
        full = _to_float(r.get("full_clip_centre_top1"))
        if wc is None and fc is None and full is None:
            continue
        out.append([
            r.get("model", r.get("label", "")),
            r.get("boundary", r.get("boundary_mode", "")),
            round(wc * 100, 2) if wc is not None else None,
            round(fc * 100, 2) if fc is not None else None,
            round(full * 100, 2) if full is not None else None,
        ])
    return out
