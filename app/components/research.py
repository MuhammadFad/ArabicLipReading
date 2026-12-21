"""Interactive Research Dashboard reading genuine repository reports."""
import html

import gradio as gr

from app.services.research import (
    build_bar_chart_svg,
    cross_validation_rows,
    full_training_rows,
    test_bars,
    test_evaluation_rows,
    build_line_chart_svg,
    load_research_bundle,
    metric_series_from_epochs,
    pilot_d_table_rows,
    pilot_d_tta_rows,
    timestamp_free_rows,
)


def _summary_cards_html(bundle: dict[str, object]) -> str:
    d_runs = bundle.get("pilot_d_runs") or []
    best_done = None
    for row in d_runs:
        if row.get("status") == "done":
            val = float(row["best_val_top1"]) * 100
            if best_done is None or val > best_done[0]:
                best_done = (val, row.get("tag", ""))

    manifest = bundle.get("manifest") or {}
    pub_refs = manifest.get("published_references") or []
    pub_val = (
        f"{float(pub_refs[0]['value']) * 100:.2f}%"
        if pub_refs
        else "—"
    )
    best_val_str = f"{best_done[0]:.2f}%" if best_done else "—"
    best_caption = (
        f"Pilot D (50% train, VAL only) · {best_done[1]}"
        if best_done
        else "No completed Pilot D run found"
    )
    full_count = len(manifest.get("full_training_results") or [])
    test_count = len(manifest.get("test_evaluations") or [])
    cv_count = len(manifest.get("cross_validation_results") or [])

    cards = [
        ("Best Pilot D val top-1", best_val_str, best_caption),
        ("Published paper ref.", pub_val, "Daou et al. (2025) visual-only · official test"),
        ("Full / Test / CV", f"{full_count} / {test_count} / {cv_count}", "Imported in research_results.json"),
    ]
    inner = "".join(
        '<div class="shafah-panel metric-card" style="padding:16px;">'
        f'<div class="metric-label" style="font-size:12px;color:#94a3b8;text-transform:uppercase;">{html.escape(label)}</div>'
        f'<div class="metric-value" style="font-size:28px;font-weight:700;color:#f1f5f9;margin:6px 0;">{html.escape(value)}</div>'
        f'<div class="metric-caption" style="font-size:12px;color:#94a3b8;">{html.escape(caption)}</div>'
        "</div>"
        for label, value, caption in cards
    )
    return (
        '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;">'
        + inner
        + "</div>"
    )


def _dataset_bars_html(bundle: dict[str, object]) -> str:
    split_summary = bundle.get("split_summary") or {}
    stats = split_summary.get("stats") or {}
    bars: list[tuple[str, float, str]] = [
        ("Official train (kept)", 14949, "of 15,975 total"),
        ("Official val (kept)", 1873, "of 1,997 total"),
        ("Official test (kept)", 1861, "of 1,990 total"),
    ]
    if stats:
        for sp in ("train", "val", "test"):
            info = stats.get(sp) or {}
            if info.get("kept_clips"):
                bars.append((
                    f"Speaker-indep. {sp} (kept)",
                    float(info["kept_clips"]),
                    f"{info.get('speakers', '?')} speakers",
                ))
    return build_bar_chart_svg(
        "LRW-AR dataset split sizes (kept unambiguous clips)",
        bars,
        max_value=16000.0,
        suffix=" clips",
    )


def _render_pilot_d_chart(metric_label: str, bundle: dict[str, object]) -> str:
    mapping = {
        "Validation Top-1 (%)": ("val_top1", 100.0, "Top-1 (%)", 60.0, 96.0),
        "Validation Top-5 (%)": ("val_top5", 100.0, "Top-5 (%)", 88.0, 100.0),
        "Validation Loss": ("val_loss", 1.0, "Loss", 0.0, 1.6),
        "Training Loss": ("train_loss", 1.0, "Loss", 0.0, 4.0),
    }
    key, scale, ylabel, ylo, yhi = mapping[metric_label]
    series = metric_series_from_epochs(bundle["pilot_d_epochs"], key, scale=scale)
    return build_line_chart_svg(
        f"Pilot D (E3, 50% train subset, VAL only) — {metric_label}",
        series,
        x_label="Epoch",
        y_label=ylabel,
        y_min=ylo,
        y_max=yhi,
    )


def _render_pilot_c_chart(metric_label: str, bundle: dict[str, object]) -> str:
    mapping = {
        "Validation Top-1 (%)": ("val_top1", 100.0, "Top-1 (%)", 30.0, 90.0),
        "Validation Top-5 (%)": ("val_top5", 100.0, "Top-5 (%)", 68.0, 100.0),
        "Training Loss": ("train_loss", 1.0, "Loss", 1.0, 4.6),
    }
    key, scale, ylabel, ylo, yhi = mapping[metric_label]
    series = metric_series_from_epochs(bundle["pilot_c_epochs"], key, scale=scale)
    return build_line_chart_svg(
        f"Pilot C (E3, 20% train subset, VAL only) — {metric_label}",
        series,
        x_label="Epoch",
        y_label=ylabel,
        y_min=ylo,
        y_max=yhi,
    )


def _build_pilot_d_bars(bundle: dict[str, object]) -> str:
    bars: list[tuple[str, float, str]] = []
    for row in bundle["pilot_d_runs"]:
        if row.get("status") != "done":
            continue
        bars.append((
            row.get("tag", ""),
            float(row["best_val_top1"]) * 100.0,
            f"ep {row.get('best_epoch', '?')}",
        ))
    return build_bar_chart_svg(
        "Pilot D hyperparameter sweep — best val top-1 (completed runs only)",
        bars,
        max_value=100.0,
        suffix="%",
    )


def _future_results_status(bundle: dict[str, object]) -> str:
    manifest = bundle.get("manifest") or {}
    pub = manifest.get("published_references") or []
    full = manifest.get("full_training_results") or []
    test = manifest.get("test_evaluations") or []
    cv = manifest.get("cross_validation_results") or []
    lines = [
        "### Result provenance & status",
        "",
        "| Category | Status | Notes |",
        "|---|---|---|",
        f"| **Pilot C (20% train, VAL)** | Loaded | {len(bundle['pilot_c_epochs'])} epoch records from `reports/pilot/pilot_C_epochs.csv` |",
        f"| **Pilot D (50% train, VAL)** | Loaded | {len(bundle['pilot_d_runs'])} runs ({sum(1 for r in bundle['pilot_d_runs'] if r.get('status') == 'done')} completed, 1 partial) |",
        f"| **Published paper reference** | Loaded ({len(pub)}) | Daou et al. (2025) visual-only 85.85% on official test |",
        f"| **Full training runs** | {'Loaded (' + str(len(full)) + ')' if full else 'Pending import'} | Add entries to `app/data/research_results.json` |",
        f"| **Official test evaluations** | {'Loaded (' + str(len(test)) + ')' if test else 'Pending import'} | Add entries to `app/data/research_results.json` |",
        f"| **Cross-validation** | {'Loaded (' + str(len(cv)) + ')' if cv else 'Pending import'} | Add entries to `app/data/research_results.json` |",
    ]
    return "\n".join(lines)


def build_research() -> None:
    """Render the genuine-data Research Dashboard."""
    bundle = load_research_bundle()

    gr.Markdown("## Research", elem_classes="section-title")
    gr.Markdown(
        "Interactive dashboard populated directly from verified repository reports under "
        "`reports/` and `app/data/research_results.json`. Pilot validation scores are "
        "explicitly separated from published paper results, full training, test evaluations, "
        "and cross-validation. **No results are fabricated.**",
        elem_classes="section-description",
    )

    gr.HTML(_summary_cards_html(bundle), elem_id="research-metrics")

    with gr.Tabs(elem_id="research-subtabs"):
        with gr.Tab("Overview & Dataset"):
            gr.HTML(_dataset_bars_html(bundle))
            gr.Markdown(
                "#### Dataset audit highlights (`reports/audit/audit_report.md`)\n"
                "- **19,962 clips** found across **100 Arabic words** (expected 20,000; 38 missing).\n"
                "- **18,683 clips kept** with exactly 1 target-word occurrence (**1,279 dropped = 6.41%**).\n"
                "- **0 exact MD5 duplicates**; 1,253 cross-split visual near-duplicate candidates flagged.\n"
                "- **Word duration (kept clips):** median **0.409 s** (5th pct 0.18 s, 95th pct 0.87 s, max 1.139 s).\n"
                "- **Speaker-independent split:** 36 face clusters, **0 train–test speaker overlap**.",
                elem_classes="shafah-panel",
            )
            gr.Markdown(_future_results_status(bundle), elem_classes="shafah-panel")

        with gr.Tab("Full runs · Test · CV"):
            manifest = bundle.get("manifest") or {}
            gr.Markdown(
                "Every number below is read from the logged run files by `python -m app.tools.import_results` "
                "(sources are listed per entry in `app/data/research_results.json`). Checkpoints (`best.pt`) and "
                "the recipe were chosen on **validation only**; each test number is the single logged evaluation "
                "in `runs/test_eval_ledger.csv`. *With timestamps* = 29 frames centred on the annotated word + true "
                "boundary; *average span* = same window, boundary from the mean train span; *no timestamps* = whole "
                "clip + mean train span. The Lip Reader tab uses exactly these inputs."
            )
            gr.HTML(build_bar_chart_svg(
                "Official test top-1 without timestamps vs. the published visual-only result",
                test_bars(manifest, "no_timestamps"),
                max_value=100.0,
                suffix="%",
            ))
            gr.Markdown("#### Official / speaker-independent test (logged once per run and condition)")
            gr.Dataframe(
                headers=["Model", "Split", "n", "With timestamps (%)", "Average span (%)", "No timestamps (%)",
                         "Top-5 with ts (%)", "Macro-F1 with ts (%)"],
                value=test_evaluation_rows(manifest),
                interactive=False,
                wrap=True,
            )
            gr.Markdown("#### Validation (selection set) per full run")
            gr.Dataframe(
                headers=["Model", "Run", "Split", "Best epoch", "With timestamps (%)", "Average span (%)",
                         "No timestamps (%)"],
                value=full_training_rows(manifest),
                interactive=False,
                wrap=True,
            )
            gr.Markdown(
                "#### Speaker-grouped 5-fold cross-validation of E3 + C4 (official train + val pool, 12 epochs)\n"
                "Held-out speakers per fold; the official test split is not part of the pool."
            )
            gr.Dataframe(
                headers=["CV", "Fold", "n held out", "Best epoch", "With timestamps (%)", "Average span (%)",
                         "No timestamps (%)"],
                value=cross_validation_rows(manifest),
                interactive=False,
                wrap=True,
            )

        with gr.Tab("Pilot D (50% subset · VAL)"):
            gr.HTML(_build_pilot_d_bars(bundle))
            d_metric = gr.Radio(
                choices=[
                    "Validation Top-1 (%)",
                    "Validation Top-5 (%)",
                    "Validation Loss",
                    "Training Loss",
                ],
                value="Validation Top-1 (%)",
                label="Pilot D curve metric",
            )
            d_chart = gr.HTML(_render_pilot_d_chart("Validation Top-1 (%)", bundle))
            d_metric.change(
                fn=lambda m: _render_pilot_d_chart(m, bundle),
                inputs=[d_metric],
                outputs=[d_chart],
                api_name=False,
            )
            gr.Markdown("#### Hyperparameter sweep summary (note: `pilotD6_ref_seed2` is **partial, 3 epochs**)")
            gr.Dataframe(
                headers=[
                    "Run",
                    "Change vs D1",
                    "Seed",
                    "Status",
                    "Best val top-1 (%)",
                    "Best ep",
                    "Top-5 @best (%)",
                    "Final val top-1 (%)",
                    "s/epoch",
                ],
                value=pilot_d_table_rows(bundle["pilot_d_runs"]),
                interactive=False,
                wrap=True,
            )
            gr.Markdown("#### Test-time augmentation on D1 `best.pt` (epoch 9, val n = 1,873)")
            gr.Dataframe(
                headers=["TTA mode", "Top-1 (%)", "Top-5 (%)", "Macro-F1 (%)", "n", "Ckpt epoch"],
                value=pilot_d_tta_rows(bundle["pilot_d_tta"]),
                interactive=False,
            )

        with gr.Tab("Pilot C & Timestamp-Free"):
            c_metric = gr.Radio(
                choices=[
                    "Validation Top-1 (%)",
                    "Validation Top-5 (%)",
                    "Training Loss",
                ],
                value="Validation Top-1 (%)",
                label="Pilot C curve metric",
            )
            c_chart = gr.HTML(_render_pilot_c_chart("Validation Top-1 (%)", bundle))
            c_metric.change(
                fn=lambda m: _render_pilot_c_chart(m, bundle),
                inputs=[c_metric],
                outputs=[c_chart],
                api_name=False,
            )
            gr.Markdown(
                "#### Timestamp-free evaluation (`reports/pilot/pilot_C.md`)\n"
                "Pilot C evaluates **E3** with true CSV timestamps vs. fixed mean span vs. all-zero boundary "
                "across `word_centred`, `fixed_centre`, and `full_clip_centre` windows. Key finding: feeding "
                "all-zero boundaries to a boundary-trained E3 collapses accuracy (5–12%), so real inference "
                "must always supply either annotated/estimated boundaries or a fixed mean span (0.329–0.777 s)."
            )
            tsf_rows = timestamp_free_rows(bundle["pilot_c_tsf"])
            if tsf_rows:
                gr.Dataframe(
                    headers=["Model", "Boundary", "Word-centred (%)", "Fixed-centre (%)", "Full-clip (%)"],
                    value=tsf_rows,
                    interactive=False,
                    wrap=True,
                )
