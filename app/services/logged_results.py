"""Per-model logged results for the UI, read from app/data/research_results.json (app.tools.import_results)."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from app import config

COND_LABELS = {"with_timestamps": "with timestamps", "avg_span": "average span", "no_timestamps": "no timestamps"}


@lru_cache(maxsize=1)
def _manifest() -> dict[str, Any]:
    path = config.RESEARCH_RESULTS_PATH
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def results_for_run(run_id: str) -> dict[str, Any]:
    m = _manifest()
    full = next((r for r in m.get("full_training_results", []) if r.get("run_id") == run_id), None)
    test = {t["condition"]: t for t in m.get("test_evaluations", []) if t.get("run_id") == run_id}
    return {"full": full, "test": test}


def model_results_markdown(model: dict[str, Any]) -> str:
    """One line of logged val / test top-1 for a registry model ('' when nothing is logged)."""
    run_dir = model.get("run_dir")
    if not run_dir:
        return ""
    res = results_for_run(Path(run_dir).name)
    full, test = res["full"], res["test"]
    if not full and not test:
        return ""
    parts = []
    if full:
        val = full.get("val_by_condition", {})
        conds = [c for c in ("with_timestamps", "no_timestamps") if c in val]
        parts.append("val " + " · ".join(f"{COND_LABELS[c]} {val[c]['top1'] * 100:.2f}%" for c in conds))
    if test:
        conds = [c for c in ("with_timestamps", "no_timestamps") if c in test]
        parts.append("official test " + " · ".join(f"{COND_LABELS[c]} {test[c]['top1'] * 100:.2f}%" for c in conds))
    epoch = (full or {}).get("best_epoch")
    head = f"Logged results (best.pt, epoch {epoch}, chosen on val): " if epoch else "Logged results: "
    return head + "; ".join(parts) + "."
