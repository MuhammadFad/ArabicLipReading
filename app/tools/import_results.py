"""Write app/data/research_results.json from the repository's logged result files (nothing is typed in by hand).

    python -X utf8 -m app.tools.import_results

Sources (all written by the training / evaluation code, read-only here; nothing is evaluated):
  full_training_results     runs/<run>/summary.json (best epoch, val with timestamps) and
                            runs/<run>/eval_val_best_<condition>_dryrun/metrics.json (src/eval_test.py --split val)
  test_evaluations          runs/test_eval_ledger.csv (one row per run + condition; test is evaluated once) and
                            runs/<run>/eval_test_best_<condition>/metrics.json for top-5 / macro-F1
  cross_validation_results  runs/cv_E3_c4aug_spkbal_k5/cv_summary.json (speaker-grouped 5-fold CV of E3 + C4)
Runs covered: every run_dir in app/data/models.json, plus the speaker-independent E3 + C4 run.
"""
import csv
import json
from pathlib import Path

from app import config
from app.services.model_registry import load_model_registry

CONDITIONS = ("with_timestamps", "avg_span", "no_timestamps")
EXTRA_RUNS = {"E3_c4aug_speakerindep_speaker_s1_full": "E3_C4 (speaker-independent split)"}
CV_DIRS = ("runs/cv_E3_c4aug_spkbal_k5",)


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _metrics(path: Path) -> dict | None:
    m = _json(path)
    if m is None:
        return None
    return {k: m[k] for k in ("n", "top1", "top5", "macro_precision", "macro_recall", "macro_f1") if k in m}


def _rel(path: Path) -> str:
    return path.resolve().relative_to(config.REPOSITORY_DIR).as_posix()


def main() -> None:
    repo = config.REPOSITORY_DIR
    registry = load_model_registry(config.MODEL_REGISTRY_PATH)
    runs: dict[str, str] = {}
    for mid, m in registry.items():
        if m.get("run_dir"):
            runs[Path(m["run_dir"]).name] = mid
    runs.update(EXTRA_RUNS)

    full = []
    for run_id, label in runs.items():
        d = repo / "runs" / run_id
        summ = _json(d / "summary.json") or {}  # some runs were copied back without summary.json
        cfg = (_json(d / "config.json") or {}).get("config", {})
        if not cfg:
            raise SystemExit(f"STOP: {d}/config.json missing")
        val, src = {}, ([_rel(d / "summary.json")] if summ else [])
        for c in CONDITIONS:
            for name in (f"eval_val_best_{c}_dryrun", f"eval_val_best_{c}"):
                f = d / name / "metrics.json"
                m = _metrics(f)
                if m:
                    val[c] = m
                    src.append(_rel(f))
                    break
        if "with_timestamps" not in val:
            raise SystemExit(f"STOP: {run_id}: no validation metrics with timestamps")
        full.append(dict(
            run_id=run_id, model_id=label, split=cfg.get("split"), seed=cfg.get("seed"), init=cfg.get("init"),
            use_boundary=cfg.get("use_boundary"), epochs=cfg.get("epochs"), best_epoch=summ.get("best_epoch"),
            best_val_top1=val["with_timestamps"]["top1"], val_by_condition=val, source=src,
        ))

    ledger = repo / "runs" / "test_eval_ledger.csv"
    test = []
    with open(ledger, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["run"] not in runs:
                continue
            m = _metrics(repo / "runs" / r["run"] / f"eval_test_best_{r['condition']}" / "metrics.json") or {}
            if m and abs(m["top1"] - float(r["top1"])) > 1e-6:
                raise SystemExit(f"STOP: {r['run']} {r['condition']}: metrics.json top1 != ledger")
            test.append(dict(
                run_id=r["run"], model_id=runs[r["run"]], condition=r["condition"], date=r["date"],
                ckpt_epoch=int(r["ckpt_epoch"]), ckpt_sha256=r["ckpt_sha256"], n=int(r["n"]), top1=float(r["top1"]),
                top5=m.get("top5"), macro_f1=m.get("macro_f1"), forced=r["forced"] == "True",
                split="speaker_test" if "speaker" in r["run"] else "official_test", source=_rel(ledger),
            ))

    epochs = {}
    for t in test:  # best.pt epoch as recorded by the ledger
        epochs.setdefault(t["run_id"], t["ckpt_epoch"])
    for r in full:
        if r["best_epoch"] is None:
            r["best_epoch"] = epochs.get(r["run_id"])
        elif r["run_id"] in epochs and epochs[r["run_id"]] != r["best_epoch"]:
            raise SystemExit(f"STOP: {r['run_id']}: summary best_epoch {r['best_epoch']} != ledger {epochs[r['run_id']]}")

    cvs = []
    for cv_dir in CV_DIRS:
        s = _json(repo / cv_dir / "cv_summary.json")
        if s is None:
            continue
        cvs.append(dict(
            cv=s["cv"], config=s["config"], folds=s["folds"], folds_done=s["folds_done"], epochs=s["epochs"],
            group_by=s["group_by"], pool=s["pool"], n_pool=s["n_pool"], select=s["select"],
            conditions={c: dict(top1_mean=v["top1"]["mean"], top1_std=v["top1"]["std"],
                                top5_mean=v["top5"]["mean"], macro_f1_mean=v["macro_f1"]["mean"],
                                pooled_top1=(v.get("pooled") or {}).get("top1"))
                        for c, v in s["conditions"].items()},
            per_fold=[dict(fold=f["fold"], n_heldout=f["n_heldout"], epoch=f["epoch"],
                           n_speakers_heldout=f.get("n_speakers_heldout"),
                           top1={c: f["conditions"][c]["top1"] for c in f["conditions"]})
                      for f in s["per_fold"]],
            source=_rel(repo / cv_dir / "cv_summary.json"),
        ))

    old = _json(config.RESEARCH_RESULTS_PATH) or {}
    out = dict(
        schema_version=2,
        description=("Generated by `python -m app.tools.import_results` from logged run files only (see each "
                     "entry's source). Model selection used validation only; test rows are the single logged "
                     "evaluation per run and condition from runs/test_eval_ledger.csv."),
        published_references=old.get("published_references", []),
        full_training_results=full,
        test_evaluations=test,
        cross_validation_results=cvs,
    )
    config.RESEARCH_RESULTS_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(full)} runs, {len(test)} test rows, {len(cvs)} CV -> {config.RESEARCH_RESULTS_PATH}")


if __name__ == "__main__":
    main()
