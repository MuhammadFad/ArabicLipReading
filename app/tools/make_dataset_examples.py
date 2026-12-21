"""Write app/data/dataset_examples.json: demo clips for the Lip Reader's "Dataset Demo" mode.

    python -X utf8 -m app.tools.make_dataset_examples [--per_class_step 10]

Clips are official VALIDATION clips only (the test split is never shown or run by the app). The choice is
fixed and blind to any model output: for class indices 0, step, 2*step, ... the val clip with the lowest cache
index i is taken. Word start/end come from <cache_root>/index.csv, i.e. exactly the times the models were
trained and evaluated with. Video paths are relative to the repository (raw_root in configs/paths.yaml).
"""
import argparse
import csv
import json
from pathlib import Path

from app import config
from app.services.vocabulary import load_vocabulary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_class_step", type=int, default=10)
    a = ap.parse_args()
    from src.common import load_paths

    paths = load_paths()
    with open(paths["cache_root"] / "index.csv", encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["official_split"] == "val"]
    vocab = {v["class_index"]: v for v in load_vocabulary()}
    raw = Path(paths["raw_root"])
    raw_rel = raw.resolve().relative_to(config.REPOSITORY_DIR) if raw.resolve().is_relative_to(config.REPOSITORY_DIR) else raw
    out = []
    for cls in range(0, 100, a.per_class_step):
        cand = sorted((r for r in rows if int(r["label"]) == cls), key=lambda r: int(r["i"]))
        if not cand:
            raise SystemExit(f"STOP: no val clip for class {cls}")
        r = cand[0]
        word, stem = r["clip"].split("/")
        if word != vocab[cls]["arabic"]:
            raise SystemExit(f"STOP: class {cls} is {vocab[cls]['arabic']} in the vocabulary but {word} in index.csv")
        video = raw / "val" / word / f"{stem}.mp4"
        if not video.is_file():
            raise SystemExit(f"STOP: missing {video}")
        out.append(dict(
            example_id=f"val_{stem}",
            display_name=f"Val clip {stem} · class {cls} · {vocab[cls]['english']}",
            arabic_ground_truth=word,
            class_index=cls,
            split="official_val",
            video_path=(raw_rel / "val" / word / f"{stem}.mp4").as_posix(),
            word_start_time=float(r["start"]),
            word_end_time=float(r["end"]),
            fps=float(r["fps"]),
            n_src_frames=int(r["n_src_frames"]),
            cache_index=int(r["i"]),
        ))
    config.DATASET_EXAMPLES_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(out)} examples -> {config.DATASET_EXAMPLES_PATH}")


if __name__ == "__main__":
    main()
