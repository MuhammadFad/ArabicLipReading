"""Audit the LRW-AR dataset.

Usage (from project root):
    python -X utf8 scripts/audit_dataset.py --data LRW-AR/LRW-AR --out reports/audit

Checks (all numbers are computed, nothing is assumed):
  1. clip totals and per-word/per-split counts vs. the expected 20,000 = 100 x (160/20/20)
  2. every clip has an mp4 + exactly one CSV, and an audio stream
  3. annotation CSVs: how many times the target word appears (0 / 1 / >1). The official
     loader (third_party/lrwar/src/datasets/lrwar.py) keeps a clip only if the target word
     (taken from the FILENAME suffix) appears exactly once, using exact string equality over
     column 3 of every CSV row (header row included). We replicate that here.
  4. near-duplicate clips: exact md5 duplicates + a cheap visual fingerprint
     (5 frames -> 8x8 aHash for candidate search, 16x16 thumbnails to confirm).
Outputs: audit_summary.json, audit_report.md, clip_table.csv, duplicate_pairs.csv
"""
import argparse
import collections
import csv
import hashlib
import json
import pickle
import subprocess
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

SPLITS = ["train", "val", "test"]
EXPECTED = {"train": 160, "val": 20, "test": 20}
N_WORDS = 100
FPS = 25.0
FP_FRAMES = 5  # frames used in fingerprint


def list_clips(root: Path):
    clips, orphans = [], []
    for split in SPLITS:
        for wdir in sorted((root / split).iterdir()):
            if not wdir.is_dir():
                continue
            mp4s = {p.stem: p for p in wdir.glob("*.mp4")}
            csvs = {p.stem: p for p in wdir.glob("*.csv")}
            others = [p.name for p in wdir.iterdir() if p.suffix not in (".mp4", ".csv")]
            for stem, p in sorted(mp4s.items()):
                clips.append(dict(split=split, folder_word=wdir.name, stem=stem, mp4=p,
                                  csv=csvs.get(stem)))
            for stem, p in csvs.items():
                if stem not in mp4s:
                    orphans.append(str(p))
            for o in others:
                orphans.append(str(wdir / o))
    return clips, orphans


def parse_csv(path: Path, label: str):
    """Replicates read_annotation_from_csv_file: every row, col3==label, header included."""
    rows, bad = [], 0
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f, delimiter=","):
            if len(row) < 4:
                bad += 1
                continue
            rows.append(row)
    exact = [r for r in rows if r[3] == label]
    norm = lambda s: unicodedata.normalize("NFC", s).strip()
    loose = [r for r in rows if norm(r[3]) == norm(label)]
    return rows, exact, loose, bad


def md5(path: Path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_audio(path: Path, retries=3):
    """has_audio is True/False only when ffprobe answered; a probe error is reported as such (a_err), never as
    'no audio'. (v1 of this script parsed JSON and counted 6 intermittent parse failures as audio-less clips.)"""
    err = None
    for _ in range(retries):
        try:
            sr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                                 "stream=sample_rate", "-of", "csv=p=0", str(path)],
                                capture_output=True, text=True, timeout=60)
            du = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                                capture_output=True, text=True, timeout=60)
            if sr.returncode != 0 or du.returncode != 0:
                raise RuntimeError((sr.stderr + du.stderr).strip()[:200])
            s = sr.stdout.strip().split(",")[0]
            if not s:
                return dict(has_audio=False, a_dur=None, a_sr=None)
            return dict(has_audio=True, a_dur=float(du.stdout.strip() or 0), a_sr=int(s))
        except Exception as e:  # noqa
            err = str(e)
    return dict(has_audio=None, a_dur=None, a_sr=None, a_err=err)


def fingerprint(path: Path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    h, w = (frames[0].shape if frames else (0, 0))
    info = dict(n_frames=len(frames), fps=cap.get(cv2.CAP_PROP_FPS), height=h, width=w)
    cap.release()
    if not frames:
        return info, None, None
    idx = np.linspace(0, len(frames) - 1, FP_FRAMES).round().astype(int)
    bits, thumbs = [], []
    for i in idx:
        s = cv2.resize(frames[i], (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32)
        bits.append((s > s.mean()).ravel())
        thumbs.append(cv2.resize(frames[i], (16, 16), interpolation=cv2.INTER_AREA).ravel())
    return info, np.concatenate(bits).astype(np.uint8), np.concatenate(thumbs).astype(np.uint8)


def process(c):
    r = dict(split=c["split"], folder_word=c["folder_word"], stem=c["stem"])
    label = c["stem"].split("_")[-1]  # same as official get_label_from_file_path
    r["label"] = label
    r["has_csv"] = c["csv"] is not None
    if c["csv"] is not None:
        rows, exact, loose, bad = parse_csv(c["csv"], label)
        r.update(n_rows=len(rows), n_exact=len(exact), n_loose=len(loose), n_bad_rows=bad)
        if len(exact) == 1:
            r["start"], r["end"] = float(exact[0][2]), float(exact[0][1])
    r["md5"] = md5(c["mp4"])
    r.update(probe_audio(c["mp4"]))
    info, bits, thumb = fingerprint(c["mp4"])
    r.update(info)
    return r, bits, thumb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="LRW-AR/LRW-AR")
    ap.add_argument("--out", default="reports/audit")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--refresh", action="store_true", help="ignore cache")
    ap.add_argument("--hamming", type=int, default=24, help="max bit distance (of 320) for candidates")
    ap.add_argument("--thumb-mad", type=float, default=6.0, help="max mean abs gray diff to confirm")
    args = ap.parse_args()

    root, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "cache.pkl"

    clips, orphans = list_clips(root)
    print(f"{len(clips)} mp4 clips found")

    if cache.exists() and not args.refresh:
        recs, bits, thumbs = pickle.load(open(cache, "rb"))
        if len(recs) == len(clips):
            print("loaded cache")
            redo = [i for i, r in enumerate(recs) if r.get("a_err") or not r.get("has_audio")]
            if redo:
                print(f"re-probing audio of {len(redo)} clips without a confirmed audio stream")
                for i in redo:
                    for k in ("has_audio", "a_dur", "a_sr", "a_err"):
                        recs[i].pop(k, None)
                    recs[i].update(probe_audio(clips[i]["mp4"]))
                pickle.dump((recs, bits, thumbs), open(cache, "wb"))
        else:
            recs = None
    else:
        recs = None
    if recs is None:
        recs, bits, thumbs = [], [], []
        with ThreadPoolExecutor(args.workers) as ex:
            for r, b, t in tqdm(ex.map(process, clips), total=len(clips), desc="audit"):
                recs.append(r); bits.append(b); thumbs.append(t)
        pickle.dump((recs, bits, thumbs), open(cache, "wb"))

    # ---------------- 1. counts
    by_split = collections.Counter(r["split"] for r in recs)
    per_word = collections.defaultdict(lambda: collections.Counter())
    for r in recs:
        per_word[r["folder_word"]][r["split"]] += 1
    words = sorted(per_word)
    deviations = []
    for w in words:
        for s in SPLITS:
            if per_word[w][s] != EXPECTED[s]:
                deviations.append(dict(word=w, split=s, count=per_word[w][s], expected=EXPECTED[s]))
    words_per_split = {s: len({r["folder_word"] for r in recs if r["split"] == s}) for s in SPLITS}
    labels_file = root / "sorted_labels.txt"
    label_list = labels_file.read_text(encoding="utf-8").split() if labels_file.exists() else []
    summary = dict(
        total_clips=len(recs), expected_total=N_WORDS * sum(EXPECTED.values()),
        missing_vs_expected=N_WORDS * sum(EXPECTED.values()) - len(recs),
        clips_per_split=dict(by_split), words_per_split=words_per_split,
        n_words=len(words), n_labels_in_sorted_labels=len(label_list),
        label_folders_match_sorted_labels=sorted(label_list) == sorted(words) or set(label_list) == set(words),
        n_word_split_cells_deviating=len(deviations), deviations=deviations,
    )

    # ---------------- 2. completeness
    no_csv = [r for r in recs if not r["has_csv"]]
    no_audio = [r for r in recs if r["has_audio"] is False]
    probe_err = [r for r in recs if r["has_audio"] is None]
    unreadable = [r for r in recs if r["n_frames"] == 0]
    label_mismatch = [r for r in recs if r["label"] != r["folder_word"]]
    summary.update(
        clips_without_csv=len(no_csv), clips_without_audio=len(no_audio), audio_probe_errors=len(probe_err),
        clips_unreadable_video=len(unreadable), orphan_or_extra_files=orphans[:50],
        n_orphan_or_extra_files=len(orphans),
        filename_label_vs_folder_mismatch=len(label_mismatch),
        frame_count_dist=dict(collections.Counter(r["n_frames"] for r in recs).most_common(10)),
        fps_dist=dict(collections.Counter(round(r["fps"], 2) for r in recs)),
        resolution_dist={f'{k[0]}x{k[1]}': v for k, v in collections.Counter((r["width"], r["height"]) for r in recs).items()},
        audio_sample_rates=dict(collections.Counter(r.get("a_sr") for r in recs)),
    )

    # ---------------- 3. annotations
    ann = {}
    for s in SPLITS + ["all"]:
        sub = [r for r in recs if (s == "all" or r["split"] == s) and r["has_csv"]]
        c = collections.Counter("0" if r["n_exact"] == 0 else "1" if r["n_exact"] == 1 else ">1" for r in sub)
        loose = collections.Counter("0" if r["n_loose"] == 0 else "1" if r["n_loose"] == 1 else ">1" for r in sub)
        ann[s] = dict(n=len(sub), target_word_count_exact=dict(c), kept_by_official_loader=c["1"],
                      dropped_by_official_loader=len(sub) - c["1"],
                      dropped_pct=round(100 * (len(sub) - c["1"]) / max(1, len(sub)), 2),
                      target_word_count_after_NFC_strip=dict(loose))
    dropped_by_word = collections.Counter(r["folder_word"] for r in recs if r["has_csv"] and r["n_exact"] != 1)
    # timing sanity for kept clips
    kept = [r for r in recs if r.get("n_exact") == 1]
    over = [r for r in kept if r["end"] > r["n_frames"] / FPS + 0.04 or r["start"] < 0 or r["end"] <= r["start"]]
    durs = np.array([r["end"] - r["start"] for r in kept])
    summary.update(annotations=ann, dropped_by_word_top15=dropped_by_word.most_common(15),
                   malformed_csv_rows=sum(r.get("n_bad_rows", 0) for r in recs),
                   kept_clips_with_bad_timing=len(over),
                   target_word_duration_s=dict(min=float(durs.min()), p5=float(np.percentile(durs, 5)),
                                               median=float(np.median(durs)), p95=float(np.percentile(durs, 95)),
                                               max=float(durs.max())) if len(durs) else None)

    # ---------------- 4. duplicates
    split_of = np.array([r["split"] for r in recs])
    dup_rows = []
    md5_groups = collections.defaultdict(list)
    for i, r in enumerate(recs):
        md5_groups[r["md5"]].append(i)
    exact_groups = [g for g in md5_groups.values() if len(g) > 1]
    for g in exact_groups:
        for a in range(len(g)):
            for b in range(a + 1, len(g)):
                dup_rows.append((g[a], g[b], "md5_exact", 0, 0.0))
    valid = [i for i, b in enumerate(bits) if b is not None]
    B = np.stack([bits[i] for i in valid]).astype(np.float32) * 2 - 1  # +-1
    T = np.stack([thumbs[i] for i in valid]).astype(np.float32)
    nb = B.shape[1]
    seen = {(a, b) for a, b, *_ in dup_rows}
    for s0 in tqdm(range(0, len(valid), 1500), desc="dup search"):
        D = (nb - B[s0:s0 + 1500] @ B.T) / 2  # hamming
        ii, jj = np.where(D <= args.hamming)
        for a, b in zip(ii + s0, jj):
            if a >= b:
                continue
            mad = float(np.abs(T[a] - T[b]).mean())
            if mad <= args.thumb_mad:
                ia, ib = valid[a], valid[b]
                if (ia, ib) not in seen:
                    dup_rows.append((ia, ib, "visual", int(D[a - s0, b]), mad))
    cross = [d for d in dup_rows if split_of[d[0]] != split_of[d[1]]]
    same_word = lambda d: recs[d[0]]["folder_word"] == recs[d[1]]["folder_word"]
    summary.update(duplicates=dict(
        exact_md5_groups=len(exact_groups), pairs_total=len(dup_rows),
        pairs_cross_split=len(cross), pairs_within_split=len(dup_rows) - len(cross),
        pairs_cross_split_same_word=sum(same_word(d) for d in cross),
        cross_split_by_pair=dict(collections.Counter("-".join(sorted((recs[d[0]]["split"], recs[d[1]]["split"]))) for d in cross)),
        params=dict(hamming_max_of_320=args.hamming, thumb_mad_max=args.thumb_mad,
                    note="visual duplicates are candidates (cheap fingerprint); inspect duplicate_pairs.csv")))

    # ---------------- write
    with open(out / "duplicate_pairs.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["kind", "hamming", "thumb_mad", "split_a", "clip_a", "split_b", "clip_b"])
        for a, b, k, h, m in sorted(dup_rows, key=lambda d: (d[2], d[4])):
            w.writerow([k, h, f"{m:.2f}", recs[a]["split"], f'{recs[a]["folder_word"]}/{recs[a]["stem"]}',
                        recs[b]["split"], f'{recs[b]["folder_word"]}/{recs[b]["stem"]}'])
    cols = ["split", "folder_word", "stem", "label", "has_csv", "n_rows", "n_exact", "n_loose", "start", "end",
            "n_frames", "fps", "width", "height", "has_audio", "a_dur", "a_sr", "md5"]
    with open(out / "clip_table.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(recs)
    json.dump(summary, open(out / "audit_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    md = ["# LRW-AR dataset audit", "",
          f"Data root: `{root}`", "",
          "## 1. Counts", "",
          f"- Total clips found: **{summary['total_clips']}** (expected {summary['expected_total']}; "
          f"difference {summary['missing_vs_expected']})",
          f"- Clips per split: {summary['clips_per_split']} (expected 16000/2000/2000)",
          f"- Words per split: {summary['words_per_split']}",
          f"- Word/split cells that deviate from 160/20/20: **{summary['n_word_split_cells_deviating']}**", ""]
    if deviations:
        md += ["| word | split | count | expected |", "|---|---|---|---|"]
        md += [f"| {d['word']} | {d['split']} | {d['count']} | {d['expected']} |" for d in deviations]
    md += ["", "## 2. Completeness", "",
           f"- Clips without CSV: **{len(no_csv)}**; without audio stream: **{len(no_audio)}** (ffprobe errors: {len(probe_err)}); unreadable video: **{len(unreadable)}**",
           f"- Orphan CSVs / unexpected files: {len(orphans)}",
           f"- Filename label != folder name: {len(label_mismatch)}",
           f"- Frame counts: {summary['frame_count_dist']}; fps: {summary['fps_dist']}; resolution: {summary['resolution_dist']}",
           f"- Audio sample rates: {summary['audio_sample_rates']}", "",
           "## 3. Annotation check (target word occurrences per CSV, exact match like the official loader)", "",
           "| split | clips | 0x | 1x (kept) | >1x | dropped | dropped % |", "|---|---|---|---|---|---|---|"]
    for s in SPLITS + ["all"]:
        a = ann[s]; c = a["target_word_count_exact"]
        md.append(f"| {s} | {a['n']} | {c.get('0', 0)} | {c.get('1', 0)} | {c.get('>1', 0)} | {a['dropped_by_official_loader']} | {a['dropped_pct']} |")
    md += ["", f"- Words with most dropped clips: {summary['dropped_by_word_top15']}",
           f"- Kept clips with odd timing (end beyond video / end<=start): {len(over)}",
           f"- Target word duration (s), kept clips: {summary['target_word_duration_s']}", "",
           "## 4. Duplicates", "",
           f"- Exact md5 duplicate groups: {summary['duplicates']['exact_md5_groups']}",
           f"- Visual near-duplicate pairs (candidates): {summary['duplicates']['pairs_total']} "
           f"(cross-split: **{summary['duplicates']['pairs_cross_split']}**, of which same word: {summary['duplicates']['pairs_cross_split_same_word']})",
           f"- Cross-split breakdown: {summary['duplicates']['cross_split_by_pair']}",
           f"- Thresholds: {summary['duplicates']['params']}", "",
           "Files: `audit_summary.json`, `clip_table.csv`, `duplicate_pairs.csv`."]
    (out / "audit_report.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:60]))


if __name__ == "__main__":
    sys.exit(main())
