"""Speaker clustering + speaker-independent split for LRW-AR (the dataset ships no speaker ids).

Phases (run in order; each is cached):
  embed    face embeddings (facenet-pytorch InceptionResnetV1/VGGFace2) for 3 frames per clip -> mean, L2-normalised
  cluster  KMeans(k=micro) -> agglomerative (average linkage, cosine) on centroids with a distance threshold
           chosen so that the number of speakers is closest to --target (36). Saves contact sheets.
  split    assign whole speaker clusters to val/test (~10% of clips each) with every word represented
           in every split; writes splits/split_speaker_independent.csv (+ split_official.csv)

    python -X utf8 scripts/speaker_cluster.py embed
    python -X utf8 scripts/speaker_cluster.py cluster --target 36
    python -X utf8 scripts/speaker_cluster.py split
"""
import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "LRW-AR" / "LRW-AR"
WORK = Path("C:/lrwar/speakers")
REP = ROOT / "reports" / "speakers"
SPLITS_DIR = ROOT / "splits"
AUDIT_TABLE = ROOT / "reports" / "audit" / "clip_table.csv"
FRAMES = (5, 15, 25)


def load_table():
    rows = list(csv.DictReader(open(AUDIT_TABLE, encoding="utf-8-sig")))
    for r in rows:
        r["clip"] = f'{r["folder_word"]}/{r["stem"]}'
        r["kept"] = r["n_exact"] == "1"
    return rows


PROCESSED = Path("C:/lrwar/processed")


def face_boxes(r):
    """Face box per sampled frame from the dlib landmarks saved by preprocess_lrwar.py (None if unavailable)."""
    f = PROCESSED / r["split"] / r["folder_word"] / f'{r["stem"]}.npz'
    if not f.exists():
        return None
    lm = np.load(f)["landmarks"]
    out = []
    for i in FRAMES:
        p = lm[min(i, len(lm) - 1)].astype(np.float32)
        x0, y0 = p.min(0); x1, y1 = p.max(0)
        cx, cy, side = (x0 + x1) / 2, (y0 + y1) / 2 - 0.1 * (y1 - y0), max(x1 - x0, y1 - y0) * 1.35  # incl. forehead/margin
        out.append((cx, cy, side))
    return out


def crop_face(img, box):
    cx, cy, side = box
    h, w = img.shape[:2]
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = int(round(cx + side / 2)), int(round(cy + side / 2))
    pad = max(0, -x0, -y0, x1 - w, y1 - h)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0 += pad; x1 += pad; y0 += pad; y1 += pad
    return img[y0:y1, x0:x1]


def read_frames(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        frames.append(im)
    cap.release()
    idx = [min(i, len(frames) - 1) for i in FRAMES]
    return [frames[i] for i in idx], frames[len(frames) // 2]


# ----------------------------------------------------------------------------- embed
def cmd_embed(a):
    import torch
    from facenet_pytorch import InceptionResnetV1
    rows = load_table()
    WORK.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = InceptionResnetV1(pretrained="vggface2").eval().to(dev)
    paths = [DATA / r["split"] / r["folder_word"] / f'{r["stem"]}.mp4' for r in rows]
    thumbs = np.zeros((len(rows), 64, 64, 3), np.uint8)  # for contact sheets
    emb = np.zeros((len(rows), 512), np.float32)

    def load(i):
        fr, mid = read_frames(paths[i])
        boxes = face_boxes(rows[i]) if a.face_crop else None
        if boxes:
            fr = [crop_face(f, b) for f, b in zip(fr, boxes)]
            mid = fr[1]
        x = np.stack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (160, 160), interpolation=cv2.INTER_AREA) for f in fr])
        return i, x, cv2.resize(mid, (64, 64), interpolation=cv2.INTER_AREA)

    B = 64
    from tqdm import tqdm
    with ThreadPoolExecutor(8) as ex:
        buf, ids = [], []
        def flush():
            nonlocal buf, ids
            if not buf:
                return
            x = torch.from_numpy(np.concatenate(buf)).permute(0, 3, 1, 2).float().to(dev)
            x = (x - 127.5) / 128.0  # facenet fixed standardisation
            with torch.no_grad():
                e = net(x).cpu().numpy().reshape(len(ids), len(FRAMES), 512)
            e = e.mean(1)
            emb[ids] = e / np.linalg.norm(e, axis=1, keepdims=True)
            buf, ids = [], []
        for i, x, th in tqdm(ex.map(load, range(len(rows))), total=len(rows), desc="embed"):
            buf.append(x); ids.append(i); thumbs[i] = th
            if len(ids) == B:
                flush()
        flush()
    np.savez_compressed(WORK / "embeddings.npz", emb=emb, thumbs=thumbs, clips=np.array([r["clip"] for r in rows]))
    print("saved", WORK / "embeddings.npz", emb.shape)


# ----------------------------------------------------------------------------- cluster
def cmd_cluster(a):
    from sklearn.cluster import AgglomerativeClustering, KMeans
    from sklearn.metrics import silhouette_score
    z = np.load(WORK / "embeddings.npz")
    emb, thumbs, clips = z["emb"], z["thumbs"], z["clips"]
    km = KMeans(n_clusters=a.micro, n_init=3, random_state=0).fit(emb)
    cent = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    counts = np.bincount(km.labels_, minlength=a.micro)
    scan = []
    for t in np.round(np.arange(0.05, 1.0, 0.01), 2):
        lab = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average", distance_threshold=float(t)).fit_predict(cent)
        scan.append((float(t), int(lab.max() + 1)))
    best_t, best_k = min(scan, key=lambda s: (abs(s[1] - a.target), s[0]))
    lab_c = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average", distance_threshold=best_t).fit_predict(cent)
    spk = lab_c[km.labels_]
    # relabel by size, 0 = biggest
    order = np.argsort(-np.bincount(spk))
    remap = {int(o): i for i, o in enumerate(order)}
    spk = np.array([remap[int(s)] for s in spk])
    sizes = np.bincount(spk)
    sil = float(silhouette_score(emb, spk, sample_size=4000, random_state=0, metric="cosine"))
    WORK.mkdir(parents=True, exist_ok=True)
    np.save(WORK / "speaker_cluster.npy", spk)
    info = dict(target=a.target, micro_clusters=a.micro, threshold_cosine_distance=best_t, n_clusters=int(spk.max() + 1),
                sizes=sizes.tolist(), silhouette_cosine=round(sil, 3), threshold_scan=scan)
    REP.mkdir(parents=True, exist_ok=True)
    json.dump(info, open(REP / "cluster_info.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "threshold_scan"}))
    # contact sheets: 40 random thumbnails per cluster (+ per-cluster word diversity is implicit)
    rng = np.random.default_rng(0)
    for k in range(spk.max() + 1):
        idx = np.where(spk == k)[0]
        pick = rng.choice(idx, min(40, len(idx)), replace=False)
        tiles = [thumbs[i] for i in pick]
        while len(tiles) % 10:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.concatenate([np.concatenate(tiles[r:r + 10], 1) for r in range(0, len(tiles), 10)], 0)
        sheet = cv2.copyMakeBorder(sheet, 22, 0, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(sheet, f"cluster {k}  n={len(idx)}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        ok, buf = cv2.imencode(".png", sheet)
        (REP / f"cluster_{k:02d}.png").write_bytes(buf.tobytes())
    # one overview montage: 8 faces from each cluster
    rows_ = []
    for k in range(spk.max() + 1):
        idx = np.where(spk == k)[0]
        pick = rng.choice(idx, min(10, len(idx)), replace=False)
        row = np.concatenate([thumbs[i] for i in pick] + [np.zeros((64, 64, 3), np.uint8)] * (10 - len(pick)), 1)
        cv2.putText(row, str(k), (2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        rows_.append(row)
    half = (len(rows_) + 1) // 2
    cols = [np.concatenate(rows_[:half], 0), np.concatenate(rows_[half:] + [np.zeros_like(rows_[0])] * (half - len(rows_[half:])), 0)]
    ok, buf = cv2.imencode(".png", np.concatenate(cols, 1))
    (REP / "overview.png").write_bytes(buf.tobytes())
    print("sheets ->", REP)


# ----------------------------------------------------------------------------- split
def cmd_split(a):
    rows = load_table()
    spk = np.load(WORK / "speaker_cluster.npy")
    clips = np.load(WORK / "embeddings.npz")["clips"]
    assert [r["clip"] for r in rows] == list(clips), "embedding order != audit table order"
    SPLITS_DIR.mkdir(exist_ok=True)
    # ---- official
    with open(SPLITS_DIR / "split_official.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["clip", "word", "split", "kept_by_official_loader"])
        for r in rows:
            w.writerow([r["clip"], r["folder_word"], r["split"], int(r["kept"])])
    words = sorted({r["folder_word"] for r in rows})
    wi = {w: i for i, w in enumerate(words)}
    K = int(spk.max() + 1)
    # per-cluster, per-word counts over KEPT clips (only those are usable for training/eval)
    M = np.zeros((K, len(words)), int)
    tot = np.zeros(K, int)
    for r, s in zip(rows, spk):
        tot[s] += 1
        if r["kept"]:
            M[s, wi[r["folder_word"]]] += 1
    N = tot.sum(); frac = a.frac; target = frac * N
    # cluster centroids -> cosine distance between clusters (leakage-risk proxy: a val/test cluster whose
    # nearest train cluster is very close might be the same person split in two)
    emb = np.load(WORK / "embeddings.npz")["emb"]
    cent = np.stack([emb[spk == k].mean(0) for k in range(K)]); cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    CD = 1 - cent @ cent.T
    eligible = [k for k in range(K) if tot[k] >= a.min_cluster]  # tiny one-off clusters always stay in train
    rng = np.random.default_rng(a.seed)
    best = None
    for _ in range(a.iters):
        perm = list(rng.permutation(eligible))
        val, test, sv, st = [], [], 0, 0
        for k in perm:
            if sv < 0.9 * target and sv + tot[k] <= 1.15 * target:
                val.append(int(k)); sv += tot[k]
            elif st < 0.9 * target and st + tot[k] <= 1.15 * target:
                test.append(int(k)); st += tot[k]
        if not val or not test:
            continue
        fv, ft = sv / N, st / N
        minv, mint = M[val].sum(0).min(), M[test].sum(0).min()
        train = [k for k in range(K) if k not in val and k not in test]
        margin = min(CD[np.ix_(val + test, train)].min(1))  # worst nearest-train distance over val/test clusters
        score = min(minv, mint) + 300 * margin - 400 * (abs(fv - frac) + abs(ft - frac))
        if best is None or score > best[0]:
            best = (score, sorted(val), sorted(test), minv, mint, fv, ft, float(margin))
    score, val, test, minv, mint, fv, ft, margin = best
    role = {k: "train" for k in range(K)}
    for k in val: role[k] = "val"
    for k in test: role[k] = "test"
    out = SPLITS_DIR / "split_speaker_independent.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["clip", "speaker_cluster", "split", "official_split", "kept_by_official_loader"])
        for r, s in zip(rows, spk):
            w.writerow([r["clip"], int(s), role[int(s)], r["split"], int(r["kept"])])
    sp = np.array([role[int(s)] for s in spk])
    kept = np.array([r["kept"] for r in rows])
    stats = {s: dict(clips=int((sp == s).sum()), kept_clips=int(((sp == s) & kept).sum()),
                     speakers=int(sum(1 for k in role if role[k] == s)), pct=round(100 * (sp == s).mean(), 2)) for s in ["train", "val", "test"]}
    wcount = {s: np.zeros(len(words), int) for s in stats}
    for r, s in zip(rows, sp):
        if r["kept"]:
            wcount[s][wi[r["folder_word"]]] += 1
    summary = dict(stats=stats, val_clusters=val, test_clusters=test,
                   min_kept_clips_per_word={s: int(wcount[s].min()) for s in stats},
                   words_with_zero_clips={s: int((wcount[s] == 0).sum()) for s in stats},
                   speaker_overlap_train_test=len({k for k in role if role[k] == "train"} & set(test)),
                   search_iters=a.iters, seed=a.seed, min_cluster_for_val_test=a.min_cluster,
                   min_cosine_dist_valtest_cluster_to_nearest_train_cluster=round(margin, 3),
                   cluster_sizes=tot.tolist())
    json.dump(summary, open(REP / "split_summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed"); e.add_argument("--face-crop", action="store_true", help="tight face crop from saved dlib landmarks (needs preprocessing done)")
    c = sub.add_parser("cluster"); c.add_argument("--target", type=int, default=36); c.add_argument("--micro", type=int, default=300)
    s = sub.add_parser("split"); s.add_argument("--frac", type=float, default=0.10); s.add_argument("--iters", type=int, default=20000); s.add_argument("--seed", type=int, default=0); s.add_argument("--min-cluster", type=int, default=100)
    a = ap.parse_args()
    {"embed": cmd_embed, "cluster": cmd_cluster, "split": cmd_split}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
