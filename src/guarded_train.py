"""src.train with a divergence guard (E5b / E2_c28 full runs): same CLI and behaviour as src.train, plus a stop if
the best val top-1 after epoch GUARD_EPOCH is below GUARD_MIN.

    python -X utf8 -m src.guarded_train --config ... (exactly the src.train arguments)

The guard reads src.train's per-epoch log line, which is printed after best.pt, last.pt and train_log.csv are
written for that epoch, so a stopped run is consistent and resumable. src/train.py itself is not changed (its
sha256 is part of the resume check). Exit code 3 and <run_dir>/DIVERGED.txt on a stop.
"""
import re
import sys

import src.train as T

GUARD_EPOCH, GUARD_MIN = 8, 0.20
LINE = re.compile(r"^\[(?P<rid>[^\]]+)\] epoch (?P<ep>\d+)/\d+ .*\| val loss \S+ top1 (?P<top1>[0-9.]+|nan)")


class Diverged(SystemExit):
    pass


def main():
    seen = {}
    orig = T.train_run

    def guarded(cfg, *args, **kw):
        paths = kw.get("paths")

        def log(msg):
            print(msg, flush=True)
            m = LINE.match(str(msg))
            if not m:
                return
            ep, v = int(m["ep"]), float(m["top1"])
            if not seen:  # include epochs logged before a resume (train_log.csv is complete up to this epoch)
                import csv
                f = paths["runs_root"] / m["rid"] / "train_log.csv"
                if f.exists():
                    for r in csv.DictReader(open(f, newline="")):
                        if r["val_top1"] not in ("", "nan"):
                            seen[int(r["epoch"])] = float(r["val_top1"])
            if v == v:
                seen[ep] = v
            if ep >= GUARD_EPOCH and max(seen.values(), default=0.0) < GUARD_MIN:
                d = paths["runs_root"] / m["rid"]
                (d / "DIVERGED.txt").write_text(f"best val top-1 {max(seen.values(), default=0.0):.4f} after epoch {ep} "
                                                f"< {GUARD_MIN} (guard at epoch {GUARD_EPOCH}). Stopped.\n", encoding="utf-8")
                print(f"DIVERGED: {m['rid']} best val top-1 {max(seen.values(), default=0.0):.4f} < {GUARD_MIN} after "
                      f"epoch {ep}. Stopping; nothing else is started.", flush=True)
                raise Diverged(3)
        return orig(cfg, *args, log=log, **kw)

    T.train_run = guarded
    T.main()


if __name__ == "__main__":
    sys.exit(main())
