"""Thin wrapper so `python scripts/eval_test.py ...` works; the code is src/eval_test.py (run as a module)."""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
runpy.run_module("src.eval_test", run_name="__main__")
