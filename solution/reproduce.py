"""Regenerate output/matching_results.tsv and output/candidate_pairs.tsv byte-identically from the organizers' data.

    python reproduce.py --data <organizers' dataset zip | student_resource folder | dataset folder>

Works from any working directory, on Windows or Linux (x86-64), with Python 3.11-3.13, CPU only (no GPU).  Options
and stages: README.md and src/repro/run.py.  Result: output_repro/ and the line "verify: REPRODUCTION OK" in
eda_outputs/repro.log.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("BER_LAUNCH_CWD", os.getcwd())   # relative --data / BER_DATA paths are relative to this folder
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

try:
    import numpy  # noqa: F401
    import polars  # noqa: F401
except ImportError as e:
    raise SystemExit(f"{e}.  Install the pinned packages first:  python -m pip install -r "
                     f"{ROOT / 'requirements-repro.txt'}")

from src.repro.run import main  # noqa: E402

if __name__ == "__main__":
    main()
