"""Where the organizers' data is: ONE resolver for every module, so the code runs from any folder layout.

The data folder ("student_resource") is any folder that contains dataset/test/test_source1.tsv (the organizers' zip
also has utils/validate_submission.py next to dataset/).  Resolution order, first hit wins:
  1. environment variable BER_DATA (set by `python reproduce.py --data PATH`): the student_resource folder, its
     dataset/ folder, or any folder above them (searched 4 levels down);
  2. <package root>/6ab10eb3b23ba_student_resource/student_resource (the organizers' zip unpacked in place);
  3. a search (4 levels down, skipping the pipeline's own work folders) of the package root, the folder the command
     was started from and the submission root two levels above the package root.
Nothing here reads data; callers that need the files call student_resource(required=True).
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "6ab10eb3b23ba_student_resource" / "student_resource"
_MARK = ("dataset", "test", "test_source1.tsv")
_SKIP = {"data_cache", "work", "output_repro", "eda_outputs", "src", "artifacts", "docs", "output", "__pycache__",
         ".git", ".venv", "venv", "env", "site-packages", "node_modules", "Lib", "lib", "Scripts", "bin"}
_cache: dict[str, Path | None] = {}


def launch_dir() -> Path:
    """The folder the user started from (reproduce.py records it before changing to the package root)."""
    return Path(os.environ.get("BER_LAUNCH_CWD", os.getcwd()))


def _is_sr(p: Path) -> bool:
    return p.joinpath(*_MARK).is_file()


def _find(base: Path, depth: int) -> Path | None:
    """Breadth-first search for a student_resource folder at or below base (a dataset/ folder maps to its parent)."""
    if not base.is_dir():
        return None
    level = [base]
    for _ in range(depth + 1):
        nxt = []
        for d in level:
            if _is_sr(d):
                return d
            if d.name == "dataset" and d.joinpath("test", "test_source1.tsv").is_file():
                return d.parent
            try:
                nxt += sorted(c for c in d.iterdir() if c.is_dir() and c.name not in _SKIP and not c.name.startswith("."))
            except OSError:
                pass
        level = nxt
    return None


def student_resource(required: bool = False) -> Path:
    """The student_resource folder (dataset/ inside; utils/ optional).  If nothing is found: the default location when
    required=False (callers that only name a path), else FileNotFoundError with instructions."""
    env = os.environ.get("BER_DATA", "").strip()
    if env not in _cache:
        hit = None
        if env:
            hit = _find((launch_dir() / Path(env).expanduser()).resolve(), 4)
            if hit is None and required:
                raise FileNotFoundError(f"no folder with dataset/test/test_source1.tsv under BER_DATA={env} (if it holds "
                                        "the dataset .zip, pass the zip file itself with --data)")
        if hit is None and _is_sr(DEFAULT):
            hit = DEFAULT
        if hit is None:
            for base in (ROOT, launch_dir(), ROOT.parent.parent):
                hit = _find(base.resolve(), 4)
                if hit is not None:
                    break
        _cache[env] = hit
    hit = _cache[env]
    if hit is None and required:
        raise FileNotFoundError(
            "organizers' data not found: no folder with dataset/test/test_source1.tsv"
            + (f" under BER_DATA={env}" if env else "") + ".  Pass it with  python reproduce.py --data <dataset zip, "
            "student_resource folder or dataset folder>  (or set BER_DATA).")
    return hit if hit is not None else DEFAULT


def validator() -> Path | None:
    """The official utils/validate_submission.py next to the dataset, if it is there."""
    p = student_resource() / "utils" / "validate_submission.py"
    return p if p.is_file() else None


def test_dir() -> Path:
    return student_resource() / "dataset" / "test"
