"""France overhaul B (retrain on train + synthetic France): shared plumbing.

Re-uses the A-synth pipeline (src/france/ovh_synth_pipe.py: generator -> normalizer -> DEFAULT_CONFIG blocking ->
real v1.1 pruner -> v1 pair features) but re-points its run log / results file to B's own files so that no file of
another agent is modified:
    log     eda_outputs/07_france_overhaul/b_retrain.log
    results eda_outputs/07_france_overhaul/b_retrain_results.json
The A-synth build records of the synthetic US / India universes (read-only, eda_outputs/07_france_overhaul/
a_synth_results.json) are copied into B's results file on first use so that ovh_synth_pipe.syn_ents() can resolve
their universe.
"""
from __future__ import annotations

import os

os.environ.setdefault("V11_THREADS", "12")
os.environ.setdefault("POLARS_MAX_THREADS", "12")

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.france import ovh_synth_pipe as SP  # noqa: E402

OUTD = ROOT / "eda_outputs" / "07_france_overhaul"
LOG = OUTD / "b_retrain.log"
RES = OUTD / "b_retrain_results.json"
A_RES = OUTD / "a_synth_results.json"
OVH = SP.OVH
BW = OVH / "b"                      # B's work dir (models, scores, submissions)
BW.mkdir(parents=True, exist_ok=True)

SP.LOG = LOG
SP.RES = RES


def seed_builds(tags: list[str]):
    """Copy A-synth's build records for `tags` (read-only source) into B's results file."""
    a = json.loads(A_RES.read_text(encoding="utf-8")) if A_RES.exists() else {}
    r = json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {}
    for t in tags:
        if t in a.get("build", {}) and t not in r.get("build", {}):
            r.setdefault("build", {})[t] = a["build"][t]
    RES.write_text(json.dumps(r, indent=1, default=float), encoding="utf-8")


Run = SP.Run
say = SP.say
res_set = SP.res_set
rel = SP.rel
syn_dir = SP.syn_dir


def log_line(what: str, status: str = "OK", nums: str = "-", outs: str = "-"):
    """One-line log entry for instantaneous actions (cleanups, notes)."""
    t = SP.now()
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{t} | {t} | 0s | {what} | {status} | {nums} | out: {outs} | -\n")
