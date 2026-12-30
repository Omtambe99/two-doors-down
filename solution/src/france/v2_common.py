"""France v2 (b1 recipe + synthetic co-located sibling-swap decoys + the `sub1_sim` feature): shared plumbing.

Imports the B plumbing (src/france/ovh_b_common -> ovh_synth_pipe) and re-points its run log / results file to v2's
own files, so that no file of another agent is modified:
    log      eda_outputs/08_france_v2.log
    results  eda_outputs/08_france_v2_results.json     (build record of syn_FR_v2; FR_b1's record is copied in
                                                         read-only from b_retrain_results.json so syn_ents() works)
Work dir: data_cache/fr/v2/.  Thread budget: 8 (every v1 / v11 / synth thread variable is set to 8 before the first
import).  Feature lists: L2V2 = v1.1's 72 stage-1 features + `sub1_sim`; L3V2 = v1.1's stage-2 list + `sub1_sim`.
"""
from __future__ import annotations

import os

for _v in ("V11_THREADS", "POLARS_MAX_THREADS", "V1B_THREADS", "V1_THREADS", "BV0_THREADS", "S2_THREADS",
           "OVH_THREADS", "OMP_NUM_THREADS"):
    os.environ[_v] = "8"
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

from src.france import ovh_b_common as BC  # noqa: E402,I001

import json  # noqa: E402
from pathlib import Path  # noqa: E402

SP = BC.SP
ROOT = BC.ROOT
CACHE = SP.CACHE
V2 = CACHE / "fr" / "v2"
V2.mkdir(parents=True, exist_ok=True)
LOG = ROOT / "eda_outputs" / "08_france_v2.log"
RES = ROOT / "eda_outputs" / "08_france_v2_results.json"
SP.LOG = LOG
SP.RES = RES
SCRATCH = Path(os.environ.get("FRV2_SCRATCH", str(ROOT / "work" / "scratch" / "frv2")))
FEAT = "sub1_sim"
DECOY_SUFFIX = {"france", "groupe", "developpement", "participations", "distribution", "holding", "international"}


def seed_builds(tags=("FR_b1",)):
    """Copy B's build records (read-only source b_retrain_results.json) into v2's results file."""
    b = json.loads(BC.RES.read_text(encoding="utf-8")) if BC.RES.exists() else {}
    r = json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {}
    ch = False
    for t in tags:
        if t in b.get("build", {}) and t not in r.get("build", {}):
            r.setdefault("build", {})[t] = b["build"][t]
            ch = True
    if ch or not RES.exists():
        RES.write_text(json.dumps(r, indent=1, default=float), encoding="utf-8")


seed_builds()

Run = SP.Run
say = SP.say
res_set = SP.res_set
rel = SP.rel
syn_dir = SP.syn_dir


def feats():
    """(L2V2, L3V2, cols) = v1.1 feature lists + sub1_sim; cols = every column the train / score paths carry."""
    import src.baseline_v1 as V
    L2 = V.L2_FEATS + [FEAT]
    L3 = V.L3_FEATS + [FEAT]
    cols = list(dict.fromkeys(V.L2_FEATS + V.T1Q_SRC + [FEAT]))
    return L2, L3, cols


def log_line(what: str, status: str = "OK", nums: str = "-", outs: str = "-", sec: float = 0.0, start=None):
    t = SP.now()
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{start or t} | {t} | {sec:.0f}s | {what} | {status} | {nums} | out: {outs} | -\n")
