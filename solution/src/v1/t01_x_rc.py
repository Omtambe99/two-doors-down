"""t01 chain, step 2: record-competition (rc) stage-2 features on top of op t01full_ce2x = src/v1/rc_run.py driven
unchanged (as src/v1/t01_rc.py did for t01full_ce2): rc features from a 30%-thinned claimant pool, stage 2 retrained
with the 5 rc features (seeds 0 and 1), taus tuned in-sample at 30% thinning then fixed, one-owner vs all universe
claimants, held-out halves; arm s0 is the staged arm.

  python -m src.v1.t01_x_rc feats,train,eval,gate

Outputs: data_cache/t01/rc_op_t01full_ce2x/, data_cache/t01/rc_results.json (key t01full_ce2x), gate.json.
GATE (task): rc s0 at 30% thinning (val mix, one-owner) >= 0.990579 (file 24's rc-on-t03full_ce2x, the model behind
25's US+India rows) + 0.0002 = 0.990779; else 'GATE FAIL' is logged and the process exits 3 (the chain stops before the
test path).  T01_GATE_SKIP=1 (smoke) logs the verdict and continues.
"""
from __future__ import annotations

from src.v1 import t01_x_common as C  # noqa: I001  (thread env first)

import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402

RC = C.configure_rc()


def stage_gate():
    ev = RC.res_get(["eval"])
    assert ev is not None, "run eval first"
    s0 = ev["s0"]
    mix30, bar = s0["t30"]["mix"], C.GATE_REF + C.GATE_MARGIN
    ok = bool(mix30 >= bar)
    out = dict(rc_s0_t30=mix30, US=s0["t30"]["US"], India=s0["t30"]["India"], bar=bar, ref_24_rc_on_ce2x=C.GATE_REF,
               margin=C.GATE_MARGIN, d_vs_24=mix30 - C.GATE_REF,
               d_vs_rc_on_t01full_ce2=mix30 - C.REF_MIX["rc_t01full_ce2_t30"],
               heldout_t30=s0["heldout_t30"]["mix"], heldout_dirs=[s0["heldout_t30"]["dir_01to23"],
                                                                   s0["heldout_t30"]["dir_23to01"]],
               base_t30=ev["base"]["t30"]["mix"], rc_gain_t30=s0["d_t30"]["mix"], rc_gain_t00=s0["d_t00"]["mix"],
               rc_gain_t50=s0["d_t50"]["mix"], taus=s0["taus"], s1_t30=ev.get("s1", {}).get("t30", {}).get("mix"),
               bag_t30=ev.get("bag", {}).get("t30", {}).get("mix"), rc_gates=s0["gates"], G4=ev["G4_seeds_agree"],
               passed=ok)
    (C.T01 / "gate.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    C.res_set(["rc", "gate"], out)
    C.log_line(f"GATE {'PASS' if ok else 'FAIL'}: rc s0 t30 val mix {mix30:.6f} (US {out['US']:.6f}, India "
               f"{out['India']:.6f}) vs bar {bar:.6f} = 24's rc-on-ce2x {C.GATE_REF:.6f} + {C.GATE_MARGIN}; "
               f"delta vs 24 {out['d_vs_24']:+.6f}, vs rc-on-t01full_ce2 {out['d_vs_rc_on_t01full_ce2']:+.6f}; "
               f"held-out t30 {out['heldout_t30']:.6f} ({out['heldout_dirs'][0]:.6f} / {out['heldout_dirs'][1]:.6f}); "
               f"rc gain d30 {out['rc_gain_t30']:+.6f} d50 {out['rc_gain_t50']:+.6f}; taus {out['taus']}; "
               f"s1 t30 {out['s1_t30']}; bag t30 {out['bag_t30']}")
    C.say("GATE", out)
    if not ok:
        if os.environ.get("T01_GATE_SKIP", "0") == "1":
            C.log_line("GATE FAIL ignored (T01_GATE_SKIP=1)")
        else:
            sys.exit(3)


if __name__ == "__main__":
    for st in sys.argv[1].split(","):
        if st == "gate":
            stage_gate()
        else:
            RC.STAGES[st]()
