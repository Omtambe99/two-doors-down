"""t01 chain, step 1: op t01full_ce2x = the baseline_v12full recipe (stage 1 + 4 OOF fold models, stage-2 features +
model, two-tau evaluation on val fold 0 + held-out half) trained on the t01 kept set with the extra pair features
ce2 (data_cache/t01/ce_extra_t01_full.parquet) + cexl (data_cache/t01/cexl_extra_t01.parquet), exactly how
src/v1/t01_train.py drove t01full_ce2 (only the extras differ).

  python -m src.v1.t01_x_train train_s1,s2,evaluate,compare

Outputs: data_cache/t01/op_t01full_ce2x/ (s1_full, s1_fold{1-4}, oof, valpred, s2_train, s2_val, s2_model, s2pred_val),
results in data_cache/t01/v12full_results.json / v12full_v11res.json (ops.t01full_ce2x), compare_x.json.
compare: t01full_ce2x vs t01full_ce2 (0.989754: the cexl effect at t01) and vs t03full_ce2x (0.989896: the candidate
effect with the production matcher), full fold 0 (in-sample two-tau), the t01 model restricted to the t03 set, held-out
halves in both directions.  Protocol unchanged: nothing is fit on fold 0 except the thresholds.
"""
from __future__ import annotations

from src.v1 import t01_x_common as C  # noqa: I001  (thread env first)

import gc  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402

import polars as pl  # noqa: E402

K = C.K
say = C.say


def stage_compare():
    import src.baseline_v1 as V
    import src.baseline_v11 as V11
    from src.split import truth_pairs
    from src.v1 import rc_features as RCF
    from src.v1 import run_stage2 as RS
    ev = json.loads(C.V11RES.read_text(encoding="utf-8"))["ops"][C.OP]["eval"]
    ref = {C.REF_OP_CE2: json.loads((C.T01_REAL / "v12full_v11res.json").read_text(encoding="utf-8"))["ops"][C.REF_OP_CE2]["eval"],
           C.REF_OP_CE2X: json.loads((C.OUT / "08_full_v11res.json").read_text(encoding="utf-8"))["ops"][C.REF_OP_CE2X]["eval"]}
    with C.Run(f"compare {C.OP} vs {C.REF_OP_CE2} / {C.REF_OP_CE2X}: full fold 0 (in-sample taus), the t01 model on the "
               f"t03 set, held-out halves both directions") as r:
        e = V.val_ents()
        truth = truth_pairs(e.select("s1_id"))
        p01 = V11.op_scores(C.OP).join(e.select("s1_id"), on="s1_id", how="semi")
        p03 = V11.op_scores(C.REF_OP_CE2X).join(e.select("s1_id"), on="s1_id", how="semi")
        assert p01["s1_id"].n_unique() == e.height and p03["s1_id"].n_unique() == e.height
        p01r = p01.join(p03.select(K), on=K, how="semi")
        assert p01r.height == p03.height, (p01r.height, p03.height)
        out = {"cands_per_s1": {"t01": p01.height / e.height, "t03": p03.height / e.height},
               "pairs": {"t01": p01.height, "t03": p03.height, "extra": p01.height - p03.height}, "eval": {}}
        for name, pairs in (("t01x_on_t01_set", p01), ("t03x_on_t03_set", p03), ("t01x_on_t03_set", p01r)):
            res = RS.full_eval(pairs, name, truth, e, detail=False)
            out["eval"][name] = {k: res[k] for k in ("mix", "US", "India", "US_A", "US_B", "tau_US", "tau_India")}
            say(f"  {name}: mix {res['mix']:.6f} US {res['US']:.6f} India {res['India']:.6f} taus {res['tau_US']} "
                f"{res['tau_India']}")
        dummy = pl.DataFrame(schema={"s1_id": pl.String, "rec_id": pl.String, "universe": pl.String,
                                     "country": pl.String, "p": pl.Float64})
        evl = RCF.Evaluator(e, truth.select(K), dummy, {"US": (0.5, 0.5), "India": (0.5, 0.5)})
        ho = {n: evl.heldout(p, None) for n, p in (("t01x", p01), ("t03x", p03), ("t01x_on_t03set", p01r))}
        out["heldout"] = ho
        E = out["eval"]
        out["delta_vs_t03full_ce2x"] = {c: E["t01x_on_t01_set"][c] - E["t03x_on_t03_set"][c]
                                        for c in ("mix", "US", "India", "US_A", "US_B")}
        out["delta_model_only_on_t03_set"] = {c: E["t01x_on_t03_set"][c] - E["t03x_on_t03_set"][c]
                                              for c in ("mix", "US", "India")}
        out["delta_candidates_only"] = {c: E["t01x_on_t01_set"][c] - E["t01x_on_t03_set"][c]
                                        for c in ("mix", "US", "India")}
        out["delta_heldout_vs_t03full_ce2x"] = {k: ho["t01x"][k] - ho["t03x"][k]
                                                for k in ("mix", "dir_01to23", "dir_23to01", "US", "India")}
        out["eval_v11"] = {C.OP: {k: ev[k] for k in ("mix", "US", "India", "US_A", "US_B", "tau_US", "tau_India")},
                           **{op: {k: x[k] for k in ("mix", "US", "India", "US_A", "US_B", "tau_US", "tau_India")}
                              for op, x in ref.items()}}
        out["heldout_v11"] = {op: {k: x["heldout"][k]["mix"] for k in ("tuned_sub01", "applied_sub23", "retuned_sub23")}
                              for op, x in ((C.OP, ev), *ref.items())}
        out["delta_v11"] = {op: {c: ev[c] - x[c] for c in ("mix", "US", "India")} for op, x in ref.items()}
        out["delta_v11_heldout_applied_sub23"] = {op: ev["heldout"]["applied_sub23"]["mix"] -
                                                  x["heldout"]["applied_sub23"]["mix"] for op, x in ref.items()}
        out["stage1_only"] = {op: x["stage1_only"]["mix"] for op, x in ((C.OP, ev), *ref.items())}
        out["ceiling"] = {op: x["ceiling"]["mix"] for op, x in ((C.OP, ev), *ref.items())}
        (C.T01 / "compare_x.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
        r.nums.update(mix=ev["mix"], US=ev["US"], India=ev["India"],
                      d_vs_t01full_ce2=out["delta_v11"][C.REF_OP_CE2]["mix"],
                      d_vs_t03full_ce2x=out["delta_v11"][C.REF_OP_CE2X]["mix"],
                      d_US_vs_ce2x=out["delta_v11"][C.REF_OP_CE2X]["US"],
                      d_India_vs_ce2x=out["delta_v11"][C.REF_OP_CE2X]["India"],
                      d_heldout_vs_ce2x=out["delta_v11_heldout_applied_sub23"][C.REF_OP_CE2X],
                      d_ho_01to23_vs_ce2x=out["delta_heldout_vs_t03full_ce2x"]["dir_01to23"],
                      d_ho_23to01_vs_ce2x=out["delta_heldout_vs_t03full_ce2x"]["dir_23to01"],
                      d_model_only=out["delta_model_only_on_t03_set"]["mix"],
                      d_cands_only=out["delta_candidates_only"]["mix"],
                      tau_US=str(ev["tau_US"]), tau_India=str(ev["tau_India"]))
        r.outs.append(C.rel(C.T01 / "compare_x.json"))
        C.res_set(["train", "compare"], dict(r.nums))
        C.log_line(f"RESULT t01full_ce2x val mix {ev['mix']:.6f} (US {ev['US']:.6f}, India {ev['India']:.6f}) = "
                   f"{out['delta_v11'][C.REF_OP_CE2]['mix']:+.6f} vs t01full_ce2 {C.REF_MIX['t01full_ce2']:.6f}, "
                   f"{out['delta_v11'][C.REF_OP_CE2X]['mix']:+.6f} vs t03full_ce2x {C.REF_MIX['t03full_ce2x']:.6f} "
                   f"(US {out['delta_v11'][C.REF_OP_CE2X]['US']:+.6f}, India {out['delta_v11'][C.REF_OP_CE2X]['India']:+.6f}; "
                   f"held-out {out['delta_v11_heldout_applied_sub23'][C.REF_OP_CE2X]:+.6f}, both dirs "
                   f"{out['delta_heldout_vs_t03full_ce2x']['dir_01to23']:+.6f} / "
                   f"{out['delta_heldout_vs_t03full_ce2x']['dir_23to01']:+.6f}; candidates-only "
                   f"{out['delta_candidates_only']['mix']:+.6f}, model-only {out['delta_model_only_on_t03_set']['mix']:+.6f})")


if __name__ == "__main__":
    if C.SMOKE:
        C.smoke_train_rows()
    V12F = C.configure_v12f(extras=True)
    STAGES = {"train_s1": V12F.stage_train_s1, "s2": V12F.stage_s2, "evaluate": V12F.stage_evaluate,
              "compare": stage_compare}
    for st in sys.argv[1].split(","):
        STAGES[st]()
        gc.collect()
    say(f"process peak RSS {C.rss_gb():.1f} GB")
