"""France v4, step 4: the France-only variant FRV4 on top of upload_queue/9_FULL_B1_ce2 (US+India = t03full_ce2 matcher,
France = B1), its label-free report against B1, and staging.

  python -m src.france.v4_variant frv4   [--name v4]   # base 9_FULL_B1_ce2, France from pred_test_France_v4 at taus_v4.json,
                                                       # one-owner, candidates output_v11/candidate_pairs.tsv, official
                                                       # validator -> data_cache/fr/v4/sub/FRV4
  python -m src.france.v4_variant report [--name v4]   # FRV4 vs B1 (and B1NS, probe A, FRV2, FRV3, B0): pairs removed /
                                                       # added, France profile, pattern groups of 08_france_stage.md,
                                                       # overlap with B1NS's measured removal set, per-S1 break-even,
                                                       # synthetic-val truth rates of the v4-vs-b1 decision changes,
                                                       # expected dLB (group priors + B1NS enrichment model)
  python -m src.france.v4_variant examples             # markdown: random examples of the changes
  python -m src.france.v4_variant tokens               # swapped-in token kinds of the swap changes + token-structure
                                                       # scenario (06b generator structure + B1NS LB read, no v4 scores)
  python -m src.france.v4_variant stage --readme FILE  # upload_queue/21_FC2_FRV4/ (matching_results.tsv + README.txt +
                                                       # validator.out), sha256, independent non-France byte check vs base
make_variant is called in-process with its one-line log re-pointed to eda_outputs/11_france_v4.log.
group_expr / effect are copies of src/france/v3_variant.py's (not imported: importing v3 modules re-points the log).
"""
from __future__ import annotations

from src.france import v4_common as C  # noqa: I001
from src.france import v2_feat as VF  # noqa: E402
from src.france import v2_variant as V2V  # noqa: E402
from src.france import make_variant as MV  # noqa: E402

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

C.repoint()
MV.LOG = C.LOG
ROOT = C.ROOT
UQ = ROOT / "upload_queue"
BASE = UQ / "9_FULL_B1_ce2" / "matching_results.tsv"
B1_FILE = UQ / "14_FC_B1" / "matching_results.tsv"          # France = B1 (reference for the base's France rows)
CANDS = ROOT / "output_v11" / "candidate_pairs.tsv"
SUB = C.V4 / "sub"
STAGE_DIR = UQ / "21_FC2_FRV4"
K = C.K
N_FR = V2V.N_FR
TEST_ROWS = V2V.TEST_ROWS
PAT_COLS = ["hn", "street_eq", "x_nkey_eq", "hn_dK", "r_addr_empty", "legal", "r_is_acr"]
OTHER_FILES = {"B0": UQ / "1_B0" / "matching_results.tsv", "B1NS": UQ / "12_CE_B1NS" / "matching_results.tsv",
               "FRV2": UQ / "16_FC_FRV2" / "matching_results.tsv", "FRV3": UQ / "17_FC_FRV3" / "matching_results.tsv",
               "PA": UQ / "18c_FC_PA" / "matching_results.tsv"}
LB_B1NS, LB_B1 = 0.984077, 0.984121            # 12_CE_B1NS vs 11_CE_B1 (same US+India): B1NS set measured

# prior false share of a REMOVED pair / true share of an ADDED pair, by pattern group: (low, mid, high) of the quantity
# that makes the change good (= src/france/v3_variant.py PRIOR_*; sources listed there).
PRIOR_REMOVED_FALSE = {
    "legal-form-only difference": (0.00, 0.02, 0.10),
    "same name, address and legal": (0.00, 0.02, 0.10),
    "+K house-number offset": (0.10, 0.30, 0.60),
    "record address empty": (0.05, 0.20, 0.50),
    "same name key, different address": (0.02, 0.10, 0.30),
    "co-located one-sub unrelated (<50)": (0.15, 0.25, 0.40),
    "co-located one-sub related (50-80)": (0.05, 0.12, 0.25),
    "co-located one-sub typo-like (>=80)": (0.01, 0.05, 0.15),
    "co-located, 2+ words differ": (0.10, 0.25, 0.50),
    "acronym record": (0.10, 0.30, 0.60),
    "other": (0.20, 0.40, 0.70),
}
PRIOR_ADDED_TRUE = {k: (0.40, 0.65, 0.85) for k in PRIOR_REMOVED_FALSE}
PRIOR_ADDED_TRUE.update({"legal-form-only difference": (0.70, 0.90, 0.99), "same name, address and legal": (0.70, 0.90, 0.99),
                         "co-located one-sub typo-like (>=80)": (0.60, 0.85, 0.97),
                         "co-located one-sub unrelated (<50)": (0.20, 0.45, 0.70)})


def run_mv(out, args: list[str], label: str) -> dict:
    rc = MV.main(["--base", str(BASE), "--out-dir", str(out), "--candidates", str(CANDS), "--label", label] + args)
    if rc != 0:
        raise SystemExit(f"make_variant failed (rc {rc}) for {out}")
    return json.loads((out / "manifest.json").read_text(encoding="utf-8"))


def stage_frv4(name: str):
    taus = json.loads((C.V4 / f"taus_{name}.json").read_text(encoding="utf-8"))
    out = SUB / "FRV4"
    with C.Run(f"FRV4: France-only variant on 9_FULL_B1_ce2 from the v4 model scores (tau {taus['tau1']}/"
               f"{taus['tau2']}, {taus['choice']}) + one-owner; make_variant checks + official validator") as r:
        b_base, b_b1 = V2V.france_pairs_of(BASE), V2V.france_pairs_of(B1_FILE)
        same = b_base.join(b_b1, on=K, how="anti").height == 0 and b_b1.join(b_base, on=K, how="anti").height == 0
        assert same, "base France rows are not B1's"
        m = run_mv(out, ["--scores", str(C.V4 / f"pred_test_France_{name}.parquet"), "--score-col", "p",
                         "--tau1", str(taus["tau1"]), "--tau2", str(taus["tau2"]), "--one-owner"],
                   f"France v4 model ({name}: v3 recipe with cexl + cexl_gap_q instead of ce + ce_gap_q), taus "
                   f"{taus['choice']} {taus['tau1']}/{taus['tau2']}, one-owner, on 9_FULL_B1_ce2")
        d, c = m["diff_vs_base"], m["country_profile"]
        C.res_set(["variants", "FRV4"], {"manifest_diff": d, "profile": c, "validator": m["validator"],
                                         "sha256": m["output_sha256"], "checks": m.get("checks"),
                                         "base_france_equals_B1": same})
        r.nums.update(pairs_removed=d["pairs_removed"], pairs_added=d["pairs_added"],
                      rows_changed=d["country_rows_changed"], validator=m["validator"],
                      preds_per_s1=c["preds_per_s1"], share_empty=c["share_empty"], share_ge6=c.get("share_ge6"),
                      sha256=m["output_sha256"][:16], base_france_equals_B1=same)
        r.outs.append(C.rel(out / "matching_results.tsv"))


# ---------------------------------------------------------------------------------------------------------------------
def group_expr(sub1: str = C.FEAT) -> pl.Expr:
    """Exclusive pattern group (priority as 08_france_stage.md §4.1; = v3_variant.group_expr)."""
    same_addr = (pl.col("hn") == 1) & (pl.col("street_eq") == 1)
    co = same_addr & (pl.col("x_nkey_eq") == 0)
    return (pl.when(same_addr & (pl.col("x_nkey_eq") == 1) & pl.col("legal").is_in([1, 3]))
            .then(pl.lit("legal-form-only difference"))
            .when(same_addr & (pl.col("x_nkey_eq") == 1)).then(pl.lit("same name, address and legal"))
            .when(pl.col("hn_dK") == 1).then(pl.lit("+K house-number offset"))
            .when(pl.col("r_addr_empty") == 1).then(pl.lit("record address empty"))
            .when(pl.col("x_nkey_eq") == 1).then(pl.lit("same name key, different address"))
            .when(co & (pl.col(sub1) >= 80)).then(pl.lit("co-located one-sub typo-like (>=80)"))
            .when(co & (pl.col(sub1) >= 50)).then(pl.lit("co-located one-sub related (50-80)"))
            .when(co & (pl.col(sub1) >= 0)).then(pl.lit("co-located one-sub unrelated (<50)"))
            .when(co).then(pl.lit("co-located, 2+ words differ"))
            .when(pl.col("r_is_acr") == 1).then(pl.lit("acronym record"))
            .otherwise(pl.lit("other")).alias("group"))


def with_group(df: pl.DataFrame) -> pl.DataFrame:
    d = pl.read_parquet(TEST_ROWS, columns=K + PAT_COLS)
    x = VF.attach(df.join(d, on=K, how="left"), "test")
    return x.with_columns(group_expr())


def effect(pairs: pl.DataFrame, base: pl.DataFrame, kind: str, col: str) -> float:
    """Expected dF_France (per-S1 F0.5 model, the S1's other predictions assumed correct) of removing ('rm') or adding
    ('add') the pairs, each carrying its probability of being a GOOD change in `col` (= v3_variant.effect)."""
    f05 = V2V.f05
    if kind == "rm":
        per = pairs.group_by("s1_id").agg(m=pl.len(), q=pl.col(col).mean()).join(base.group_by("s1_id").len("k"),
                                                                                  on="s1_id", how="left")
        ex = 0.0
        for m, q, kk in zip(per["m"].to_list(), per["q"].to_list(), per["k"].to_list()):
            gain = 1.0 - (f05((kk - m) / kk, 1.0) if kk > m else 0.0)
            loss = (f05(1.0, (kk - m) / kk) if kk > m else 0.0) - 1.0
            ex += q * gain + (1 - q) * loss
        return ex / N_FR
    per = pairs.group_by("s1_id").agg(a=pl.len(), q=pl.col(col).mean()).join(base.group_by("s1_id").len("k"),
                                                                              on="s1_id", how="left").fill_null(0)
    ex = 0.0
    for a, q, kk in zip(per["a"].to_list(), per["q"].to_list(), per["k"].to_list()):
        g = 1.0 - (f05(1.0, kk / (kk + a)) if kk > 0 else 0.0)
        b = (f05(kk / (kk + a), 1.0) if kk > 0 else 0.0) - 1.0
        ex += q * g + (1 - q) * b
    return ex / N_FR


def enriched_false_share(pi: float, r: float, auc_: float) -> float:
    """Binormal model: in a set with false share pi, a score of AUC `auc_` (false vs true) removes the r fraction it
    ranks most false; returns the false share of that removed fraction (auc 0.5 -> pi)."""
    from scipy.optimize import brentq
    from scipy.stats import norm
    if r <= 0:
        return pi
    d = np.sqrt(2.0) * norm.ppf(auc_)
    f = lambda t: pi * norm.sf(t - d) + (1 - pi) * norm.sf(t) - r  # noqa: E731
    t = brentq(f, -20, 20)
    return float(pi * norm.sf(t - d) / r)


def syn_change_anatomy(name: str, tau: tuple, tags=("FR_v2", "FR_b1")) -> dict:
    """Synthetic-France val: pairs where v4 (at its France taus) and b1 (0.45/0.73), both two-tau + one-owner, decide
    differently; by pattern group, how many and their truth rate (share y = 1)."""
    from src.france.ovh_b_profile import two_tau_one_owner as tt
    md = C.V4 / f"model_{name}"
    out = {}
    for tag in tags:
        a = pl.read_parquet(md / f"synval_scores_{tag}.parquet")
        b = pl.read_parquet(C.V3 / "model_v3" / f"synval_scores_{tag}_b1.parquet")
        pa = tt(a.select(*K, "p"), *tau, True)[0].select(K)
        pb = tt(b.select(*K, "p"), 0.45, 0.73, True)[0].select(K)
        rm = pb.join(pa, on=K, how="anti")
        ad = pa.join(pb, on=K, how="anti")
        rows = pl.scan_parquet(C.syn_dir(tag) / "rows.parquet").filter(pl.col("fold") == 0).select(
            K + ["y"] + PAT_COLS).collect()
        g = VF.attach(rows, tag).with_columns(group_expr())
        o = {}
        for nm, s in (("removed_vs_b1", rm), ("added_vs_b1", ad)):
            x = s.join(g, on=K, how="left")
            t = x.group_by("group").agg(n=pl.len(), true_rate=pl.col("y").mean()).sort("n", descending=True)
            o[nm] = {"n": x.height, "true_rate": round(float(x["y"].mean()), 4) if x.height else None,
                     "by_group": {r_["group"]: [int(r_["n"]), round(float(r_["true_rate"]), 3)] for r_ in t.to_dicts()}}
        out[tag] = o
    return out


def stage_report(name: str):
    taus = json.loads((C.V4 / f"taus_{name}.json").read_text(encoding="utf-8"))
    g0 = json.loads((C.V4 / "gate0.json").read_text(encoding="utf-8"))
    syn_auc = float(np.mean(g0["gate"]["cexl"]))
    with C.Run("v4 report: FRV4 vs B1 (base France) and B1NS / probe A / FRV2 / FRV3 / B0: pairs removed / added, "
               "profile, pattern groups, overlap with the B1NS set, per-S1 break-even, synthetic-val truth rates of the "
               "changes, expected dLB") as r:
        sets = {"B1": V2V.france_pairs_of(BASE), "FRV4": V2V.france_pairs_of(SUB / "FRV4" / "matching_results.tsv")}
        for k, p in OTHER_FILES.items():
            sets[k] = V2V.france_pairs_of(p)
        res: dict = {"taus": taus, "profile": {k: V2V.profile(v) for k, v in sets.items()}}
        b1, v4 = sets["B1"], sets["FRV4"]
        rel = {}
        for b in ("B1", "B1NS", "PA", "FRV2", "FRV3", "B0"):
            B = sets[b]
            rel[f"FRV4_vs_{b}"] = dict(removed=B.join(v4, on=K, how="anti").height,
                                       added=v4.join(B, on=K, how="anti").height, common=v4.join(B, on=K, how="semi").height)
        rm = b1.join(v4, on=K, how="anti")
        ad = v4.join(b1, on=K, how="anti")
        b1ns_rm = b1.join(sets["B1NS"], on=K, how="anti")                   # the 25,325 measured pairs
        pa_rm, pa_ad = b1.join(sets["PA"], on=K, how="anti"), sets["PA"].join(b1, on=K, how="anti")
        f2_rm, f2_ad = b1.join(sets["FRV2"], on=K, how="anti"), sets["FRV2"].join(b1, on=K, how="anti")
        f3_rm, f3_ad = b1.join(sets["FRV3"], on=K, how="anti"), sets["FRV3"].join(b1, on=K, how="anti")
        rel.update(B1NS_removed_vs_B1=b1ns_rm.height,
                   FRV4_removed_in_B1NS_set=rm.join(b1ns_rm, on=K, how="semi").height,
                   B1NS_set_kept_by_FRV4=b1ns_rm.join(v4, on=K, how="semi").height,
                   PA_removed_vs_B1=pa_rm.height, PA_added_vs_B1=pa_ad.height,
                   FRV4_removed_in_PA_removed=rm.join(pa_rm, on=K, how="semi").height,
                   FRV4_added_in_PA_rider=ad.join(pa_ad, on=K, how="semi").height,
                   PA_rider_kept_by_FRV4=pa_ad.join(v4, on=K, how="semi").height,
                   FRV4_removed_in_FRV2_removed=rm.join(f2_rm, on=K, how="semi").height,
                   FRV4_added_in_FRV2_added=ad.join(f2_ad, on=K, how="semi").height,
                   FRV4_removed_in_FRV3_removed=rm.join(f3_rm, on=K, how="semi").height,
                   FRV4_added_in_FRV3_added=ad.join(f3_ad, on=K, how="semi").height,
                   FRV2_vs_B1=dict(removed=f2_rm.height, added=f2_ad.height),
                   FRV3_vs_B1=dict(removed=f3_rm.height, added=f3_ad.height))
        res["relations"] = rel
        # score context of the changes
        p4 = pl.read_parquet(C.V4 / f"pred_test_France_{name}.parquet", columns=K + ["p"]).rename({"p": "p_v4"})
        pb1 = pl.read_parquet(C.CACHE / "fr" / "ovh" / "b" / "pred_test_France_b1.parquet", columns=K + ["p"]).rename(
            {"p": "p_b1"})
        cx = C.cx_table("test_France").select(*K, "cexl")
        ce = pl.read_parquet(C.CACHE / "ce" / "ce_extra_full.parquet", columns=K + ["ce"]).join(cx.select(K), on=K,
                                                                                                  how="semi")
        rk = (pb1.sort(["s1_id", "p_b1", "rec_id"], descending=[False, True, False])
              .with_columns(rk_b1=pl.int_range(pl.len()).over("s1_id")).select(*K, "rk_b1"))
        in_ns = b1ns_rm.select(K).with_columns(in_b1ns=pl.lit(True))
        in_pa = pa_rm.select(K).with_columns(in_pa_low=pl.lit(True))
        rmg = (with_group(rm).join(p4, on=K, how="left").join(pb1, on=K, how="left").join(cx, on=K, how="left")
               .join(ce, on=K, how="left").join(rk, on=K, how="left").join(in_ns, on=K, how="left")
               .join(in_pa, on=K, how="left")
               .with_columns(pl.col("in_b1ns").fill_null(False), pl.col("in_pa_low").fill_null(False)))
        adg = (with_group(ad).join(p4, on=K, how="left").join(pb1, on=K, how="left").join(cx, on=K, how="left")
               .join(ce, on=K, how="left"))

        def table(x: pl.DataFrame) -> dict:
            t = (x.group_by("group").agg(n=pl.len(), s1=pl.col("s1_id").n_unique(), p_v4=pl.col("p_v4").mean(),
                                          p_b1=pl.col("p_b1").mean(), cexl=pl.col("cexl").mean(), ce=pl.col("ce").mean(),
                                          **({"b1_top1": (pl.col("rk_b1") == 0).mean(), "in_b1ns": pl.col("in_b1ns").mean(),
                                              "in_pa_low": pl.col("in_pa_low").mean()}
                                             if "in_b1ns" in x.columns else {}))
                 .sort("n", descending=True))
            return {d_["group"]: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d_.items() if k != "group"}
                    for d_ in t.to_dicts()}
        res["removed_by_group"] = table(rmg)
        res["added_by_group"] = table(adg)
        res["removed_b1_top1_share"] = round(float((rmg["rk_b1"] == 0).mean()), 4) if rmg.height else None
        s_b1, s_v4 = set(b1["s1_id"].unique().to_list()), set(v4["s1_id"].unique().to_list())
        res["s1_emptied"] = len(s_b1 - s_v4)
        res["s1_filled"] = len(s_v4 - s_b1)
        # B1NS set: what v4 does with it, and cexl inside it
        nsx = with_group(b1ns_rm).join(cx, on=K, how="left").join(p4, on=K, how="left").with_columns(
            removed_by_v4=pl.struct(K).is_in(rm.select(pl.struct(K)).to_series().implode()))
        res["b1ns_set"] = dict(
            pairs=nsx.height, removed_by_v4=int(nsx["removed_by_v4"].sum()),
            removed_share=round(float(nsx["removed_by_v4"].mean()), 4),
            cexl_mean_removed=round(float(nsx.filter(pl.col("removed_by_v4"))["cexl"].mean()), 3) if nsx["removed_by_v4"].any() else None,
            cexl_mean_kept=round(float(nsx.filter(~pl.col("removed_by_v4"))["cexl"].mean()), 3),
            share_cexl_lt0=round(float((nsx["cexl"] < 0).mean()), 4),
            removed_among_cexl_lt0=round(float(nsx.filter(pl.col("cexl") < 0)["removed_by_v4"].mean()), 4),
            removed_among_cexl_ge0=round(float(nsx.filter(pl.col("cexl") >= 0)["removed_by_v4"].mean()), 4))
        # break-even (per-S1 model on the B1 base)
        res["removed_effect"] = V2V.removal_effect(rm, b1) if rm.height else None
        res["added_effect"] = V2V.addition_effect(ad, b1) if ad.height else None
        rm_ns = rmg.filter(pl.col("in_b1ns"))
        rm_out = rmg.filter(~pl.col("in_b1ns"))
        res["removed_effect_in_B1NS_set"] = V2V.removal_effect(rm_ns, b1) if rm_ns.height else None
        res["removed_effect_outside_B1NS_set"] = V2V.removal_effect(rm_out, b1) if rm_out.height else None
        # B1NS's leaderboard reading -> implied false share of its removal set
        nsq = b1ns_rm.with_columns(q=pl.lit(1.0))
        g_ns, b_ns = effect(nsq, b1, "rm", "q"), effect(nsq.with_columns(q=pl.lit(0.0)), b1, "rm", "q")
        dF_meas = (LB_B1NS - LB_B1) / 0.15
        pi = (dF_meas - b_ns) / (g_ns - b_ns)
        res["b1ns_calibration"] = dict(pairs=b1ns_rm.height, dF_all_false=round(g_ns, 5), dF_all_true=round(b_ns, 5),
                                       dLB_measured=round(LB_B1NS - LB_B1, 6), dF_measured=round(dF_meas, 5),
                                       implied_false_share=round(pi, 3))
        # false share of v4's removals inside the B1NS set: binormal enrichment of the set's implied false share
        r_ns = rm_ns.height / max(b1ns_rm.height, 1)
        enr = {f"auc_{a:.2f}": round(enriched_false_share(pi, r_ns, a), 3) for a in (0.5, 0.65, 0.75, 0.85, syn_auc)}
        res["b1ns_removed_false_share_model"] = dict(pi=round(pi, 3), removed_fraction=round(r_ns, 4), by_auc=enr,
                                                     synthetic_cexl_auc=round(syn_auc, 4))
        ns_q = (max(pi - 0.10, 0.0), enriched_false_share(pi, r_ns, 0.75), enriched_false_share(pi, r_ns, syn_auc))
        exp = {}
        for i, lab in enumerate(("low", "mid", "high")):
            xr = rmg.with_columns(q=pl.col("group").replace_strict({g: v[i] for g, v in PRIOR_REMOVED_FALSE.items()},
                                                                   return_dtype=pl.Float64))
            xr = xr.with_columns(q=pl.when(pl.col("in_b1ns")).then(pl.lit(ns_q[i])).otherwise(pl.col("q")))
            xa = adg.with_columns(q=pl.col("group").replace_strict({g: v[i] for g, v in PRIOR_ADDED_TRUE.items()},
                                                                   return_dtype=pl.Float64))
            dfr_ns = effect(xr.filter(pl.col("in_b1ns")), b1, "rm", "q") if rm_ns.height else 0.0
            dfr_out = effect(xr.filter(~pl.col("in_b1ns")), b1, "rm", "q") if rm_out.height else 0.0
            dfa = effect(xa, b1, "add", "q") if xa.height else 0.0
            exp[lab] = dict(b1ns_false_share=round(ns_q[i], 3), dF_removed_b1ns=round(dfr_ns, 5),
                            dF_removed_other=round(dfr_out, 5), dF_added=round(dfa, 5),
                            dF=round(dfr_ns + dfr_out + dfa, 5), dLB=round(0.15 * (dfr_ns + dfr_out + dfa), 6))
        # scenario 'no enrichment': B1NS-set removals at exactly the measured implied share, other parts at mid
        xr0 = rmg.with_columns(q=pl.col("group").replace_strict({g: v[1] for g, v in PRIOR_REMOVED_FALSE.items()},
                                                                return_dtype=pl.Float64)).with_columns(
            q=pl.when(pl.col("in_b1ns")).then(pl.lit(pi)).otherwise(pl.col("q")))
        xa0 = adg.with_columns(q=pl.col("group").replace_strict({g: v[1] for g, v in PRIOR_ADDED_TRUE.items()},
                                                                return_dtype=pl.Float64))
        d0 = (effect(xr0, b1, "rm", "q") if xr0.height else 0.0) + (effect(xa0, b1, "add", "q") if xa0.height else 0.0)
        exp["mid_no_enrichment"] = dict(b1ns_false_share=round(pi, 3), dF=round(d0, 5), dLB=round(0.15 * d0, 6))
        res["expected"] = exp
        # the LB read -> false share of v4's B1NS-set removals (everything else at mid priors)
        if rm_ns.height:
            rest = exp["mid"]["dF_removed_other"] + exp["mid"]["dF_added"]
            g1 = effect(rm_ns.with_columns(q=pl.lit(1.0)), b1, "rm", "q")
            g0_ = effect(rm_ns.with_columns(q=pl.lit(0.0)), b1, "rm", "q")
            res["read_model"] = dict(
                note="dLB = 0.15 * (rest + g0 + x * (g1 - g0)); x = false share of v4's B1NS-set removals",
                rest_dF_mid=round(rest, 5), g_all_false=round(g1, 5), g_all_true=round(g0_, 5),
                x_at_dLB_0=round((-rest - g0_) / (g1 - g0_), 3),
                dLB_per_10pt=round(0.15 * 0.1 * (g1 - g0_), 6))
        res["syn_val_changes_vs_b1"] = syn_change_anatomy(name, (taus["tau1"], taus["tau2"]))
        (C.V4 / "report_numbers.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        C.res_set(["report"], res)
        rmg.write_parquet(C.V4 / "frv4_removed_vs_b1.parquet")
        adg.write_parquet(C.V4 / "frv4_added_vs_b1.parquet")
        r.nums.update(removed=rm.height, added=ad.height, in_b1ns=rel["FRV4_removed_in_B1NS_set"],
                      dLB_low=exp["low"]["dLB"], dLB_mid=exp["mid"]["dLB"], dLB_high=exp["high"]["dLB"],
                      dLB_mid_no_enrichment=exp["mid_no_enrichment"]["dLB"])
        r.outs += [C.rel(C.V4 / "report_numbers.json"), C.rel(C.V4 / "frv4_removed_vs_b1.parquet"),
                   C.rel(C.V4 / "frv4_added_vs_b1.parquet")]
        print(json.dumps(res, indent=1))


# ---------------------------------------------------------------------------------------------------------------------
NOISE_SUFFIX = {"fils", "associes", "cie", "services", "compagnie", "freres", "frs"}   # 06b §2: true-record noise at d = 0
DECOY_D0 = {"france", "groupe", "developpement"}      # 06b §2: +K decoy suffixes; at d = 0 ~78-86% true (mixture)
DECOY_K = {"participations", "distribution", "holding", "international"}               # pure +K decoy suffixes
UNREL = "co-located one-sub unrelated (<50)"


def token_kind(e: pl.Expr) -> pl.Expr:
    return (pl.when(e.is_in(list(NOISE_SUFFIX))).then(pl.lit("noise suffix"))
            .when(e.is_in(list(DECOY_D0))).then(pl.lit("france/groupe/developpement"))
            .when(e.is_in(list(DECOY_K))).then(pl.lit("+K decoy suffix"))
            .when(e.is_not_null()).then(pl.lit("other word"))
            .otherwise(pl.lit("not one-sub")))


def with_tokens(df: pl.DataFrame) -> pl.DataFrame:
    """df + out / inn (the S1-side and record-side substituted tokens of a one-word substitution) + kind of inn."""
    q, rr = VF.name_keys("test")
    x = df.join(q, on="s1_id", how="left").join(rr, on="rec_id", how="left")
    ps = [VF.sub1_pair(a, b) for a, b in zip(x["_qk"].to_list(), x["_rk"].to_list())]
    return x.drop("_qk", "_rk").with_columns(out=pl.Series([p[0] if p else None for p in ps], dtype=pl.String),
                                             inn=pl.Series([p[1] if p else None for p in ps], dtype=pl.String)
                                             ).with_columns(kind=token_kind(pl.col("inn")))


def stage_tokens(name: str):
    """Which word is swapped in v4's swap changes, and a scenario that uses only the generator structure (06b) and the
    B1NS leaderboard read, not v4's scores: suffix-type swaps (record gains a noise suffix fils/associes/cie/services
    or france/groupe/developpement) are mostly true at the same address; the B1NS set's LB-implied false share is then
    carried by its category-word swaps."""
    with C.Run("v4 tokens: swapped-in token kinds of the B1NS set (removed / kept by v4) and of v4's swap additions; "
               "token-structure scenario (generator-structure priors + B1NS LB read) for the expected dLB") as r:
        b1 = V2V.france_pairs_of(BASE)
        b1ns = b1.join(V2V.france_pairs_of(OTHER_FILES["B1NS"]), on=K, how="anti")
        rmg = pl.read_parquet(C.V4 / "frv4_removed_vs_b1.parquet")
        adg = pl.read_parquet(C.V4 / "frv4_added_vs_b1.parquet")
        v4 = V2V.france_pairs_of(SUB / "FRV4" / "matching_results.tsv")
        nst = with_tokens(b1ns).with_columns(removed_by_v4=~pl.struct(K).is_in(v4.select(pl.struct(K)).to_series().implode()))
        rmt, adt = with_tokens(rmg), with_tokens(adg)

        def kinds(x: pl.DataFrame) -> dict:
            t = x.group_by("kind").len().with_columns(share=pl.col("len") / pl.col("len").sum()).sort("len", descending=True)
            return {"n": x.height, "kinds": {k: [int(n), round(float(s), 3)] for k, n, s in t.iter_rows()},
                    "top_in": x.group_by("inn").len().sort("len", descending=True).head(10).rows(),
                    "top_out": x.group_by("out").len().sort("len", descending=True).head(8).rows()}
        out = {"B1NS_set": kinds(nst), "B1NS_removed_by_v4": kinds(nst.filter(pl.col("removed_by_v4"))),
               "B1NS_kept_by_v4": kinds(nst.filter(~pl.col("removed_by_v4"))),
               "added_unrelated_swaps": kinds(adt.filter(pl.col("group") == UNREL)),
               "added_related_swaps": kinds(adt.filter(pl.col("group") == "co-located one-sub related (50-80)")),
               "removed_related_swaps": kinds(rmt.filter(pl.col("group") == "co-located one-sub related (50-80)")),
               "removed_outside_B1NS_unrelated": kinds(rmt.filter((pl.col("group") == UNREL) & ~pl.col("in_b1ns")))}
        # token-structure scenario: false share of suffix-type swaps f_suf (low / mid / high = 0.15 / 0.10 / 0.05);
        # the B1NS set's LB-implied false share pi then fixes the category-word swaps' false share
        pi = C.res_get(["report", "b1ns_calibration", "implied_false_share"])
        suf = nst["kind"].is_in(["noise suffix", "france/groupe/developpement", "+K decoy suffix"])
        n_suf, n_cat = int(suf.sum()), int((~suf).sum())
        scen = {}
        for i, (lab, f_suf) in enumerate((("low", 0.15), ("mid", 0.10), ("high", 0.05))):
            f_cat = min(max((pi * nst.height - f_suf * n_suf) / n_cat, 0.0), 1.0)
            is_suf_r = pl.col("kind").is_in(["noise suffix", "france/groupe/developpement", "+K decoy suffix"])
            xr = rmt.with_columns(q=pl.col("group").replace_strict({g: v[i] for g, v in PRIOR_REMOVED_FALSE.items()},
                                                                   return_dtype=pl.Float64))
            xr = xr.with_columns(q=pl.when(pl.col("group").is_in([UNREL, "co-located one-sub related (50-80)"]) & is_suf_r)
                                 .then(pl.lit(f_suf)).when(pl.col("group") == UNREL).then(pl.lit(f_cat))
                                 .otherwise(pl.col("q")))
            xa = adt.with_columns(q=pl.col("group").replace_strict({g: v[i] for g, v in PRIOR_ADDED_TRUE.items()},
                                                                   return_dtype=pl.Float64))
            # b1 REMOVED the added swaps (p_b1 ~0.44): suffix-type additions get 10 points less than the kept ones
            xa = xa.with_columns(q=pl.when(pl.col("group").is_in([UNREL, "co-located one-sub related (50-80)"]) & is_suf_r)
                                 .then(pl.lit(1 - f_suf - 0.10)).when(pl.col("group") == UNREL).then(pl.lit(1 - f_cat))
                                 .otherwise(pl.col("q")))
            dfr, dfa = effect(xr, b1, "rm", "q"), effect(xa, b1, "add", "q")
            scen[lab] = dict(f_suffix_false=f_suf, f_category_false=round(f_cat, 3), dF_removed=round(dfr, 5),
                             dF_added=round(dfa, 5), dF=round(dfr + dfa, 5), dLB=round(0.15 * (dfr + dfa), 6))
        out["token_scenario"] = dict(pi_b1ns=pi, b1ns_suffix_pairs=n_suf, b1ns_category_pairs=n_cat, by=scen,
                                     note="removed/added unrelated or related one-sub swaps get the token-kind false "
                                          "share; every other group keeps the generic group priors of the break-even "
                                          "model (low/mid/high)")
        C.res_set(["tokens"], out)
        (C.V4 / "tokens.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
        r.nums.update(**{f"dLB_{k}": v["dLB"] for k, v in scen.items()}, n_suf=n_suf, n_cat=n_cat)
        r.outs.append(C.rel(C.V4 / "tokens.json"))
        print(json.dumps(out, indent=1, default=str))


def examples(n: int = 8, seed: int = 0) -> str:
    """Markdown: random examples of removed / added pairs per main group, with raw texts and scores."""
    s1 = pl.read_parquet(C.CACHE / "test_s1.parquet", columns=["entity_id", "business_name", "business_address"])
    pool = pl.concat([pl.read_parquet(C.CACHE / f"test_{s}.parquet", columns=["entity_id", "business_name",
                                                                            "business_address"]) for s in ("s2", "s3")])
    out = []
    for nm in ("removed", "added"):
        x = pl.read_parquet(C.V4 / f"frv4_{nm}_vs_b1.parquet")
        for g, c in x.group_by("group").len().sort("len", descending=True).head(5).iter_rows():
            e = x.filter(pl.col("group") == g)
            e = e.sample(min(n, e.height), seed=seed)
            e = (e.join(s1.rename({"entity_id": "s1_id", "business_name": "q_name", "business_address": "q_addr"}),
                        on="s1_id", how="left")
                 .join(pool.rename({"entity_id": "rec_id", "business_name": "r_name", "business_address": "r_addr"}),
                       on="rec_id", how="left"))
            out.append(f"\n#### {nm}: {g} (n = {c:,}; {e.height} random, seed {seed})\n")
            out.append("| S1 name | S1 address | record name | record address | p_b1 | p_v4 | cexl | ce |\n"
                       "|---|---|---|---|---|---|---|---|")
            for d in e.to_dicts():
                out.append(f"| {d['q_name']} | {d['q_addr']} | {d['r_name']} | {d['r_addr'] or '(empty)'} | "
                           f"{d['p_b1']:.3f} | {d['p_v4']:.3f} | {d['cexl']:.2f} | {d['ce']:.2f} |")
    return "\n".join(out)


def stage_stage(readme: str):
    src = SUB / "FRV4" / "matching_results.tsv"
    STAGE_DIR.mkdir(parents=True, exist_ok=False)
    with C.Run("stage upload_queue/21_FC2_FRV4: copy FRV4 matching_results.tsv + README.txt + validator.out; sha256; "
               "independent non-France byte check vs upload_queue/9_FULL_B1_ce2") as r:
        shutil.copyfile(src, STAGE_DIR / "matching_results.tsv")
        shutil.copyfile(SUB / "FRV4" / "validator.out", STAGE_DIR / "validator.out")
        h = V2V.sha256(STAGE_DIR / "matching_results.tsv")
        assert h == V2V.sha256(src)
        fr = set(V2V.france_s1()["entity_id"].to_list())
        with open(BASE, encoding="utf-8", newline="") as a, open(STAGE_DIR / "matching_results.tsv", encoding="utf-8",
                                                                newline="") as b:
            la, lb = a.read().split("\n"), b.read().split("\n")
        assert len(la) == len(lb)
        n_diff_nonfr = n_diff_fr = 0
        for x, y in zip(la, lb):
            if x != y:
                if x.split("\t", 1)[0] in fr:
                    n_diff_fr += 1
                else:
                    n_diff_nonfr += 1
        assert n_diff_nonfr == 0, "non-France rows differ from 9_FULL_B1_ce2"
        (STAGE_DIR / "README.txt").write_text(readme.replace("{SHA}", h), encoding="utf-8")
        C.res_set(["staged"], dict(path=C.rel(STAGE_DIR / "matching_results.tsv"), sha256=h,
                                   france_rows_changed=n_diff_fr, non_france_rows_changed=n_diff_nonfr))
        r.nums.update(sha256=h, rows=len(la) - 1, france_rows_changed=n_diff_fr, non_france_rows_changed=n_diff_nonfr)
        r.outs += [C.rel(STAGE_DIR / "matching_results.tsv"), C.rel(STAGE_DIR / "README.txt")]
        print("sha256", h, "france rows changed", n_diff_fr)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--name", default="v4")
    ap.add_argument("--readme", default=None)
    a = ap.parse_args(argv)
    if a.stage == "frv4":
        stage_frv4(a.name)
    elif a.stage == "report":
        stage_report(a.name)
    elif a.stage == "examples":
        print(examples())
    elif a.stage == "tokens":
        stage_tokens(a.name)
    elif a.stage == "stage":
        stage_stage(open(a.readme, encoding="utf-8").read())
    else:
        raise SystemExit(f"unknown stage {a.stage}")


if __name__ == "__main__":
    main()
