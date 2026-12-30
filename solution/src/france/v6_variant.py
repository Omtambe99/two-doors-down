"""France v6, step 4: the France-only variant FRV6 on top of upload_queue/25_FCXRC_FRV5 (US+India = t03full_ce2x + rc,
France = v5), its label-free report against v5's France, and staging.

  python -m src.france.v6_variant repro                # make_variant(base 25, v5 scores, 0.56/0.73, one-owner) must
                                                       # reproduce 25 byte for byte (sha 9fa41e31...) -> build semantics
  python -m src.france.v6_variant frv6   [--name v6]   # base 25, France from pred_test_France_<name> at taus_<name>.json,
                                                       # one-owner, candidates output_v11/candidate_pairs.tsv, official
                                                       # validator -> data_cache/fr/v6/sub/FRV6
  python -m src.france.v6_variant report [--name v6]   # FRV6 vs v5's France (25): removed / added by pattern group and
                                                       # by pseudo-fold, rc context, per-S1 break-even, expected dLB
                                                       # (views a*p_v6 + (1-a)*p_v5; synthetic transfer), synthetic-val
                                                       # truth rates of the same kinds of change
  python -m src.france.v6_variant stage --readme FILE  # upload_queue/27_FCXRC_FRV6/ (+ README.txt, validator.out);
                                                       # independent non-France byte check vs 25
"""
from __future__ import annotations

from src.france import v6_common as C  # noqa: I001
from src.france import v4_variant as V4V  # noqa: E402   (re-points the shared log to v4's on import)
from src.france import v2_variant as V2V  # noqa: E402
from src.france import v2_feat as VF  # noqa: E402
from src.france import make_variant as MV  # noqa: E402

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402

import polars as pl  # noqa: E402

C.repoint()
MV.LOG = C.LOG
ROOT = C.ROOT
UQ = ROOT / "upload_queue"
BASE = C.FILE25
BASE_SHA = C.SHA25
CANDS = ROOT / "output_v11" / "candidate_pairs.tsv"
SUB = C.V6 / "sub"
STAGE_DIR = UQ / "27_FCXRC_FRV6"
K = C.K
N_FR = V2V.N_FR
LB_24 = 0.989509


def run_mv(out, args: list[str], label: str) -> dict:
    rc = MV.main(["--base", str(BASE), "--out-dir", str(out), "--candidates", str(CANDS), "--label", label] + args)
    if rc != 0:
        raise SystemExit(f"make_variant failed (rc {rc}) for {out}")
    return json.loads((out / "manifest.json").read_text(encoding="utf-8"))


def stage_repro():
    out = C.SCRATCH / "repro_25"
    with C.Run("[v6] build-semantics check: make_variant(base 25, France from pred_test_France_v5r30 at 0.56/0.73 + "
               "one-owner, candidates) must reproduce upload_queue/25_FCXRC_FRV5 byte for byte") as r:
        assert V2V.sha256(BASE) == BASE_SHA, "25's sha changed"
        m = run_mv(out, ["--scores", str(C.PRED_V5), "--score-col", "p", "--tau1", str(C.V5_TAUS[0]),
                         "--tau2", str(C.V5_TAUS[1]), "--one-owner"], "repro of 25's France (v5)")
        r.nums.update(sha256=m["output_sha256"][:16], equals_25=m["output_sha256"] == BASE_SHA,
                      rows_changed=m["diff_vs_base"]["country_rows_changed"], validator=m["validator"])
        assert m["output_sha256"] == BASE_SHA, "make_variant does not reproduce 25"
        C.res_set(["repro_25"], dict(r.nums))


def stage_frv6(name: str):
    from src.france import v2_train as V2T
    taus = json.loads((C.V6 / f"taus_{name}.json").read_text(encoding="utf-8"))
    out = SUB / "FRV6"
    with C.Run(f"[{name}] FRV6: France-only variant on 25_FCXRC_FRV5 from the v6 scores (tau {taus['tau1']}/"
               f"{taus['tau2']}, {taus['choice']}) + one-owner; make_variant checks + official validator; France rows "
               f"re-derived independently") as r:
        assert V2V.sha256(BASE) == BASE_SHA
        m = run_mv(out, ["--scores", str(C.V6 / f"pred_test_France_{name}.parquet"), "--score-col", "p",
                         "--tau1", str(taus["tau1"]), "--tau2", str(taus["tau2"]), "--one-owner"],
                   f"France v6 ({name}: v5 + pseudo-label self-training on test France), taus {taus['choice']} "
                   f"{taus['tau1']}/{taus['tau2']}, one-owner, on 25_FCXRC_FRV5")
        sc = pl.read_parquet(C.V6 / f"pred_test_France_{name}.parquet", columns=K + ["p"])
        exp = V2T.two_tau_one_owner(sc, taus["tau1"], taus["tau2"]).select(K)
        got = V2V.france_pairs_of(out / "matching_results.tsv")
        d_exp = exp.join(got, on=K, how="anti").height + got.join(exp, on=K, how="anti").height
        d, c = m["diff_vs_base"], m["country_profile"]
        C.res_set(["variants", "FRV6"], {"name": name, "manifest_diff": d, "profile": c, "validator": m["validator"],
                                         "sha256": m["output_sha256"], "checks": m.get("checks"),
                                         "france_vs_recomputed_pairs_differ": d_exp, "pairs": got.height})
        r.nums.update(pairs_removed=d["pairs_removed"], pairs_added=d["pairs_added"],
                      rows_changed=d["country_rows_changed"], validator=m["validator"], pairs=got.height,
                      preds_per_s1=c["preds_per_s1"], share_empty=c["share_empty"],
                      france_vs_recomputed_pairs_differ=d_exp, sha256=m["output_sha256"][:16])
        assert d_exp == 0 and m["validator"] == "PASS", r.nums
        r.outs.append(C.rel(out / "matching_results.tsv"))


# ---------------------------------------------------------------------------------------------------------------------
def syn_changes(name: str, taus: tuple, frac_tag: str = "t00") -> dict:
    """Synthetic val: pairs where v6 (at its taus) and v5 (at 0.56/0.73), both two-tau + one-owner among the val S1,
    decide differently; count + truth rate, by pattern group."""
    from src.france.ovh_b_profile import two_tau_one_owner as tt
    out = {}
    for tag in ("FR_v2", "FR_b1"):
        a = pl.read_parquet(C.mdir(name) / f"synval_scores_{tag}_{frac_tag}.parquet")
        b = pl.read_parquet(C.M5 / f"synval_scores_{tag}_{frac_tag}.parquet")
        pa = tt(a.select(*K, "p"), *taus, True)[0].select(K)
        pb = tt(b.select(*K, "p"), *C.V5_TAUS, True)[0].select(K)
        rm, ad = pb.join(pa, on=K, how="anti"), pa.join(pb, on=K, how="anti")
        rows = pl.scan_parquet(C.syn_dir(tag) / "rows.parquet").filter(pl.col("fold") == 0).select(
            K + ["y"] + V4V.PAT_COLS).collect()
        g = VF.attach(rows, tag).with_columns(V4V.group_expr())
        o = {}
        for nm, s in (("removed_vs_v5", rm), ("added_vs_v5", ad)):
            x = s.join(g, on=K, how="left")
            t = x.group_by("group").agg(n=pl.len(), true_rate=pl.col("y").mean()).sort("n", descending=True)
            o[nm] = {"n": x.height, "true_rate": round(float(x["y"].mean()), 4) if x.height else None,
                     "by_group": {d["group"]: [int(d["n"]), round(float(d["true_rate"]), 3)] for d in t.to_dicts()}}
        out[tag] = o
    return out


def stage_report(name: str):
    taus = json.loads((C.V6 / f"taus_{name}.json").read_text(encoding="utf-8"))
    tau = (taus["tau1"], taus["tau2"])
    with C.Run(f"[{name}] report: FRV6 vs v5's France (25): pairs removed / added, profile, pattern groups, pseudo-fold "
               f"split, rc context, per-S1 break-even, expected dLB (views + synthetic transfer), synthetic-val truth "
               f"rates") as r:
        v5 = V2V.france_pairs_of(BASE)
        v6 = V2V.france_pairs_of(SUB / "FRV6" / "matching_results.tsv")
        res: dict = {"taus": taus, "profile": {"v5 (25)": V2V.profile(v5), "FRV6": V2V.profile(v6)}}
        rm, ad = v5.join(v6, on=K, how="anti"), v6.join(v5, on=K, how="anti")
        p5 = pl.read_parquet(C.PRED_V5, columns=K + ["p"]).rename({"p": "p_v5"})
        p6 = pl.read_parquet(C.V6 / f"pred_test_France_{name}.parquet", columns=K + ["p"]).rename({"p": "p_v6"})
        rc = pl.read_parquet(C.V6 / "rc_test_France.parquet")
        cx = C.C4.cx_table("test_France").select(*K, "cexl")
        fo = C.fr_folds()
        rk5 = (p5.sort(["s1_id", "p_v5", "rec_id"], descending=[False, True, False])
               .with_columns(rk_v5=pl.int_range(pl.len()).over("s1_id")).select(*K, "rk_v5"))

        def ctx(x):
            return (V4V.with_group(x).join(p5, on=K, how="left").join(p6, on=K, how="left").join(rc, on=K, how="left")
                    .join(cx, on=K, how="left").join(rk5, on=K, how="left").join(fo, on="s1_id", how="left")
                    .with_columns(heldout=pl.col("fold") == 0))
        rmg, adg = ctx(rm), ctx(ad)

        def table(x: pl.DataFrame) -> dict:
            t = (x.group_by("group").agg(n=pl.len(), p_v5=pl.col("p_v5").mean(), p_v6=pl.col("p_v6").mean(),
                                          rc_max_oth=pl.col("rc_max_oth").mean(),
                                          sh_competitor_ge05=(pl.col("rc_max_oth") >= 0.5).mean(),
                                          cexl=pl.col("cexl").mean(), v5_top1=(pl.col("rk_v5") == 0).mean(),
                                          sh_heldout=pl.col("heldout").mean())
                 .sort("n", descending=True))
            return {d["group"]: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items() if k != "group"}
                    for d in t.to_dicts()}

        def foldsplit(x: pl.DataFrame) -> dict:
            n0 = int(x["heldout"].sum())
            return {"heldout_fold0": n0, "trained_folds1_4": x.height - n0,
                    "per_1000_s1_heldout": round(1000.0 * n0 / 51515, 3),
                    "per_1000_s1_trained": round(1000.0 * (x.height - n0) / (N_FR - 51515), 3)}
        res["removed"] = dict(n=rm.height, s1=rm["s1_id"].n_unique(), by_group=table(rmg), by_fold=foldsplit(rmg),
                              sh_competitor_ge05=round(float((rmg["rc_max_oth"] >= 0.5).mean()), 4) if rm.height else None,
                              sh_no_competitor=round(float((rmg["rc_n_oth"] == 0).mean()), 4) if rm.height else None,
                              v5_top1_share=round(float((rmg["rk_v5"] == 0).mean()), 4) if rm.height else None,
                              sh_v5_confident=round(float((rmg["p_v5"] >= C.POS_P).mean()), 4) if rm.height else None)
        res["added"] = dict(n=ad.height, s1=ad["s1_id"].n_unique(), by_group=table(adg), by_fold=foldsplit(adg),
                            sh_competitor_ge05=round(float((adg["rc_max_oth"] >= 0.5).mean()), 4) if ad.height else None,
                            sh_no_competitor=round(float((adg["rc_n_oth"] == 0).mean()), 4) if ad.height else None,
                            sh_v5_confident_neg=round(float((adg["p_v5"] <= C.NEG_P).mean()), 4) if ad.height else None)
        s5, s6 = set(v5["s1_id"].unique().to_list()), set(v6["s1_id"].unique().to_list())
        res["s1_emptied"], res["s1_filled"] = len(s5 - s6), len(s6 - s5)
        res["removed_effect"] = V2V.removal_effect(rm, v5) if rm.height else None
        res["added_effect"] = V2V.addition_effect(ad, v5) if ad.height else None
        views = {}
        for a in (0.0, 0.25, 0.5, 0.7, 0.9, 1.0):
            xr = rmg.with_columns(q=1.0 - (a * pl.col("p_v6") + (1 - a) * pl.col("p_v5")))
            xa = adg.with_columns(q=a * pl.col("p_v6") + (1 - a) * pl.col("p_v5"))
            dfr = V4V.effect(xr, v5, "rm", "q") if xr.height else 0.0
            dfa = V4V.effect(xa, v5, "add", "q") if xa.height else 0.0
            views[f"a_{a:.2f}"] = dict(dF_removed=round(dfr, 5), dF_added=round(dfa, 5), dF=round(dfr + dfa, 5),
                                       dLB=round(0.15 * (dfr + dfa), 6))
        res["views"] = views
        res["syn_val_changes_vs_v5"] = syn_changes(name, tau)
        sv = res["syn_val_changes_vs_v5"]
        tr_view = {}
        for kind, df, col in (("removed_vs_v5", rmg, "rm"), ("added_vs_v5", adg, "add")):
            tot = {}
            for tag in ("FR_v2", "FR_b1"):
                for g_, (n_, t_) in sv[tag][kind]["by_group"].items():
                    a_ = tot.setdefault(g_, [0, 0.0])
                    a_[0] += n_
                    a_[1] += n_ * t_
            overall = sum(v[1] for v in tot.values()) / max(sum(v[0] for v in tot.values()), 1)
            rate = {g_: (v[1] / v[0] if v[0] >= 20 else overall) for g_, v in tot.items()}
            q = df.with_columns(t=pl.col("group").replace_strict(rate, default=overall, return_dtype=pl.Float64))
            q = q.with_columns(q=(1.0 - pl.col("t")) if col == "rm" else pl.col("t"))
            tr_view[kind] = dict(rates={k: round(v, 3) for k, v in rate.items()}, overall=round(overall, 4),
                                 dF=round(V4V.effect(q, v5, col, "q"), 5) if q.height else 0.0)
        tr_view["dF"] = round(tr_view["removed_vs_v5"]["dF"] + tr_view["added_vs_v5"]["dF"], 5)
        tr_view["dLB"] = round(0.15 * tr_view["dF"], 6)
        res["synthetic_group_rate_view"] = tr_view
        g = C.res_get(["gate", name]) or {}
        t0 = C.ftag(g.get("gate_primary_frac", 0.0))
        dsyn = {tag: g.get(f"{tag}_{t0}", {}).get("d") for tag in ("FR_v2", "FR_b1")}
        doo = {tag: g.get(f"{tag}_{t0}", {}).get("d_oo") for tag in ("FR_v2", "FR_b1")}
        if all(v is not None for v in dsyn.values()):
            lo = min(min(dsyn.values()), min(doo.values()))
            mid = sum(dsyn.values()) / 2
            hi = max(dsyn.values())
            res["expected_from_synthetic"] = dict(
                d_syn=dsyn, d_syn_one_owner=doo,
                dLB_low=round(0.15 * lo, 6), dLB_mid=round(0.15 * mid * 1.2, 6), dLB_high=round(0.15 * hi * 1.45, 6),
                note="dLB = 0.15 * dF_France; low = smallest synthetic gain (one-owner or not) x1.0; mid = mean gain x1.2 "
                     "(v4's FR_v2 transfer / US+India rc LB/val); high = largest synthetic gain x1.45")
        (C.V6 / "report_numbers.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        C.res_set(["report", name], res)
        rmg.write_parquet(C.V6 / "frv6_removed_vs_v5.parquet")
        adg.write_parquet(C.V6 / "frv6_added_vs_v5.parquet")
        r.nums.update(removed=rm.height, added=ad.height, s1_emptied=res["s1_emptied"], s1_filled=res["s1_filled"],
                      rm_competitor_ge05=res["removed"]["sh_competitor_ge05"],
                      ad_no_competitor=res["added"]["sh_no_competitor"],
                      rm_per1000_heldout=res["removed"]["by_fold"]["per_1000_s1_heldout"],
                      rm_per1000_trained=res["removed"]["by_fold"]["per_1000_s1_trained"],
                      ad_per1000_heldout=res["added"]["by_fold"]["per_1000_s1_heldout"],
                      ad_per1000_trained=res["added"]["by_fold"]["per_1000_s1_trained"],
                      **{f"view_{k}": v["dLB"] for k, v in views.items()})
        print(json.dumps(res, indent=1, default=float))


def stage_stage(readme: str):
    src = SUB / "FRV6" / "matching_results.tsv"
    STAGE_DIR.mkdir(parents=True, exist_ok=False)
    with C.Run("[v6] stage upload_queue/27_FCXRC_FRV6: copy FRV6 matching_results.tsv + README.txt + validator.out; "
               "sha256; independent non-France byte check vs upload_queue/25_FCXRC_FRV5") as r:
        assert V2V.sha256(BASE) == BASE_SHA
        shutil.copyfile(src, STAGE_DIR / "matching_results.tsv")
        shutil.copyfile(SUB / "FRV6" / "validator.out", STAGE_DIR / "validator.out")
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
        assert n_diff_nonfr == 0, "non-France rows differ from 25_FCXRC_FRV5"
        (STAGE_DIR / "README.txt").write_text(readme.replace("{SHA}", h), encoding="utf-8")
        C.res_set(["staged"], dict(path=C.rel(STAGE_DIR / "matching_results.tsv"), sha256=h,
                                   france_rows_changed=n_diff_fr, non_france_rows_changed=n_diff_nonfr))
        r.nums.update(sha256=h, rows=len(la) - 1, france_rows_changed=n_diff_fr, non_france_rows_changed=n_diff_nonfr)
        r.outs += [C.rel(STAGE_DIR / "matching_results.tsv"), C.rel(STAGE_DIR / "README.txt")]
        print("sha256", h, "france rows changed", n_diff_fr)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--name", default="v6")
    ap.add_argument("--readme", default=None)
    a = ap.parse_args(argv)
    if a.stage == "repro":
        stage_repro()
    elif a.stage == "frv6":
        stage_frv6(a.name)
    elif a.stage == "report":
        stage_report(a.name)
    elif a.stage == "stage":
        stage_stage(open(a.readme, encoding="utf-8").read())
    else:
        raise SystemExit(f"unknown stage {a.stage}")


if __name__ == "__main__":
    main()
