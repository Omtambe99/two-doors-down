"""France v2, steps 5-6: France-only variants on B0, their label-free profile, and staging.

  python -m src.france.v2_variant frv2  [--name v2]     # FRV2 = B0 with France from the v2 model (taus_v2.json:
                                                        # syn-tuned or pooled), one-owner -> data_cache/fr/v2/sub/FRV2
  python -m src.france.v2_variant frv2r                 # FRV2R = B0 France minus the RULE: non-top-1 extension at the
                                                        # S1's exact house number + street whose name keys differ by
                                                        # one substituted token with sub1_sim < 50 (7_NS's rule,
                                                        # re-implemented with src/france/v2_feat) -> sub/FRV2R;
                                                        # pair difference vs upload_queue/7_NS
  python -m src.france.v2_variant report                # pairs removed / added vs B0, B1, NS; profile; removed pairs
                                                        # by pattern and band; 06d label-free checks; expected dF
  python -m src.france.v2_variant stage                 # upload_queue/8_FRV2/ (matching_results.tsv + README.txt),
                                                        # sha256, independent non-France byte check
make_variant (src/france/make_variant.py) is called in-process with its one-line log re-pointed to
eda_outputs/08_france_v2.log; base = upload_queue/1_B0/matching_results.tsv; candidates = output_v11/candidate_pairs.tsv.
"""
from __future__ import annotations

from src.france import v2_common as VC  # noqa: I001
from src.france import v2_feat as VF  # noqa: E402
from src.france import make_variant as MV  # noqa: E402

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402

import polars as pl  # noqa: E402

MV.LOG = VC.LOG
ROOT = VC.ROOT
BASE = ROOT / "upload_queue" / "1_B0" / "matching_results.tsv"
CANDS = ROOT / "output_v11" / "candidate_pairs.tsv"
SUB = VC.V2 / "sub"
P11 = VC.SP.REAL_P / "op_t03" / "pred_test_France.parquet"
B1_TSV = ROOT / "data_cache" / "fr" / "ovh" / "sub" / "B1" / "matching_results.tsv"
NS_TSV = ROOT / "upload_queue" / "7_NS" / "matching_results.tsv"
TEST_ROWS = VC.BC.BW / "test_France_rows.parquet"
K = ["s1_id", "rec_id"]
N_FR = 259_452


def france_s1() -> pl.DataFrame:
    return pl.read_parquet(VC.CACHE / "test_s1.parquet", columns=["entity_id", "country"]).filter(
        pl.col("country") == "France").select("entity_id")


def france_pairs_of(tsv) -> pl.DataFrame:
    """France (s1_id, rec_id) predictions of a submission file."""
    t = pl.read_csv(tsv, separator="\t", schema_overrides={"source1_entity_id": pl.String,
                                                          "matched_entity_ids": pl.String})
    t = t.join(france_s1(), left_on="source1_entity_id", right_on="entity_id", how="semi")
    return (t.filter(pl.col("matched_entity_ids").fill_null("") != "")
            .with_columns(pl.col("matched_entity_ids").str.split(",")).explode("matched_entity_ids")
            .select(pl.col("source1_entity_id").alias("s1_id"), pl.col("matched_entity_ids").alias("rec_id")))


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run_mv(out, args: list[str], label: str) -> dict:
    rc = MV.main(["--base", str(BASE), "--out-dir", str(out), "--candidates", str(CANDS), "--label", label] + args)
    if rc != 0:
        raise SystemExit(f"make_variant failed (rc {rc}) for {out}")
    return json.loads((out / "manifest.json").read_text(encoding="utf-8"))


def stage_frv2(name: str):
    taus = json.loads((VC.V2 / f"taus_{name}.json").read_text(encoding="utf-8"))
    out = SUB / "FRV2"
    with VC.Run(f"FRV2: France-only variant on B0 from the v2 model scores (tau {taus['tau1']}/{taus['tau2']}, "
                f"{taus['choice']}-tuned) + one-owner; make_variant checks + official validator") as r:
        m = run_mv(out, ["--scores", str(VC.V2 / f"pred_test_France_{name}.parquet"), "--score-col", "p",
                         "--tau1", str(taus["tau1"]), "--tau2", str(taus["tau2"]), "--one-owner"],
                   f"France v2 model ({name}), taus {taus['choice']}-tuned {taus['tau1']}/{taus['tau2']}, one-owner")
        d, c = m["diff_vs_base"], m["country_profile"]
        r.nums.update(pairs_removed=d["pairs_removed"], pairs_added=d["pairs_added"],
                      rows_changed=d["country_rows_changed"], validator=m["validator"],
                      preds_per_s1=c["preds_per_s1"], share_empty=c["share_empty"], share_ge6=c["share_ge6"],
                      sha256=m["output_sha256"][:16])
        r.outs.append(VC.rel(out / "matching_results.tsv"))


def rule_drop_list() -> pl.DataFrame:
    """B0 France pairs that the rule rejects: not the S1's v1.1 top-1, same house number + street, one substituted
    token with sub1_sim < 50."""
    b0 = france_pairs_of(BASE)
    sc = pl.read_parquet(P11, columns=K + ["p", "hn", "street_eq"])
    x = (b0.join(sc, on=K, how="left").sort(["s1_id", "p", "rec_id"], descending=[False, True, False])
         .with_columns(rk=pl.int_range(pl.len()).over("s1_id")))
    x = VF.attach(x, "test")
    return x.filter((pl.col("rk") > 0) & (pl.col("hn") == 1) & (pl.col("street_eq") == 1) &
                    (pl.col(VC.FEAT) >= 0) & (pl.col(VC.FEAT) < 50)), b0


def stage_frv2r():
    out = SUB / "FRV2R"
    with VC.Run("FRV2R: B0 France minus the rule 'non-top-1 same-address extension with one substituted token and "
                "sub1_sim < 50' (7_NS's rule via v2_feat) + one-owner; pair difference vs upload_queue/7_NS") as r:
        drop, b0 = rule_drop_list()
        dp, bp = VC.V2 / "drop_frv2r.parquet", VC.V2 / "B0_france_pairs.parquet"
        drop.select(K).write_parquet(dp)
        b0.write_parquet(bp)
        m = run_mv(out, ["--france-pairs", str(bp), "--drop-pairs", str(dp), "--scores", str(P11), "--score-col", "p",
                         "--one-owner"], "France v2 rule variant FRV2R (7_NS rule re-implemented with v2_feat)")
        ns = france_pairs_of(NS_TSV)
        fr = france_pairs_of(out / "matching_results.tsv")
        only_ns, only_fr = ns.join(fr, on=K, how="anti"), fr.join(ns, on=K, how="anti")
        cmp = dict(drop_pairs=drop.height, drop_s1=drop["s1_id"].n_unique(), frv2r_pairs=fr.height,
                   ns_pairs=ns.height, only_in_ns=only_ns.height, only_in_frv2r=only_fr.height)
        old = VC.SCRATCH.parent / "fr" / "drop_ns_unrelated.parquet"
        if old.exists():
            o = pl.read_parquet(old)
            cmp["ns_droplist_pairs"] = o.height
            cmp["droplist_only_ns"] = o.join(drop.select(K), on=K, how="anti").height
            cmp["droplist_only_frv2r"] = drop.select(K).join(o, on=K, how="anti").height
        if only_ns.height or only_fr.height:
            ex = pl.concat([only_ns.with_columns(side=pl.lit("NS")), only_fr.with_columns(side=pl.lit("FRV2R"))])
            ex = VF.attach(ex, "test").join(pl.read_parquet(P11, columns=K + ["p"]), on=K, how="left")
            ex.write_parquet(VC.V2 / "frv2r_vs_ns_diff.parquet")
            cmp["diff_examples"] = ex.head(10).to_dicts()
        VC.res_set(["variants", "FRV2R"], {"manifest": m["diff_vs_base"], "profile": m["country_profile"],
                                           "vs_NS": cmp, "validator": m["validator"], "sha256": m["output_sha256"]})
        d, c = m["diff_vs_base"], m["country_profile"]
        r.nums.update(pairs_removed=d["pairs_removed"], pairs_added=d["pairs_added"], validator=m["validator"],
                      preds_per_s1=c["preds_per_s1"], share_empty=c["share_empty"], share_ge6=c["share_ge6"],
                      **{k: v for k, v in cmp.items() if k != "diff_examples"})
        r.outs.append(VC.rel(out / "matching_results.tsv"))


# ---------------------------------------------------------------------------------------------------------------------
def f05(P: float, R: float) -> float:
    return 0.0 if P == 0 or R == 0 else 1.25 * P * R / (0.25 * P + R)


def removal_effect(removed: pl.DataFrame, base: pl.DataFrame, x_false: pl.Series | None = None) -> dict:
    """Per-S1 F0.5 model (the S1's other predictions assumed correct): dF_France if the removed pairs are all false /
    all true, break-even, and at a per-pair false share x_false (column 'xf' in removed) when given."""
    per = (removed.group_by("s1_id").agg(m=pl.len(), xf=pl.col("xf").mean() if "xf" in removed.columns else pl.lit(None))
           .join(base.group_by("s1_id").len("k"), on="s1_id", how="left"))
    g = b = ex = 0.0
    for m, xf, kk in zip(per["m"].to_list(), per["xf"].to_list(), per["k"].to_list()):
        gain = 1.0 - (f05((kk - m) / kk, 1.0) if kk > m else 0.0)
        loss = (f05(1.0, (kk - m) / kk) if kk > m else 0.0) - 1.0
        g += gain
        b += loss
        if xf is not None:
            ex += xf * gain + (1 - xf) * loss
    g, b, ex = g / N_FR, b / N_FR, ex / N_FR
    out = dict(pairs=removed.height, s1=per.height, dF_all_false=round(g, 4), dF_all_true=round(b, 4),
               breakeven_false=round(-b / (g - b), 3) if g != b else None,
               dF_at_50=round(0.5 * g + 0.5 * b, 4), dF_at_70=round(0.7 * g + 0.3 * b, 4),
               dF_at_90=round(0.9 * g + 0.1 * b, 4))
    if "xf" in removed.columns:
        out["dF_at_band_estimate"] = round(ex, 4)
        out["mean_false_share_assumed"] = round(float(removed["xf"].mean()), 3)
    return out


def addition_effect(added: pl.DataFrame, base: pl.DataFrame) -> dict:
    per = added.group_by("s1_id").len("a").join(base.group_by("s1_id").len("k"), on="s1_id", how="left").fill_null(0)
    g = b = 0.0
    for a, kk in zip(per["a"].to_list(), per["k"].to_list()):
        g += 1.0 - (f05(1.0, kk / (kk + a)) if kk > 0 else 0.0)          # all true: recall was kk/(kk+a)
        b += (f05(kk / (kk + a), 1.0) if kk > 0 else 0.0) - 1.0          # all false: precision drops
    g, b = g / N_FR, b / N_FR
    return dict(pairs=added.height, s1=per.height, dF_all_true=round(g, 4), dF_all_false=round(b, 4),
                breakeven_true=round(-b / (g - b), 3) if g != b else None)


def pattern(df: pl.DataFrame) -> pl.DataFrame:
    """Exclusive pattern of a France pair: co-located one-sub by band / co-located other / same name other address /
    +K / record address empty / other (test_France_rows features + sub1_sim)."""
    d = pl.read_parquet(TEST_ROWS, columns=K + ["hn", "street_eq", "x_nkey_eq", "hn_dK", "r_addr_empty"])
    x = VF.attach(df.join(d, on=K, how="left"), "test")
    co = (pl.col("hn") == 1) & (pl.col("street_eq") == 1) & (pl.col("x_nkey_eq") == 0)
    return x.with_columns(
        pattern=pl.when(co & (pl.col(VC.FEAT) >= 80)).then(pl.lit("co-located one-sub typo-like (>=80)"))
        .when(co & (pl.col(VC.FEAT) >= 50)).then(pl.lit("co-located one-sub related (50-80)"))
        .when(co & (pl.col(VC.FEAT) >= 0)).then(pl.lit("co-located one-sub unrelated (<50)"))
        .when(co).then(pl.lit("co-located, name differs otherwise"))
        .when((pl.col("x_nkey_eq") == 1) & ((pl.col("hn") != 1) | (pl.col("street_eq") != 1)))
        .then(pl.lit("same name key, different address"))
        .when(pl.col("hn_dK") == 1).then(pl.lit("+K house-number offset"))
        .when(pl.col("r_addr_empty") == 1).then(pl.lit("record address empty"))
        .otherwise(pl.lit("other")),
        xf=pl.when(co & (pl.col(VC.FEAT) >= 80)).then(0.01).when(co & (pl.col(VC.FEAT) >= 50)).then(0.20)
        .when(co & (pl.col(VC.FEAT) >= 0)).then(0.81).otherwise(0.50))


def profile(pairs: pl.DataFrame) -> dict:
    per = pairs.group_by("s1_id").len("k")
    d = pl.read_parquet(TEST_ROWS, columns=K + ["hn", "street_eq", "x_nkey_eq", "hn_dK"])
    x = pairs.join(d, on=K, how="left")
    return dict(pairs=pairs.height, preds_per_s1=round(pairs.height / N_FR, 4),
                share_empty=round(1 - per.height / N_FR, 4), share_ge6=round(per.filter(pl.col("k") >= 6).height / N_FR, 4),
                plusK_same_name_same_street_per1000=round(1000 * x.filter((pl.col("hn_dK") == 1) & (pl.col("x_nkey_eq") == 1)
                                                                          & (pl.col("street_eq") == 1)).height / N_FR, 3),
                plusK_any_per1000=round(1000 * x.filter(pl.col("hn_dK") == 1).height / N_FR, 3))


def decoy_suffix_pairs(pairs: pl.DataFrame) -> int:
    """Predicted pairs whose record name key carries a France decoy suffix token that the S1 name key lacks."""
    q, r = VF.name_keys("test")
    x = pairs.join(q, on="s1_id", how="left").join(r, on="rec_id", how="left")
    n = 0
    for a, b in zip(x["_qk"].to_list(), x["_rk"].to_list()):
        sa, sb = set((a or "").split()), set((b or "").split())
        if (sb - sa) & VC.DECOY_SUFFIX:
            n += 1
    return n


def stage_report():
    with VC.Run("v2 report: FRV2 / FRV2R vs B0, B1, NS (pairs removed / added, overlaps), France profile, removed "
                "pairs by pattern and band, 06d label-free checks, expected dF (per-S1 model)") as r:
        sets = {"B0": france_pairs_of(BASE), "B1": france_pairs_of(B1_TSV), "NS": france_pairs_of(NS_TSV),
                "FRV2": france_pairs_of(SUB / "FRV2" / "matching_results.tsv"),
                "FRV2R": france_pairs_of(SUB / "FRV2R" / "matching_results.tsv")}
        res: dict = {"profile": {k: profile(v) for k, v in sets.items()}}
        for k in ("B1", "NS", "FRV2", "FRV2R"):
            res["profile"][k]["decoy_suffix_record_pairs"] = decoy_suffix_pairs(sets[k])
        res["profile"]["B0"]["decoy_suffix_record_pairs"] = decoy_suffix_pairs(sets["B0"])
        b0 = sets["B0"]
        rel = {}
        for a in ("FRV2", "FRV2R"):
            A = sets[a]
            for b in ("B0", "B1", "NS"):
                B = sets[b]
                rel[f"{a}_vs_{b}"] = dict(removed=B.join(A, on=K, how="anti").height, added=A.join(B, on=K, how="anti").height,
                                          common=A.join(B, on=K, how="semi").height)
            rem_b0 = b0.join(A, on=K, how="anti")
            for b in ("B1", "NS"):
                rem_b = b0.join(sets[b], on=K, how="anti")
                rel[f"{a}_removed_shared_with_{b}_removed"] = rem_b0.join(rem_b, on=K, how="semi").height
        res["relations"] = rel
        # removed / added pairs of FRV2 by pattern + expected dF
        A = sets["FRV2"]
        rem = pattern(b0.join(A, on=K, how="anti"))
        add = pattern(A.join(b0, on=K, how="anti"))
        res["FRV2_removed_by_pattern"] = {p: int(c) for p, c in rem.group_by("pattern").len().sort("len", descending=True).iter_rows()}
        res["FRV2_added_by_pattern"] = {p: int(c) for p, c in add.group_by("pattern").len().sort("len", descending=True).iter_rows()}
        res["FRV2_removed_top1_share"] = None
        sc11 = pl.read_parquet(P11, columns=K + ["p"])
        rk = (b0.join(sc11, on=K, how="left").sort(["s1_id", "p", "rec_id"], descending=[False, True, False])
              .with_columns(rk=pl.int_range(pl.len()).over("s1_id")).select(*K, "rk"))
        res["FRV2_removed_top1_share"] = round(float(rem.join(rk, on=K, how="left")["rk"].eq(0).mean()), 4)
        res["FRV2_removed_effect"] = removal_effect(rem, b0)
        res["FRV2_removed_effect_one_sub_only"] = removal_effect(rem.filter(pl.col("pattern").str.starts_with("co-located one-sub")), b0)
        res["FRV2_added_effect"] = addition_effect(add, b0)
        # the same for FRV2R and (reference) B1, NS
        for nm in ("FRV2R", "B1", "NS"):
            X = sets[nm]
            rm = pattern(b0.join(X, on=K, how="anti"))
            res[f"{nm}_removed_by_pattern"] = {p: int(c) for p, c in rm.group_by("pattern").len().sort("len", descending=True).iter_rows()}
            res[f"{nm}_removed_effect"] = removal_effect(rm, b0)
            ad = X.join(b0, on=K, how="anti")
            res[f"{nm}_added_effect"] = addition_effect(ad, b0) if ad.height else None
        # v2 kept unrelated one-sub extensions (what the model keeps that the rule drops)
        kept_unrel = pattern(A).filter(pl.col("pattern") == "co-located one-sub unrelated (<50)")
        res["FRV2_kept_unrelated_one_sub"] = kept_unrel.height
        res["FRV2_kept_unrelated_one_sub_top1"] = int(kept_unrel.join(
            A.join(pl.read_parquet(VC.V2 / "pred_test_France_v2.parquet", columns=K + ["p"]), on=K, how="left")
            .sort(["s1_id", "p", "rec_id"], descending=[False, True, False]).with_columns(rk=pl.int_range(pl.len()).over("s1_id"))
            .filter(pl.col("rk") == 0).select(K), on=K, how="semi").height)
        (VC.V2 / "report_numbers.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        VC.res_set(["report"], res)
        r.nums.update(FRV2_removed=rel["FRV2_vs_B0"]["removed"], FRV2_added=rel["FRV2_vs_B0"]["added"],
                      FRV2_vs_B1_removed=rel["FRV2_vs_B1"]["removed"], FRV2_vs_B1_added=rel["FRV2_vs_B1"]["added"],
                      FRV2_vs_NS_common=rel["FRV2_vs_NS"]["common"],
                      dF_band=res["FRV2_removed_effect"]["dF_at_band_estimate"],
                      plusK=res["profile"]["FRV2"]["plusK_same_name_same_street_per1000"])
        r.outs.append(VC.rel(VC.V2 / "report_numbers.json"))
        print(json.dumps(res, indent=1))


def stage_stage(readme: str):
    src = SUB / "FRV2" / "matching_results.tsv"
    dst_dir = ROOT / "upload_queue" / "8_FRV2"
    dst_dir.mkdir(parents=True, exist_ok=True)
    with VC.Run("stage upload_queue/8_FRV2: copy FRV2 matching_results.tsv + README.txt; sha256; independent "
                "non-France byte check vs upload_queue/1_B0; validator.out copied") as r:
        shutil.copyfile(src, dst_dir / "matching_results.tsv")
        shutil.copyfile(SUB / "FRV2" / "validator.out", dst_dir / "validator.out")
        h = sha256(dst_dir / "matching_results.tsv")
        assert h == sha256(src)
        fr = set(france_s1()["entity_id"].to_list())
        with open(BASE, encoding="utf-8", newline="") as a, open(dst_dir / "matching_results.tsv", encoding="utf-8",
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
        assert n_diff_nonfr == 0, "non-France rows differ from B0"
        (dst_dir / "README.txt").write_text(readme.replace("{SHA}", h), encoding="utf-8")
        r.nums.update(sha256=h, rows=len(la) - 1, france_rows_changed=n_diff_fr, non_france_rows_changed=n_diff_nonfr)
        r.outs += [VC.rel(dst_dir / "matching_results.tsv"), VC.rel(dst_dir / "README.txt")]
        print("sha256", h, "france rows changed", n_diff_fr)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--name", default="v2")
    ap.add_argument("--readme", default=None)
    a = ap.parse_args(argv)
    if a.stage == "frv2":
        stage_frv2(a.name)
    elif a.stage == "frv2r":
        stage_frv2r()
    elif a.stage == "report":
        stage_report()
    elif a.stage == "stage":
        stage_stage(open(a.readme, encoding="utf-8").read())
    else:
        raise SystemExit(f"unknown stage {a.stage}")


if __name__ == "__main__":
    main()
