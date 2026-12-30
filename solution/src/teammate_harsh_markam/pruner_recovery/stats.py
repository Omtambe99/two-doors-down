"""R1: detail numbers for one recovery variant: per-country held-out, fixed-baseline-tau view, S1s changed,
recovered true / added false, candidate growth.   python stats.py <variant> <pp thr>"""
import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import sys
import polars as pl
import evalx
import fold0

K = ["s1_id", "rec_id"]
B = _TM_ROOT + "/ber_stage3/data/"
R1 = _TM_ROOT + "/recovery/B1/"  # B1: copy of R1 script, only this path changed
BASE_TAUS = {"US": (0.54, 0.78), "India": (0.48, 0.75)}
NS1 = 441372


def per_country_heldout(pairs, tune_sub, apply_sub):
    ea, eb = evalx.ents(tune_sub), evalx.ents(apply_sub)
    ra = fold0.tune(pairs.join(ea.select("s1_id"), on="s1_id", how="semi"), ea, evalx.truth())
    fixed = {c: dict(tau1=ra["country"][c]["tau1"], tau2=ra["country"][c]["tau2"]) for c in fold0.MIX}
    rb = fold0.tune(pairs.join(eb.select("s1_id"), on="s1_id", how="semi"), eb, evalx.truth(), fixed)
    return {c: (rb["country"][c]["f_two"], fixed[c]["tau1"], fixed[c]["tau2"]) for c in fold0.MIX}, rb["mix"]


def predict(pairs, taus):
    out = []
    for c in fold0.MIX:
        e = evalx.ents().filter(pl.col("country") == c)
        x = pairs.join(e.select("s1_id"), on="s1_id", how="semi")
        out.append(fold0.apply_policy(x.select("s1_id", "rec_id", "p"), *taus[c]))
    return pl.concat(out)


def main(variant, thr):
    vs = pl.read_parquet(B + "op_ce2x_rc/val_scores.parquet", columns=K + ["y", "p"]).with_columns(is_ex=pl.lit(0, pl.Int8))
    ex = pl.read_parquet(R1 + f"rp_val_{variant}.parquet").filter(pl.col("pp") >= thr)
    e = ex.select(K + ["y", pl.col("rp").alias("p")]).with_columns(is_ex=pl.lit(1, pl.Int8))
    m = pl.concat([vs.select(K + ["y", "p", "is_ex"]), e])
    for nm, pr in (("baseline", vs), ("merged", m)):
        for ts, ap in (([0, 1], [2, 3]), ([2, 3], [0, 1])):
            pc, mix = per_country_heldout(pr, ts, ap)
            print(f"{nm:9s} tune{ts} apply{ap}: mix {mix:.5f} | " +
                  "  ".join(f"{c} {v[0]:.5f} (tau {v[1]:.2f}/{v[2]:.2f})" for c, v in pc.items()), flush=True)
    # fixed baseline taus (no retuning at all) on the merged list
    ents, tr = evalx.ents(), evalx.truth()
    for nm, pr in (("baseline", vs), ("merged", m)):
        f = {}
        for c in fold0.MIX:
            ec = ents.filter(pl.col("country") == c)
            f[c], _ = fold0.exact_score(pr.join(ec.select("s1_id"), on="s1_id", how="semi").select("s1_id", "rec_id", "p"),
                                        ec, tr, *BASE_TAUS[c])
        print(f"{nm:9s} FIXED baseline taus (US .54/.78, IN .48/.75), full val: mix {sum(fold0.MIX[c] * f[c] for c in f):.5f} | "
              + "  ".join(f"{c} {f[c]:.5f}" for c in f), flush=True)
    # full-view retuned taus on merged: what changes vs the baseline prediction
    r = fold0.tune(m, ents, tr)
    taus = {c: (r["country"][c]["tau1"], r["country"][c]["tau2"]) for c in fold0.MIX}
    print("merged full-view taus", taus, flush=True)
    for lab, tt in (("retuned", taus), ("fixed", BASE_TAUS)):
        pb = predict(vs, BASE_TAUS)
        pm = predict(m, tt)
        fb = fold0.per_entity_f05(pb, tr, ents.select("s1_id")).select("s1_id", pl.col("f").alias("fb"))
        fm = fold0.per_entity_f05(pm, tr, ents.select("s1_id")).select("s1_id", pl.col("f").alias("fm"))
        d = fb.join(fm, on="s1_id").with_columns(dlt=pl.col("fm") - pl.col("fb"))
        pex = pm.join(e.select(K + ["y"]), on=K, how="inner")
        chg = pb.join(pm, on=K, how="anti").select("s1_id").vstack(pm.join(pb, on=K, how="anti").select("s1_id")).unique()
        print(f"[{lab} taus] predicted extras {pex.height:,}: true {pex['y'].sum():,}, false {pex.height - pex['y'].sum():,} | "
              f"S1s with changed prediction {chg.height:,} | F up {(d['dlt'] > 1e-12).sum():,} down {(d['dlt'] < -1e-12).sum():,} "
              f"| sum dF {d['dlt'].sum():.1f} -> +{d['dlt'].sum() / NS1:.5f} (unweighted mean)", flush=True)
        if lab == "retuned":
            lo = pm.join(e.select(K + ["p"]), on=K, how="inner")["p"].min()
            print(f"  lowest predicted extra rp {lo:.3f}; extras with rp >= it: {(e['p'] >= lo).sum():,} "
                  f"(+{(e['p'] >= lo).sum() / NS1:.4f}/S1) ; scored extras {e.height:,} (+{e.height / NS1:.2f}/S1)", flush=True)
            for c in fold0.MIX:
                ec = ents.filter(pl.col("country") == c).select("s1_id")
                n = ec.height
                print(f"  {c}: scored extras +{e.join(ec, on='s1_id', how='semi').height / n:.2f}/S1, "
                      f"predicted extras {pex.join(ec, on='s1_id', how='semi').height:,}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]))


def one_owner_check(variant, thr):
    """fixed baseline taus, then one-owner over the fold-0 S1 claims (a record kept only by its max-p S1), per country."""
    vs = pl.read_parquet(B + "op_ce2x_rc/val_scores.parquet", columns=K + ["y", "p"])
    ex = pl.read_parquet(R1 + f"rp_val_{variant}.parquet").filter(pl.col("pp") >= thr).select(K + ["y", pl.col("rp").alias("p")])
    m = pl.concat([vs, ex])
    ents, tr = evalx.ents(), evalx.truth()
    for nm, pr in (("baseline", vs), ("merged", m)):
        pred = predict(pr, BASE_TAUS)
        x = pred.join(pr.select(K + ["p"]), on=K)
        oo = x.filter(pl.col("p") == pl.col("p").max().over("rec_id")).select(K)
        res = {}
        for lab, pp_ in (("two_tau", pred), ("+one_owner", oo)):
            f = fold0.per_entity_f05(pp_, tr, ents.select("s1_id")).join(ents.select("s1_id", "country"), on="s1_id")
            res[lab] = sum(fold0.MIX[c] * f.filter(pl.col("country") == c)["f"].mean() for c in fold0.MIX)
        print(f"{nm:9s} fixed taus: two_tau {res['two_tau']:.5f}  +one_owner {res['+one_owner']:.5f}  "
              f"(records dropped by one-owner {pred.height - oo.height:,})", flush=True)


if __name__ == "__main__" and len(sys.argv) > 3:
    one_owner_check(sys.argv[1], float(sys.argv[2]))
