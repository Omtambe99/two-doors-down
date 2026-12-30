"""BM_B val merge: NEW baseline = teammate kept p + recovery extras (rn>=0.2) + BM_A reverse proposals (cef, rbp>=0.8);
add BM_B fuzzy-name proposals (rbp >= cut); same taus; one-owner within universe.  Reports full / held-out A / B vs the
new baseline AND vs the original baseline, per country, added pairs, singleton FPs, cands/S1, and per-sub deltas.
  python fz_merge.py <tag> [cuts=0.5,0.7,0.8,0.9]
"""
import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import os, sys
os.environ.setdefault("POLARS_MAX_THREADS", "8")
sys.path.insert(0, _TM_ROOT + "/bmiss/BM_B")
import numpy as np
import polars as pl
import bm_eval as E

O = os.environ.get("FZ_OUT", _TM_ROOT + "/bmiss/BM_B/fz/")
BMA = _TM_ROOT + "/bmiss/BM_A/v2/"
K = E.K
NS1 = {"US": 264732, "India": 176640}


def main(tag, cuts):
    base0 = E.baseline().select(K + ["universe", "country", "p"])
    a = pl.read_parquet(BMA + "rbp_val_cef.parquet").filter(pl.col("rbp") >= 0.8)
    base = pl.concat([base0, a.select(K + ["universe", "country", pl.col("rbp").alias("p")])])
    for spec in filter(None, os.environ.get("EXTRA_BASE", "").split(";")):   # extra proposal sets in the baseline: path|cut
        f_, c_ = spec.split("|")
        xb = pl.read_parquet(f_).filter(pl.col("rbp") >= float(c_))
        print(f"baseline += {f_} rbp>={c_}: {xb.height:,} pairs", flush=True)
        base = pl.concat([base, xb.select(K + ["universe", "country", pl.col("rbp").alias("p")])])
    e, truth = E.ents()
    b0 = E.evaluate(base0, "orig baseline")
    b = E.evaluate(base, "baseline + BM_A cef>=0.8 + EXTRA_BASE")
    fz = pl.read_parquet(O + f"rbp_val_{tag}.parquet")
    assert fz.join(base, on=K, how="semi").height == 0
    pb = E.predict(base.join(e.select("s1_id"), on="s1_id", how="semi"), E.TAUS)
    peb = E.per_s1(pb, e, truth)
    rows = []
    for cut in cuts:
        x = fz.filter(pl.col("rbp") >= float(cut))
        m = pl.concat([base, x.select(K + ["universe", "country", pl.col("rbp").alias("p")])])
        r = E.evaluate(m, f"{tag} cut {cut}", verbose=False)
        pm = E.predict(m.join(e.select("s1_id"), on="s1_id", how="semi"), E.TAUS)
        add = pm.join(x.select(K), on=K, how="semi").join(truth.with_columns(yy=pl.lit(1)), on=K, how="left") \
            .with_columns(pl.col("yy").fill_null(0)).join(e.select("s1_id", "t"), on="s1_id")
        lost = pb.join(pm, on=K, how="anti").join(truth.with_columns(yy=pl.lit(1)), on=K, how="left").with_columns(pl.col("yy").fill_null(0))
        nc = {c: x.filter(pl.col("country") == c).height for c in E.MIX}
        print(f"[{tag} cut {cut}] cands +{x.height:,} ({x.height / sum(NS1.values()):.4f}/S1; US {nc['US']/NS1['US']:.4f} IN {nc['India']/NS1['India']:.4f}) "
              f"true in cands {x['y'].sum():,}", flush=True)
        print(f"   vs BM_A-base: full {r['full']-b['full']:+.6f} (US {r['full_c']['US']-b['full_c']['US']:+.6f} IN {r['full_c']['India']-b['full_c']['India']:+.6f})"
              f" | heldA {r['A']-b['A']:+.6f} (US {r['A_c']['US']-b['A_c']['US']:+.6f} IN {r['A_c']['India']-b['A_c']['India']:+.6f})"
              f" | heldB {r['B']-b['B']:+.6f} (US {r['B_c']['US']-b['B_c']['US']:+.6f} IN {r['B_c']['India']-b['B_c']['India']:+.6f})", flush=True)
        print(f"   vs orig baseline: full {r['full']:.6f} ({r['full']-b0['full']:+.6f}) heldA {r['A']:.6f} ({r['A']-b0['A']:+.6f}) heldB {r['B']:.6f} ({r['B']-b0['B']:+.6f})", flush=True)
        for c in E.MIX:
            ac = add.filter(pl.col("s1_id").is_in(e.filter(pl.col("country") == c)["s1_id"].implode()))
            lc = lost.filter(pl.col("s1_id").is_in(e.filter(pl.col("country") == c)["s1_id"].implode()))
            print(f"   {c}: predicted proposals {ac.height:,} (true {ac['yy'].sum():,}, false {ac.height - ac['yy'].sum():,}, singleton-FP {ac.filter(pl.col('t') == 0).height:,})"
                  f" | displaced {lc.height:,} (true {lc['yy'].sum():,})", flush=True)
        pem = E.per_s1(pm, e, truth)
        d = peb.select("s1_id", "country", "sub", fb="f").join(pem.select("s1_id", fm="f"), on="s1_id").with_columns(df=pl.col("fm") - pl.col("fb"))
        g = d.group_by("country", "sub").agg(delta=pl.col("df").mean(), up=(pl.col("df") > 0).sum(), down=(pl.col("df") < 0).sum()).sort("country", "sub")
        print("   per sub:", "; ".join(f"{a_}/{s_}: {dl:+.6f} ({u_}+/{dn}-)" for a_, s_, dl, u_, dn in g.iter_rows()), flush=True)
        rng = np.random.default_rng(0)
        arr = {c: d.filter(pl.col("country") == c)["df"].to_numpy() for c in E.MIX}
        bs = [sum(E.MIX[c] * rng.choice(arr[c], len(arr[c])).mean() for c in E.MIX) for _ in range(300)]
        print(f"   bootstrap mix delta {np.mean(bs):+.6f} [{np.quantile(bs, 0.025):+.6f}, {np.quantile(bs, 0.975):+.6f}]", flush=True)
        rows.append(dict(cut=cut, cands=x.height, full=r["full"] - b["full"], A=r["A"] - b["A"], B=r["B"] - b["B"]))
    print(pl.DataFrame(rows))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2].split(",") if len(sys.argv) > 2 else ["0.5", "0.7", "0.8", "0.9"])
