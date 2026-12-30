"""BM_A step 3: merge reverse-blocking proposals (score rbp) into the baseline val table; same taus; one-owner within
universe.  Reports full / held-out A / held-out B vs baseline, per country, added pairs, singleton FPs, cands/S1.
  python rb_merge.py <tag> [cuts=0.3,0.5,...]  (cut = min rbp for a proposal to enter the candidate set; 'tau' = country tau1)
"""
import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import os, sys
os.environ.setdefault("POLARS_MAX_THREADS", "8")
sys.path.insert(0, _TM_ROOT + "/bmiss/BM_A")
import polars as pl
import bm_eval as E

O = os.environ.get("RB_OUT", _TM_ROOT + "/bmiss/BM_A/")
K = E.K
NS1 = {"US": 264732, "India": 176640}


def main(tag, cuts):
    base = E.baseline()
    e, truth = E.ents()
    b = E.evaluate(base, "baseline")
    pb = E.predict(base.join(e.select("s1_id"), on="s1_id", how="semi"), E.TAUS)
    rb = pl.read_parquet(O + f"rbp_val_{tag}.parquet")
    assert rb.join(base, on=K, how="semi").height == 0
    tdict = dict(e.select("s1_id", "t").iter_rows())
    rows = []
    for cut in cuts:
        if cut == "tau":
            x = pl.concat([rb.filter((pl.col("country") == c) & (pl.col("rbp") >= E.TAUS[c][0])) for c in E.MIX])
        else:
            x = rb.filter(pl.col("rbp") >= float(cut))
        m = pl.concat([base.select(K + ["universe", "country", "p"]),
                       x.select(K + ["universe", "country", pl.col("rbp").alias("p")])])
        r = E.evaluate(m, f"{tag} cut {cut}", verbose=False)
        pm = E.predict(m.join(e.select("s1_id"), on="s1_id", how="semi"), E.TAUS)
        add = pm.join(x.select(K), on=K, how="semi").join(truth.with_columns(yy=pl.lit(1)), on=K, how="left") \
            .with_columns(pl.col("yy").fill_null(0)).join(e.select("s1_id", "t"), on="s1_id")
        lost = pb.join(pm, on=K, how="anti").join(truth.with_columns(yy=pl.lit(1)), on=K, how="left").with_columns(pl.col("yy").fill_null(0))
        nc = {c: x.filter(pl.col("country") == c).height for c in E.MIX}
        print(f"[{tag} cut {cut}] cands +{x.height:,} ({x.height / sum(NS1.values()):.4f}/S1; US {nc['US']/NS1['US']:.4f} IN {nc['India']/NS1['India']:.4f}) "
              f"true in cands {x['y'].sum():,}", flush=True)
        print(f"   full {r['full']:.6f} ({r['full']-b['full']:+.6f}) US {r['full_c']['US']-b['full_c']['US']:+.6f} IN {r['full_c']['India']-b['full_c']['India']:+.6f}"
              f" | heldA {r['A']:.6f} ({r['A']-b['A']:+.6f}; US {r['A_c']['US']-b['A_c']['US']:+.6f} IN {r['A_c']['India']-b['A_c']['India']:+.6f}; taus {r['taus_A']})"
              f" | heldB {r['B']:.6f} ({r['B']-b['B']:+.6f}; US {r['B_c']['US']-b['B_c']['US']:+.6f} IN {r['B_c']['India']-b['B_c']['India']:+.6f}; taus {r['taus_B']})", flush=True)
        for c in E.MIX:
            a = add.filter(pl.col("s1_id").is_in(e.filter(pl.col("country") == c)["s1_id"].implode()))
            lc = lost.filter(pl.col("s1_id").is_in(e.filter(pl.col("country") == c)["s1_id"].implode()))
            print(f"   {c}: predicted proposals {a.height:,} (true {a['yy'].sum():,}, false {a.height - a['yy'].sum():,}, singleton-FP {a.filter(pl.col('t') == 0).height:,})"
                  f" | baseline predictions displaced {lc.height:,} (true {lc['yy'].sum():,})", flush=True)
        rows.append(dict(cut=cut, cands=x.height, cps=x.height / sum(NS1.values()), full=r["full"] - b["full"], A=r["A"] - b["A"], B=r["B"] - b["B"]))
    print(pl.DataFrame(rows))


if __name__ == "__main__":
    tag = sys.argv[1]
    cuts = sys.argv[2].split(",") if len(sys.argv) > 2 else ["0.3", "0.5", "tau", "0.7", "0.8"]
    main(tag, cuts)
