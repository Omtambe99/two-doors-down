"""R1 step 4: merge kept pairs (teammate p) + extra pairs (recovery rp) and evaluate on fold 0.
  python run_eval.py <variant> [col=rp] [thr list]
"""
import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import sys
import polars as pl
import evalx

K = ["s1_id", "rec_id"]
B = _TM_ROOT + "/ber_stage3/data/"
R1 = _TM_ROOT + "/recovery/B1/"  # B1: copy of R1 script, only this path changed


def main(variant, col="rp", thrs=(0.003,)):
    vs = pl.read_parquet(B + "op_ce2x_rc/val_scores.parquet", columns=K + ["y", "p"]).with_columns(is_ex=pl.lit(0, pl.Int8))
    ex = pl.read_parquet(R1 + f"rp_val_{variant}.parquet")
    base = evalx.full(vs, "baseline")
    rows = [("baseline", base, None, 0)]
    for th in thrs:
        e = ex.filter(pl.col("pp") >= th).select(K + ["y", pl.col(col).alias("p")]).with_columns(is_ex=pl.lit(1, pl.Int8))
        m = pl.concat([vs.select(K + ["y", "p", "is_ex"]), e.select(K + ["y", "p", "is_ex"])])
        lab = f"{variant}/{col} pp>={th} (+{e.height / 441372:.2f}/S1, {e['y'].sum()} true)"
        r = evalx.full(m, lab)
        h3a = evalx.heldout3(m, [0, 1], [2, 3])
        h3b = evalx.heldout3(m, [2, 3], [0, 1])
        print(f"[{lab}] 3-tau held-out: applied23 {h3a:.5f} applied01 {h3b:.5f}", flush=True)
        pc = evalx.pred_counts(m, r["taus"])
        print(pc, flush=True)
        rows.append((lab, r, (h3a, h3b), e.height))
    print("\nSUMMARY (delta vs baseline)")
    for lab, r, h3, n in rows:
        d = lambda k: r[k] - base[k]  # noqa: E731
        s = f"  {lab:60s} mix {r['mix']:.5f} ({d('mix'):+.5f}) applied23 {r['applied23']:.5f} ({d('applied23'):+.5f}) " \
            f"applied01 {r['applied01']:.5f} ({d('applied01'):+.5f})"
        if h3:
            s += f" | 3tau a23 {h3[0]:.5f} ({h3[0] - base['applied23']:+.5f}) a01 {h3[1]:.5f} ({h3[1] - base['applied01']:+.5f})"
        print(s, flush=True)


if __name__ == "__main__":
    v = sys.argv[1]
    col = sys.argv[2] if len(sys.argv) > 2 else "rp"
    thrs = [float(t) for t in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0.003]
    main(v, col, thrs)
