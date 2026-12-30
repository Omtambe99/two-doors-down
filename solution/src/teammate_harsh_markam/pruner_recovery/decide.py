"""B1 final: merge teammate p (kept pairs) + recovery rp (filtered extras), two-tau (teammate taus) + one-owner per
country (ties: smallest s1_id), write rc_rec/matching_results.tsv + candidate_pairs.tsv; val-vs-test comparisons.
  python decide.py
"""
import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import hashlib
import os
import sys
os.environ.setdefault("POLARS_MAX_THREADS", "8")
sys.path.insert(0, _TM_ROOT + "/ber_stage3")
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import fold0  # noqa: E402

B1 = _TM_ROOT + "/recovery/B1/"
D = _TM_ROOT + "/ber_stage3/data/"
OUT = _TM_ROOT + "/ber_stage3/work/subs/rc_rec/"
F24 = os.environ.get("TM_FILE24", "artifacts/teammate/24_FCX_RC_FRV4/matching_results.tsv")
K = ["s1_id", "rec_id"]
TAUS = {"US": (0.54, 0.78), "India": (0.48, 0.75)}
NS1V = {"US": 264732, "India": 176640}


def two_tau(s, t1, t2):
    x = s.sort(["s1_id", "p", "rec_id"], descending=[False, True, False]).with_columns(rk=pl.int_range(pl.len()).over("s1_id"))
    gate = x.filter((pl.col("rk") == 0) & (pl.col("p") >= t1)).select("s1_id")
    return x.join(gate, on="s1_id", how="semi").filter((pl.col("rk") == 0) | (pl.col("p") >= t2)).select(K)


def one_owner(pred, s, ties="min_s1"):
    x = pred.join(s.select(K + ["p"]), on=K, how="left")
    assert x["p"].null_count() == 0
    x = x.filter(pl.col("p") == pl.col("p").max().over("rec_id"))
    if ties == "min_s1":
        x = x.sort(["rec_id", "s1_id"]).unique(subset="rec_id", keep="first", maintain_order=True)
    return x.select(K)


def decide(s, c, ties="min_s1"):
    return one_owner(two_tau(s, *TAUS[c]), s, ties)


def q(x, nm):
    v = x.drop_nulls().to_numpy().astype(np.float64)
    if len(v) == 0:
        return f"{nm}: n=0"
    qs = np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
    return f"{nm}: n={len(v):,} mean {v.mean():.4f} q10/25/50/75/90/99 " + "/".join(f"{t:.4f}" for t in qs)


def main():
    # ------------------------------------------------------------------ validation (fold 0), teammate taus unchanged
    vs = pl.read_parquet(D + "op_ce2x_rc/val_scores.parquet", columns=K + ["country", "y", "p"])
    exv = pl.read_parquet(B1 + "rp_val_ce_cv_f005_rn.parquet")
    exv_all = pl.read_parquet(B1 + "extras_val.parquet", columns=K + ["country", "pp", "n_union", "n_ex", "n_kept", "pp_top1",
                                                                         "pp_top2", "pp_usum", "pp_kmin"])
    rn_all = pl.read_parquet(B1 + "rp_val_noce.parquet").select(K + [pl.col("rp").alias("rn")])
    exv_all = exv_all.join(rn_all, on=K, how="left")
    cev = pl.read_parquet(B1 + "ce_val.parquet")
    exv = exv.join(cev, on=K, how="left")
    ents = fold0.load_ents()
    truth = fold0.load_truth(ents)
    print("=== VAL (fold 0), teammate taus, two-tau + one-owner (min s1 ties)")
    val_rates = {}
    for c in ("US", "India"):
        b = vs.filter(pl.col("country") == c).select(K + ["p"])
        e = exv.filter(pl.col("country") == c).select(K + [pl.col("rp").alias("p")])
        m = pl.concat([b, e])
        ec = ents.filter(pl.col("country") == c)
        res = {}
        for nm, s in (("base", b), ("merged", m)):
            pr = decide(s, c)
            pe = fold0.per_entity_f05(pr, truth, ec.select("s1_id")).join(ec.select("s1_id", "sub"), on="s1_id")
            res[nm] = (pe["f"].mean(), pe.filter(pl.col("sub").is_in([2, 3]))["f"].mean(),
                       pe.filter(pl.col("sub").is_in([0, 1]))["f"].mean(), pr)
        pr = res["merged"][3]
        pex = pr.join(e, on=K, how="semi").join(exv.select(K + ["y"]), on=K)
        n = NS1V[c]
        val_rates[c] = dict(all=exv_all.filter(pl.col("country") == c).height / n, scored=e.height / n, pred=pex.height / n,
                            pred_true=int(pex["y"].sum()), pred_n=pex.height)
        print(f"  {c}: full {res['base'][0]:.5f} -> {res['merged'][0]:.5f} ({res['merged'][0]-res['base'][0]:+.5f}) | "
              f"sub23 {res['base'][1]:.5f} -> {res['merged'][1]:.5f} ({res['merged'][1]-res['base'][1]:+.5f}) | "
              f"sub01 {res['base'][2]:.5f} -> {res['merged'][2]:.5f} ({res['merged'][2]-res['base'][2]:+.5f})")
        print(f"      extras all {val_rates[c]['all']:.3f}/S1, scored (rn>=0.05) {val_rates[c]['scored']:.4f}/S1, "
              f"predicted {pex.height:,} ({pex.height / n:.5f}/S1; true {int(pex['y'].sum()):,}, false {pex.height - int(pex['y'].sum()):,})")
        val_rates[c]["res"] = {k: v[:3] for k, v in res.items()}
    mix = lambda nm, i: sum(fold0.MIX[c] * val_rates[c]["res"][nm][i] for c in fold0.MIX)  # noqa: E731
    for i, lab in enumerate(("full", "sub23 (applied23 half)", "sub01 (applied01 half)")):
        print(f"  MIX {lab}: {mix('base', i):.5f} -> {mix('merged', i):.5f} ({mix('merged', i) - mix('base', i):+.5f})")

    # ------------------------------------------------------------------ test
    print("=== TEST")
    raw = open(F24, "rb").read()
    assert b"\r" not in raw
    lines = raw.split(b"\n")
    assert lines[-1] == b""
    lines = lines[:-1]
    hdr, body = lines[0], lines[1:]
    s1_order = [ln.split(b"\t", 1)[0].decode() for ln in body]
    cty = dict(pl.read_parquet(D + "s1_country.parquet").iter_rows())
    f24 = {s: ln for s, ln in zip(s1_order, body)}

    def fmt(s1, recs):
        return (s1 + "\t" + ",".join(sorted(recs))).encode()

    new_rows, stats = {}, {}
    cand_add = {}
    for c in ("US", "India"):
        b = pl.read_parquet(D + f"op_ce2x_rc/pred_test_{c}.parquet", columns=K + ["p"])
        rt = pl.read_parquet(B1 + f"rp_test_{c}.parquet")
        e = rt.select(K + [pl.col("rp").alias("p")])
        assert e.join(b, on=K, how="semi").height == 0
        m = pl.concat([b, e])
        s1c = [s for s in s1_order if cty[s] == c]
        for ties in ("all", "min_s1"):
            pb = decide(b, c, ties)
            g = dict(pb.group_by("s1_id").agg(pl.col("rec_id")).iter_rows())
            mism = sum(fmt(s, g.get(s, [])) != f24[s] for s in s1c)
            print(f"  {c} baseline reproduction of file 24 (one-owner ties={ties}): {len(s1c):,} rows, mismatches {mism}")
        pb = decide(b, c)
        pm = decide(m, c)
        tt = two_tau(m, *TAUS[c])
        g = dict(pm.group_by("s1_id").agg(pl.col("rec_id")).iter_rows())
        for s in s1c:
            new_rows[s] = fmt(s, g.get(s, []))
        changed = sum(new_rows[s] != f24[s] for s in s1c)
        pex = pm.join(e, on=K, how="semi")
        n = len(s1c)
        multi = pm.group_by("rec_id").len().filter(pl.col("len") > 1).height
        lost = pb.join(pm, on=K, how="anti").height
        stats[c] = dict(n=n, changed=changed, pred=pm.height, pred_base=pb.height, pex=pex.height, lost=lost, multi=multi,
                        scored=e.height, all=pl.scan_parquet(B1 + f"extras_all_test_{c}.parquet").select(pl.len()).collect().item(),
                        oo_drop=tt.height - pm.height)
        print(f"  {c}: S1 {n:,} | extras all {stats[c]['all']:,} ({stats[c]['all']/n:.3f}/S1) | scored (rn>=0.05) {e.height:,} "
              f"({e.height/n:.4f}/S1) | predicted extras {pex.height:,} ({pex.height/n:.5f}/S1) | predicted pairs {pb.height:,} -> "
              f"{pm.height:,} | base predictions dropped {lost} | rows changed vs file 24 {changed:,} | multi-owner records {multi} "
              f"| one-owner dropped {tt.height - pm.height}")
        print(f"      val per-S1: extras all {val_rates[c]['all']:.3f}, scored {val_rates[c]['scored']:.4f}, predicted {val_rates[c]['pred']:.5f}"
              f" | test/val ratio scored {e.height/n/val_rates[c]['scored']:.2f}, predicted {pex.height/n/val_rates[c]['pred']:.2f}")
        cand_add[c] = e.select(K)
        # distributions
        xa = pl.read_parquet(B1 + f"extras_all_test_{c}.parquet", columns=K + ["pp", "rn", "n_union", "n_ex", "n_kept", "pp_top1",
                                                                             "pp_top2", "pp_usum", "pp_kmin"])
        va = exv_all.filter(pl.col("country") == c)
        vf = exv.filter(pl.col("country") == c).with_columns(ce=(pl.col("ce1") + pl.col("ce2")) / 2)
        tf = rt.with_columns(ce=(pl.col("ce1") + pl.col("ce2")) / 2)
        print(f"   -- {c} distributions: val vs test")
        for col in ("pp", "rn", "n_union", "n_ex", "n_kept", "pp_top1", "pp_top2", "pp_usum", "pp_kmin"):
            print("     all extras  VAL  " + q(va[col], col))
            print("     all extras  TEST " + q(xa[col], col))
        for col in ("pp", "rn", "ce", "rp"):
            print("     scored      VAL  " + q(vf[col], col))
            print("     scored      TEST " + q(tf[col], col))
        for th in (0.5, 0.75, 0.9):
            print(f"     rp>={th}: val {(vf['rp'] >= th).sum() / NS1V[c]:.5f}/S1  test {(tf['rp'] >= th).sum() / n:.5f}/S1")
    fr = [s for s in s1_order if cty[s] == "France"]
    for s in fr:
        new_rows[s] = f24[s]
    assert len(new_rows) == len(s1_order)
    os.makedirs(OUT, exist_ok=True)
    out = b"\n".join([hdr] + [new_rows[s] for s in s1_order]) + b"\n"
    with open(OUT + "matching_results.tsv", "wb") as f:
        f.write(out)
    ch_fr = sum(new_rows[s] != f24[s] for s in fr)
    print(f"  France rows {len(fr):,}, changed {ch_fr}")
    # ------------------------------------------------------------------ candidates
    craw = open(D + "candidate_pairs.tsv", "rb").read()
    assert b"\r" not in craw
    cl = craw.split(b"\n")
    assert cl[-1] == b""
    cl = cl[:-1]
    add = pl.concat(list(cand_add.values())).group_by("s1_id").agg(pl.col("rec_id"))
    add = dict(add.iter_rows())
    outc = [cl[0]]
    n_added = n_rows_ch = 0
    unsorted = 0
    for ln in cl[1:]:
        s1, rest = ln.decode().split("\t", 1)
        ids = rest.split(",") if rest else []
        if ids != sorted(ids):
            unsorted += 1
        if s1 in add:
            st = set(ids)
            new = [r for r in add[s1] if r not in st]
            assert len(new) == len(add[s1])
            n_added += len(new)
            n_rows_ch += 1
            outc.append((s1 + "\t" + ",".join(sorted(st | set(new)))).encode())
        else:
            outc.append(ln)
    print(f"  candidates: rows {len(cl)-1:,}, original rows with unsorted ids {unsorted}, rows extended {n_rows_ch:,}, pairs added {n_added:,}")
    with open(OUT + "candidate_pairs.tsv", "wb") as f:
        f.write(b"\n".join(outc) + b"\n")
    # subset check: every predicted id in the new candidate row
    cmap = {ln.split(b"\t", 1)[0]: set(ln.split(b"\t", 1)[1].split(b",")) for ln in outc[1:]}
    bad = 0
    for s in s1_order:
        rest = new_rows[s].split(b"\t", 1)[1]
        for r in (rest.split(b",") if rest else []):
            bad += r not in cmap[s.encode()]
    print("  predicted pairs not in new candidate file:", bad)
    for nm in ("matching_results.tsv", "candidate_pairs.tsv"):
        print(f"  sha256 {nm}: {hashlib.sha256(open(OUT + nm, 'rb').read()).hexdigest()}")
    print("  sha256 file 24:", hashlib.sha256(raw).hexdigest())
    tot = sum(v["pred"] for v in stats.values())
    print(f"  total US+India predicted pairs {tot:,} (file 24: {sum(v['pred_base'] for v in stats.values()):,})")


if __name__ == "__main__":
    main()
