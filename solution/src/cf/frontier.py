"""cf step A2: threshold frontier of the cheap filter.  Survivors of a query = its top-1 by filter score (ties by
rec_id) + every kept pair with filter score >= theta[country].  Per theta and country: survivors per S1 (val, test),
recall of true pairs (val), share of the CURRENT final val predictions (t01full_ce2x + rc s0, t30 taus, one-owner vs
30%-thinned claimants = the official 0.991023 set) that survive, and the val score of the current predictions
restricted to survivors (drop-only, no retraining).

  python -m src.cf.frontier            -> eda_outputs/18_cf_results.json[frontier], data_cache/t01/cf/frontier.csv
"""
from __future__ import annotations

from src.cf import common as CC  # noqa: I001

import json  # noqa: E402

import polars as pl  # noqa: E402

from src.v1 import rc_features as RCF  # noqa: E402

K = CC.K
GRID = [0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.1]
CTRY = pl.when(pl.col("universe") == "IN").then(pl.lit("India")).otherwise(pl.lit("US"))


def orig_eval():
    """-> Evaluator (original oof claims), current val final scores X0, taus0, pred0."""
    import src.baseline_v0 as B0
    from src.split import truth_pairs
    E = B0.eval_ents()
    truth = truth_pairs(E.select("s1_id")).select(K)
    b = json.loads((CC.T01 / "v12full_v11res.json").read_text(encoding="utf-8"))["ops"]["t01full_ce2x"]["eval"]
    claim_taus = {"US": tuple(b["tau_US"]), "India": tuple(b["tau_India"])}
    oof = pl.read_parquet(CC.ORIG_D / "oof.parquet", columns=[*K, "universe", "country", "p"])
    ev = RCF.Evaluator(E, truth, oof, claim_taus)
    vp = pl.read_parquet(CC.ORIG_D / "valpred.parquet", columns=[*K, "y", "p"])
    X0 = RCF.final_scores(vp, pl.read_parquet(CC.ORIG_RC / "s2rcpred_val_s0_t30.parquet", columns=[*K, "y", "p2"]))
    g = json.loads((CC.T01 / "gate.json").read_text(encoding="utf-8"))
    taus0 = {c: tuple(v) for c, v in g["taus"].items()}
    return ev, X0, taus0, claim_taus, E, truth


def survivors(fs: pl.DataFrame, theta: dict) -> pl.DataFrame:
    """fs: s1_id, rec_id, country, fs -> survivor keys (+ columns)."""
    x = fs.sort(["s1_id", "fs", "rec_id"], descending=[False, True, False]).with_columns(
        _rk=pl.int_range(pl.len()).over("s1_id"))
    th = pl.lit(None, pl.Float64)
    for c, t in theta.items():
        th = pl.when(pl.col("country") == c).then(pl.lit(float(t))).otherwise(th)
    return x.filter((pl.col("_rk") == 0) | (pl.col("fs") >= th)).drop("_rk")


def main():
    ev, X0, taus0, claim_taus, E, truth = orig_eval()
    base = ev.fixed(X0, taus0, 0.3)
    CC.log(f"frontier: repro official val t30 = {base['mix']:.6f} (US {base['US']:.6f}, India {base['India']:.6f}); "
           f"gate.json 0.991023")
    pred0 = ev.decide(X0, taus0, 0.3).select(K)
    fsv = pl.read_parquet(CC.CF / "fs_val.parquet").with_columns(country=CTRY)
    tests = {}
    for c in ("US", "India"):
        p = CC.CF / f"fs_test_{c}.parquet"
        if p.exists():
            tests[c] = pl.read_parquet(p).with_columns(country=pl.lit(c))
    nS1v = {c: fsv.filter(pl.col("country") == c)["s1_id"].n_unique() for c in ("US", "India")}
    p0c = pred0.join(fsv.select(*K, "country"), on=K, how="left")
    assert p0c["country"].null_count() == 0
    rows = []
    for t in GRID:
        s = survivors(fsv, {"US": t, "India": t})
        kept_pred = pred0.join(s.select(K), on=K, how="semi")
        sc = ev.score(kept_pred)
        for c in ("US", "India"):
            sc_c = s.filter(pl.col("country") == c)
            fc = fsv.filter(pl.col("country") == c)
            p0 = p0c.filter(pl.col("country") == c)
            r = dict(theta=t, country=c, val_cps=sc_c.height / nS1v[c], val_cps_before=fc.height / nS1v[c],
                     recall=float(sc_c["y"].sum() / fc["y"].sum()),
                     pred_kept=p0.join(sc_c.select(K), on=K, how="semi").height / p0.height,
                     pred_lost=p0.join(sc_c.select(K), on=K, how="anti").height,
                     true_lost=int(fc["y"].sum() - sc_c["y"].sum()),
                     dropF=sc[c] - base[c])
            if c in tests:
                st = survivors(tests[c], {c: t})
                r["test_cps"] = st.height / tests[c]["s1_id"].n_unique()
                r["test_cps_before"] = tests[c].height / tests[c]["s1_id"].n_unique()
            rows.append(r)
        CC.say(f"theta {t}: " + " | ".join(f"{r['country']} val {r['val_cps']:.3f} test {r.get('test_cps', float('nan')):.3f} "
                                          f"kept {r['pred_kept']:.5f} lost {r['pred_lost']} dF {r['dropF']:+.6f}"
                                          for r in rows[-2:]))
    fr = pl.DataFrame(rows)
    fr.write_csv(CC.CF / "frontier.csv")
    pick = {}
    for lvl in (0.9995, 0.999, 0.998):
        pick[str(lvl)] = {}
        for c in ("US", "India"):
            ok = fr.filter((pl.col("country") == c) & (pl.col("pred_kept") >= lvl)).sort("theta", descending=True)
            pick[str(lvl)][c] = ok.row(0, named=True) if ok.height else None
    CC.res_set(["frontier"], dict(repro_val_t30=base, rows=rows, pick=pick))
    for lvl, d in pick.items():
        CC.log(f"frontier pick >= {lvl}: " + "; ".join(
            f"{c} theta {v['theta']} val {v['val_cps']:.3f} test {v.get('test_cps', float('nan')):.3f} kept "
            f"{v['pred_kept']:.5f} recall {v['recall']:.5f} dropF {v['dropF']:+.6f}" for c, v in d.items() if v))


if __name__ == "__main__":
    main()
