"""R1 evaluation helpers: fold0.report (full view + held-out {0,1}->{2,3}) plus the reverse held-out ({2,3}->{0,1}),
and a 3-tau variant (two-tau on the merged list + an extra-pair threshold tau3, all tuned on the tuning half)."""
import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import os
import sys
os.environ.setdefault("POLARS_MAX_THREADS", "8")
sys.path.insert(0, _TM_ROOT + "/ber_stage3")
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

import fold0  # noqa: E402

K = ["s1_id", "rec_id"]
_E = {}


def ents(sub=None):
    key = tuple(sub) if sub else None
    if key not in _E:
        _E[key] = fold0.load_ents(sub)
    return _E[key]


def truth():
    if "truth" not in _E:
        _E["truth"] = fold0.load_truth(ents())
    return _E["truth"]


def reverse(pairs):
    """tune on sub {2,3}, apply to sub {0,1}."""
    ea, eb = ents([2, 3]), ents([0, 1])
    ra = fold0.tune(pairs.join(ea.select("s1_id"), on="s1_id", how="semi"), ea, truth())
    fixed = {c: dict(tau1=ra["country"][c]["tau1"], tau2=ra["country"][c]["tau2"]) for c in fold0.MIX}
    rb = fold0.tune(pairs.join(eb.select("s1_id"), on="s1_id", how="semi"), eb, truth(), fixed)
    return dict(tuned23=ra["mix"], applied01=rb["mix"], taus=fixed)


def full(pairs, label):
    r = fold0.report(pairs.select("s1_id", "rec_id", pl.col("y").cast(pl.Int8), pl.col("p").cast(pl.Float64)), label)
    rv = reverse(pairs)
    print(f"[{label}] reverse: tuned23 {rv['tuned23']:.5f} applied01 {rv['applied01']:.5f}", flush=True)
    return dict(mix=r["mix"], applied23=r["heldout"]["applied_sub23"], applied01=rv["applied01"],
                taus={c: (r["country"][c]["tau1"], r["country"][c]["tau2"]) for c in fold0.MIX})


# ---------------------------------------------------------------- 3-tau: extras must also pass tau3 (tuned on the half)
def _score(pairs, e, tau1, tau2, tau3):
    x = pairs.filter((pl.col("is_ex") == 0) | (pl.col("p") >= tau3))
    f, _ = fold0.exact_score(x.select("s1_id", "rec_id", "p"), e, truth(), tau1, tau2)
    return f


def tune3(pairs, e, grid3):
    best = None
    for t3 in grid3:
        x = pairs.filter((pl.col("is_ex") == 0) | (pl.col("p") >= t3))
        bp = fold0.best_policies(fold0.grid_f(fold0.entity_arrays(x, e)))
        if best is None or bp["f_two_grid"] > best[0]:
            best = (bp["f_two_grid"], bp["tau1"], bp["tau2"], t3)
    return best


def heldout3(pairs, tune_sub, apply_sub, grid3=(0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99)):
    res = 0.0
    for c, w in fold0.MIX.items():
        ea = ents(tune_sub).filter(pl.col("country") == c)
        eb = ents(apply_sub).filter(pl.col("country") == c)
        pa = pairs.join(ea.select("s1_id"), on="s1_id", how="semi")
        pb = pairs.join(eb.select("s1_id"), on="s1_id", how="semi")
        _, t1, t2, t3 = tune3(pa, ea, grid3)
        res += w * _score(pb, eb, t1, t2, t3)
    return res


def pred_counts(pairs, taus):
    """predicted pairs under per-country two-tau: # extras predicted, # true among them."""
    out = []
    for c in fold0.MIX:
        e = ents().filter(pl.col("country") == c)
        x = pairs.join(e.select("s1_id"), on="s1_id", how="semi")
        pr = fold0.apply_policy(x.select("s1_id", "rec_id", "p"), *taus[c]).join(x.select(K + ["y", "is_ex"]), on=K)
        out.append(pr.with_columns(country=pl.lit(c)))
    pr = pl.concat(out)
    return pr.group_by("country", "is_ex").agg(n=pl.len(), true=pl.col("y").sum()).sort("country", "is_ex")


if __name__ == "__main__":
    vs = pl.read_parquet(_TM_ROOT + "/ber_stage3/data/op_ce2x_rc/val_scores.parquet",
                         columns=K + ["y", "p"])
    full(vs, "baseline op_ce2x_rc (R1 code path)")
