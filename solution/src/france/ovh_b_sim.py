"""France overhaul B: which model's calibration is consistent with the leaderboard, and what a France variant would
score under each (evidence a + d).

Each model (v1.1, b1) gets a calibration table from the REAL val fold 0 (pooled US + India): P(true | final-score bin,
top-1 vs extension).  Hypothesis H_m = "France pairs are true with model m's val-calibrated probability of their
m-score" (H_v11 = E1-style calibration transfer).  Under each hypothesis, R label draws (independent Bernoulli per
candidate pair + Poisson misses outside the kept set at val's rate) give the France F0.5 of any France prediction set
(exact per-entity formula of src/scorer.py) and F - s (s = singleton share), which P1 measured on the leaderboard:
F_France - s = 0.887 +- 0.007 (WORKLOG section 3; d = LB(B0) - LB(P1) = 0.133).
Validation first: on val, the simulated F of each model's own val predictions vs the exact scorer.

  python -m src.france.ovh_b_sim              (hypotheses H_v11 / H_b1 / tuned 06c-style families)
  python -m src.france.ovh_b_sim breakeven    (removal-set scan H_R(x))
Writes eda_outputs/07_france_overhaul/b_sim.csv; one line in b_retrain.log.
"""
from __future__ import annotations

from src.france import ovh_b_common as BC  # noqa: I001

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

import src.baseline_v0 as B0  # noqa: E402
import src.baseline_v1 as V  # noqa: E402
import src.baseline_v11 as V11  # noqa: E402
from src.split import truth_pairs  # noqa: E402

EDGES = np.array([0, 0.001, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85,
                  0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999, 1.0001])
R = 8
P1_F_MINUS_S = 0.887
MODELS = {"v11": {"val": None, "test": BC.BW / "pred_test_France_v11.parquet", "tau_val": {"US": (0.58, 0.75),
                                                                                        "India": (0.49, 0.73)}},
          "b1": {"val": BC.BW / "model_b1" / "realval_scores.parquet", "test": BC.BW / "pred_test_France_b1.parquet",
                 "tau_val": {"US": (0.53, 0.76), "India": (0.45, 0.73)}},
          "b2": {"val": BC.BW / "model_b2" / "realval_scores.parquet", "test": BC.BW / "pred_test_France_b2.parquet",
                 "tau_val": {"US": (0.56, 0.77), "India": (0.47, 0.74)}}}


def ranked(df: pl.DataFrame) -> pl.DataFrame:
    return df.sort(["s1_id", "p", "rec_id"], descending=[False, True, False]).with_columns(
        top1=(pl.int_range(pl.len()).over("s1_id") == 0))


def bin_idx(p: np.ndarray) -> np.ndarray:
    return np.clip(np.searchsorted(EDGES, p, side="right") - 1, 0, len(EDGES) - 2)


def calib_table(val: pl.DataFrame) -> np.ndarray:
    """q[top1, bin] = P(y = 1 | bin, top1) on val (pooled)."""
    x = ranked(val)
    b = bin_idx(x["p"].to_numpy())
    t1 = x["top1"].to_numpy().astype(np.int64)
    y = x["y"].to_numpy().astype(np.float64)
    nb = len(EDGES) - 1
    num = np.bincount(t1 * nb + b, weights=y, minlength=2 * nb).reshape(2, nb)
    den = np.bincount(t1 * nb + b, minlength=2 * nb).reshape(2, nb)
    q = np.where(den > 0, num / np.maximum(den, 1), 0.0)
    return q


def one_owner(pred: pl.DataFrame, sc: pl.DataFrame) -> pl.DataFrame:
    x = pred.join(sc.select("s1_id", "rec_id", "p"), on=["s1_id", "rec_id"], how="left")
    return x.sort(["rec_id", "p", "s1_id"], descending=[False, True, False]).unique("rec_id", keep="first").select(
        "s1_id", "rec_id")


def simulate(pairs: pl.DataFrame, q: np.ndarray, predsets: dict, miss_rate: float, seed: int = 0) -> dict:
    """pairs: s1_id, rec_id, qprob (every candidate of every entity).  Returns name -> (mean F, mean F - s, s)."""
    ents = pairs.select("s1_id").unique().sort("s1_id").with_row_index("e")
    x = pairs.join(ents, on="s1_id", how="left")
    e = x["e"].to_numpy().astype(np.int64)
    n = ents.height
    masks = {}
    for name, ps in predsets.items():
        m = x.join(ps.with_columns(_m=pl.lit(True)), on=["s1_id", "rec_id"], how="left")["_m"].fill_null(False)
        masks[name] = m.to_numpy()
    rng = np.random.default_rng(seed)
    acc = {k: [] for k in predsets}
    for _ in range(R):
        y = rng.random(len(e)) < q
        t = np.bincount(e, weights=y, minlength=n) + rng.poisson(miss_rate, n)
        s = float((t == 0).mean())
        for name, m in masks.items():
            k = np.bincount(e, weights=(y & m), minlength=n)
            p = np.bincount(e, weights=m, minlength=n)
            f = np.where(t == 0, (p == 0).astype(float), np.where(k == 0, 0.0, 5 * k / np.maximum(t + 4 * p, 1e-9)))
            acc[name].append((float(f.mean()), float(f.mean()) - s, s))
    return {k: tuple(np.mean(np.array(v), axis=0)) for k, v in acc.items()}


def main():
    with BC.Run("France hypothesis simulation: val-calibrated label draws under H_v11 / H_b1 (R=8), France F0.5 and "
                "F - s of B0 / B1 / P3 / empty France; P1 check F - s = 0.887; val self-check") as r:
        e = V.val_ents()
        truth = truth_pairs(e.select("s1_id"))
        vals = {"v11": V11.op_scores("t03").join(e.select("s1_id"), on="s1_id", how="semi"),
                **{m: pl.read_parquet(MODELS[m]["val"]).join(e.select("s1_id"), on="s1_id", how="semi")
                   for m in ("b1", "b2")}}
        kept_true = vals["v11"].filter(pl.col("y") == 1).height
        miss = (truth.height - kept_true) / e.height
        r.nums["val_miss_per_s1"] = miss
        tabs = {m: calib_table(v) for m, v in vals.items()}
        rows = []
        # --- val self-check: simulated vs exact F of each model's own val predictions, per country ---------------
        for m, v in vals.items():
            if m == "b2":
                continue
            for c in ("US", "India"):
                ec = e.filter(pl.col("country") == c)
                vc = ranked(v.join(ec.select("s1_id"), on="s1_id", how="semi"))
                tau = MODELS[m]["tau_val"][c]
                pred = B0.apply_policy(vc, *tau)
                f_exact, _ = B0.exact_score(vc, ec, truth, *tau)
                qv = tabs[m][vc["top1"].to_numpy().astype(int), bin_idx(vc["p"].to_numpy())]
                sim = simulate(vc.select("s1_id", "rec_id"), qv, {"own": pred}, miss)
                rows.append(dict(kind="val_selfcheck", hypothesis=f"H_{m}", set=f"{m} val {c} {tau}", f=sim["own"][0],
                                 f_minus_s=sim["own"][1], s=sim["own"][2], exact=f_exact))
                r.nums[f"selfcheck_{m}_{c}"] = f"sim {sim['own'][0]:.4f} exact {f_exact:.4f}"
                # cross-check: the same predictions under the OTHER model's calibration (its own val scores)
                o = "b1" if m == "v11" else "v11"
                vo = ranked(vals[o].join(ec.select("s1_id"), on="s1_id", how="semi"))
                qo = tabs[o][vo["top1"].to_numpy().astype(int), bin_idx(vo["p"].to_numpy())]
                simx = simulate(vo.select("s1_id", "rec_id"), qo, {"own": pred}, miss)
                rows.append(dict(kind="val_crosscheck", hypothesis=f"H_{o}", set=f"{m} val {c} {tau}",
                                 f=simx["own"][0], f_minus_s=simx["own"][1], s=simx["own"][2], exact=f_exact))
                r.nums[f"crosscheck_{m}_preds_under_H_{o}_{c}"] = f"sim {simx['own'][0]:.4f} exact {f_exact:.4f}"
        # --- France --------------------------------------------------------------------------------------------------
        fr = {m: ranked(pl.read_parquet(MODELS[m]["test"], columns=["s1_id", "rec_id", "p"])) for m in MODELS}
        base = fr["v11"]
        predsets = {
            "B0 (v1.1 0.49/0.74 + one-owner)": one_owner(B0.apply_policy(fr["v11"], 0.49, 0.74), fr["v11"]),
            "B1 (b1 pooled 0.45/0.73 + one-owner)": one_owner(B0.apply_policy(fr["b1"], 0.45, 0.73), fr["b1"]),
            "B1s (b1 synval 0.51/0.72 + one-owner)": one_owner(B0.apply_policy(fr["b1"], 0.51, 0.72), fr["b1"]),
            "B2 (b2 pooled 0.47/0.75 + one-owner; ablation)": one_owner(B0.apply_policy(fr["b2"], 0.47, 0.75),
                                                                        fr["b2"]),
            "France empty (P1)": base.head(0).select("s1_id", "rec_id"),
        }
        p3 = BC.SP.ROOT / "data_cache" / "fr" / "fc" / "drop_address_only_v11.parquet"
        if p3.exists():
            d = pl.read_parquet(p3).select("s1_id", "rec_id")
            predsets["P3 (v1.1 0.49/0.99 - address-only + one-owner)"] = one_owner(
                B0.apply_policy(fr["v11"], 0.49, 0.99).join(d, on=["s1_id", "rec_id"], how="anti"), fr["v11"])
        for h in ("v11", "b1", "b2"):
            x = fr[h]
            qf = tabs[h][x["top1"].to_numpy().astype(int), bin_idx(x["p"].to_numpy())]
            x = x.select("s1_id", "rec_id")
            if h != "v11":   # same candidate set, same row order as the v1.1 frame for common random numbers
                x = base.select("s1_id", "rec_id").join(
                    x.with_columns(q=pl.Series(qf)), on=["s1_id", "rec_id"], how="left")
                qf = x["q"].to_numpy()
                x = x.select("s1_id", "rec_id")
            sim = simulate(x, qf, predsets, miss)
            for name, (f, fms, s) in sim.items():
                rows.append(dict(kind="france", hypothesis=f"H_{h}", set=name, f=f, f_minus_s=fms, s=s, exact=None))
            r.nums[f"H_{h}_B0_F"] = sim["B0 (v1.1 0.49/0.74 + one-owner)"][0]
            r.nums[f"H_{h}_B0_F_minus_s"] = sim["B0 (v1.1 0.49/0.74 + one-owner)"][1]
            r.nums[f"H_{h}_dF_B1_vs_B0"] = (sim["B1 (b1 pooled 0.45/0.73 + one-owner)"][0]
                                            - sim["B0 (v1.1 0.49/0.74 + one-owner)"][0])
        # --- tuned hypotheses (06c style): v1.1's calibration with ONE class of France pairs made less often true,
        # strength theta bisected so that the simulated F(B0) - s equals P1's 0.887 ---------------------------------
        dg = pl.read_parquet(BC.BW / "test_France_rows.parquet", columns=["s1_id", "rec_id", "hn", "street_eq",
                                                                         "x_nkey_eq", "x_name_tset"])
        xb = base.join(dg, on=["s1_id", "rec_id"], how="left", maintain_order="left")
        q0 = tabs["v11"][xb["top1"].to_numpy().astype(int), bin_idx(xb["p"].to_numpy())]
        ext = ~xb["top1"].to_numpy()
        pv = xb["p"].to_numpy()
        same_addr = ((xb["hn"].fill_null(0) == 1) & (xb["street_eq"].fill_null(0) == 1)
                     & (xb["x_nkey_eq"].fill_null(0) == 0)).to_numpy()
        addr_only = same_addr & (xb["x_name_tset"].fill_null(100) < 60).to_numpy()
        classes = {
            "H1_mid (extensions scored [0.75, 0.99) less often true)": ext & (pv >= 0.75) & (pv < 0.99),
            "H2c (address-only extensions >= 0.75: same hn+street, name key differs, name tset < 60)":
                ext & (pv >= 0.75) & addr_only,
            "H_coloc (same hn+street, name key differs, extensions >= 0.49; the class B1 mostly removes)":
                ext & (pv >= 0.49) & same_addr,
            "H1_all (every extension >= 0.49 less often true)": ext & (pv >= 0.49),
        }
        xs = xb.select("s1_id", "rec_id")
        b0n = "B0 (v1.1 0.49/0.74 + one-owner)"
        global R
        for hname, cls in classes.items():
            lo, hi = 0.0, 1.0
            R, r_keep = 4, R
            for _ in range(14):
                th = (lo + hi) / 2
                sim = simulate(xs, np.where(cls, q0 * (1 - th), q0), {b0n: predsets[b0n]}, miss)
                if sim[b0n][1] > P1_F_MINUS_S:
                    lo = th
                else:
                    hi = th
            R = r_keep
            th = (lo + hi) / 2
            sim = simulate(xs, np.where(cls, q0 * (1 - th), q0), predsets, miss)
            reach = sim[b0n][1]
            for name, (f, fms, s) in sim.items():
                rows.append(dict(kind="france_tuned", hypothesis=f"{hname} theta={th:.3f} (class pairs "
                                 f"{int(cls.sum())}; B0 F-s {reach:.4f})", set=name, f=f, f_minus_s=fms, s=s,
                                 exact=None))
            r.nums[f"{hname.split(' ')[0]}_theta"] = round(th, 3)
            r.nums[f"{hname.split(' ')[0]}_dF_B1"] = sim["B1 (b1 pooled 0.45/0.73 + one-owner)"][0] - sim[b0n][0]
            if any(k.startswith("P3") for k in sim):
                p3n = [k for k in sim if k.startswith("P3")][0]
                r.nums[f"{hname.split(' ')[0]}_dF_P3"] = sim[p3n][0] - sim[b0n][0]
        for name, ps in predsets.items():
            rows.append(dict(kind="france_size", hypothesis="-", set=name, f=float(ps.height), f_minus_s=None, s=None,
                             exact=None))
        t = pl.DataFrame(rows, strict=False)
        path = BC.OUTD / "b_sim.csv"
        t.write_csv(path)
        r.outs.append(BC.rel(path))
        BC.res_set(["sim"], t.to_dicts())
        print(t)


if __name__ == "__main__" and len(__import__("sys").argv) == 1:
    main()


def breakeven():
    """Removal-set hypothesis H_R(x): the France pairs that B1 removes from B0 are true with probability x (all other
    candidates keep v1.1's val calibration).  For x on a grid: France F of B0 / B1 / P3 and B0's F - s (P1 = 0.887)."""
    with BC.Run("France removal-set scan H_R(x): pairs B1 removes from B0 true with prob x, rest v1.1-calibrated; "
                "F of B0 / B1 / P3, break-even x, x consistent with P1 (B0 F - s = 0.887)") as r:
        e = V.val_ents()
        truth = truth_pairs(e.select("s1_id"))
        vv = V11.op_scores("t03").join(e.select("s1_id"), on="s1_id", how="semi")
        miss = (truth.height - vv.filter(pl.col("y") == 1).height) / e.height
        tab = calib_table(vv)
        fr = {m: ranked(pl.read_parquet(MODELS[m]["test"], columns=["s1_id", "rec_id", "p"])) for m in MODELS}
        base = fr["v11"]
        k = ["s1_id", "rec_id"]
        b0 = one_owner(B0.apply_policy(fr["v11"], 0.49, 0.74), fr["v11"])
        b1 = one_owner(B0.apply_policy(fr["b1"], 0.45, 0.73), fr["b1"])
        d = pl.read_parquet(BC.SP.ROOT / "data_cache" / "fr" / "fc" / "drop_address_only_v11.parquet").select(k)
        p3 = one_owner(B0.apply_policy(fr["v11"], 0.49, 0.99).join(d, on=k, how="anti"), fr["v11"])
        rem = b0.join(b1, on=k, how="anti").with_columns(_r=pl.lit(True))
        q0 = tab[base["top1"].to_numpy().astype(int), bin_idx(base["p"].to_numpy())]
        inr = base.select(k).join(rem, on=k, how="left", maintain_order="left")["_r"].fill_null(False).to_numpy()
        r.nums.update(removed=int(inr.sum()), mean_q_v11_removed=float(q0[inr].mean()))
        rows = []
        sets = {"B0": b0, "B1": b1, "P3": p3}
        for x in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            sim = simulate(base.select(k), np.where(inr, x, q0), sets, miss)
            rows.append(dict(x=x, F_B0=sim["B0"][0], F_B1=sim["B1"][0], F_P3=sim["P3"][0], B0_F_minus_s=sim["B0"][1],
                             dF_B1=sim["B1"][0] - sim["B0"][0], dF_P3=sim["P3"][0] - sim["B0"][0]))
        t = pl.DataFrame(rows)
        path = BC.OUTD / "b_sim_removal_scan.csv"
        t.write_csv(path)
        r.outs.append(BC.rel(path))
        BC.res_set(["sim_removal_scan"], t.to_dicts())
        print(t)


if __name__ == "__main__" and len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "breakeven":
    breakeven()
