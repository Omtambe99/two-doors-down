"""France overhaul B: label-free France checks (evidence a / c).

  python -m src.france.ovh_b_profile fidelity --tag FR_b1
      synthetic-France kept pairs (real v1.1 path) vs REAL France test kept pairs (A-adv sample of 50K S1,
      data_cache/fr/ovh/adv/kept_test_France.parquet): adversarial AUC on the 72 stage-1 features (all pairs and the
      ambiguous 0.05 <= p <= 0.95 subset, p = v1.1's final score on both sides), PSI / KS on the A-adv flagged
      features; v1.1 prediction profile on synthetic France (all S1) vs on real France.
      Controls from A-adv (a_adv_pair_features.md): US test vs US val 0.68, India 0.77, US pairs posing as synthetic
      France 0.998.
  python -m src.france.ovh_b_profile profile --preds name=path[:tau1:tau2] ...
      test-France prediction profile per score file (two-tau + one-owner): predictions / S1, empty share, S1 with a
      candidate p > 0.9, R1 pseudo-pair recovery, hard +K decoy acceptance (house offset in K, equal name key),
      multi-claims before one-owner, acronym predictions and their initials match, state / city agreement,
      extension pairs, pairs added / removed vs the first file.
Writes eda_outputs/07_france_overhaul/b_fidelity_<tag>.csv, b_profile.csv; one line per run in b_retrain.log.
"""
from __future__ import annotations

from src.france import ovh_b_common as BC  # noqa: I001

import argparse  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

import src.baseline_v0 as B0  # noqa: E402

TEST_ROWS = BC.BW / "test_France_rows.parquet"
DIAGC = ["hn_dK", "x_nkey_eq", "r_is_acr", "acr_match", "state", "city", "street_eq", "hn_d"]


def two_tau_one_owner(sc: pl.DataFrame, tau1: float, tau2: float, one_owner: bool = True) -> tuple[pl.DataFrame, int]:
    pred = B0.apply_policy(sc.select("s1_id", "rec_id", "p"), tau1, tau2)
    pred = pred.join(sc.select("s1_id", "rec_id", "p"), on=["s1_id", "rec_id"], how="left")
    multi = int(pred.group_by("rec_id").len().filter(pl.col("len") >= 2)["len"].sum())
    if one_owner:
        pred = pred.sort(["rec_id", "p", "s1_id"], descending=[False, True, False]).unique("rec_id", keep="first")
    return pred.select("s1_id", "rec_id", "p"), multi


def profile_one(sc: pl.DataFrame, tau: tuple, diag: pl.DataFrame, r1: pl.DataFrame, n_s1: int,
                ref: pl.DataFrame | None = None) -> dict:
    pred, multi = two_tau_one_owner(sc, *tau)
    d = pred.join(diag, on=["s1_id", "rec_id"], how="left")
    top = sc.group_by("s1_id").agg(pmax=pl.col("p").max())
    rk = sc.sort(["s1_id", "p"], descending=[False, True]).with_columns(rk=pl.int_range(pl.len()).over("s1_id"))
    ext = pred.join(rk.select("s1_id", "rec_id", "rk"), on=["s1_id", "rec_id"]).filter(pl.col("rk") >= 1).height
    out = dict(tau1=tau[0], tau2=tau[1], preds=pred.height, preds_per_s1=pred.height / n_s1,
               share_empty=1 - pred["s1_id"].n_unique() / n_s1,
               share_s1_p_gt_09=float((top["pmax"] > 0.9).sum() / n_s1),
               ext_per_s1=ext / n_s1,
               r1_recovered=float(r1.join(pred, on=["s1_id", "rec_id"], how="semi").height / r1.height),
               plusK_equal_name_per1000=1000 * d.filter((pl.col("hn_dK") == 1) & (pl.col("x_nkey_eq") == 1)).height
               / n_s1,
               plusK_any_per1000=1000 * d.filter(pl.col("hn_dK") == 1).height / n_s1,
               multi_claim_pairs_per1000=1000 * multi / n_s1,
               acr_share=float(d["r_is_acr"].fill_null(0).mean()),
               acr_match_rate=float(d.filter(pl.col("r_is_acr") == 1)["acr_match"].mean() or 0),
               state_agree=float(d["state"].mean()), city_agree=float(d["city"].mean()),
               street_eq=float(d["street_eq"].mean()),
               name_key_eq=float(d["x_nkey_eq"].mean()))
    if ref is not None:
        k = ["s1_id", "rec_id"]
        out["added_vs_ref"] = pred.join(ref, on=k, how="anti").height
        out["removed_vs_ref"] = ref.join(pred, on=k, how="anti").height
        out["s1_changed_vs_ref"] = pl.concat([pred.join(ref, on=k, how="anti").select("s1_id"),
                                              ref.join(pred, on=k, how="anti").select("s1_id")])["s1_id"].n_unique()
    return out, pred


def stage_profile(specs: list[str]):
    rows = pl.read_parquet(TEST_ROWS, columns=["s1_id", "rec_id"] + DIAGC)
    n_s1 = rows["s1_id"].n_unique()
    r1 = pl.read_parquet(BC.OVH / "noise_pairs_FR.parquet", columns=["s1_id", "rec_id", "r1"]).filter(
        pl.col("r1").cast(pl.Int8) == 1).select("s1_id", "rec_id").unique()
    with BC.Run(f"test France label-free profile of {len(specs)} score files (two-tau + one-owner)") as r:
        out, ref = [], None
        for spec in specs:
            name, rest = spec.split("=", 1)
            parts = rest.split(":")
            path = parts[0]
            tau = (float(parts[1]), float(parts[2])) if len(parts) == 3 else (0.49, 0.74)
            sc = pl.read_parquet(path, columns=["s1_id", "rec_id", "p"])
            o, pred = profile_one(sc, tau, rows, r1, n_s1, ref)
            if ref is None:
                ref = pred
            o = {"name": name, "file": path, **o}
            out.append(o)
            r.nums.update({f"{name}_preds_per_s1": o["preds_per_s1"], f"{name}_empty": o["share_empty"],
                           f"{name}_r1": o["r1_recovered"], f"{name}_plusKeq": o["plusK_equal_name_per1000"]})
            BC.res_set(["test_profile", name], o)
        t = pl.DataFrame(out)
        path = BC.OUTD / "b_profile.csv"
        if path.exists():
            old = pl.read_csv(path)
            t = pl.concat([old.filter(~pl.col("name").is_in(t["name"].implode())), t], how="diagonal_relaxed")
        t.write_csv(path)
        r.outs.append(BC.rel(path))


def stage_fidelity(tag: str, n_s1: int = 50_000):
    from src.france import ovh_adv_analyze as AA
    from src.france.ovh_adv_fidelity import FLAGGED, _deq
    d = BC.syn_dir(tag)
    with BC.Run(f"fidelity [{tag}]: synthetic-France kept pairs (real v1.1 path) vs REAL France test kept pairs "
                f"(A-adv 50K-S1 sample): adversarial AUC on 72 stage-1 features (all / ambiguous), PSI on flagged "
                f"features; v1.1 prediction profile synthetic vs real") as r:
        real = AA.load_kept("test_France")
        syn = pl.read_parquet(d / "rows.parquet")
        q = syn.select("s1_id").unique().sort("s1_id").sample(n=n_s1, seed=0)
        syn = syn.join(q, on="s1_id", how="semi")
        mir = pl.read_parquet(d / "mirror.parquet", columns=["s1_id", "rec_id", "p"])
        syn = _deq(syn.join(mir, on=["s1_id", "rec_id"], how="left"))
        rows = []
        for sub, f in (("all", pl.lit(True)), ("amb", (pl.col("p") >= 0.05) & (pl.col("p") <= 0.95)),
                       ("top1", None)):
            if sub == "top1":
                xs = syn.sort(["s1_id", "p"], descending=[False, True]).unique("s1_id", keep="first")
                xr = real.filter(pl.col("top1"))
            else:
                xs, xr = syn.filter(f), real.filter(f)
            auc, gains, na, nb = AA.adv_cv(xs, xr, AA.S1F)
            rows.append(dict(kind="adv_auc_s1", subset=sub, value=auc,
                             detail=", ".join(f"{g} {v:.2f}" for g, v in gains[:8]), n_syn=na, n_real=nb))
            r.nums[f"auc_{sub}"] = round(auc, 4)
            for feat in FLAGGED + ["x_name_ratio", "x_name_tset", "x_nkey_eq", "legal", "hn_d", "q_ncand"]:
                st = AA.psi_ks(xs[feat].cast(pl.Float64).fill_null(np.nan).to_numpy(),
                               xr[feat].cast(pl.Float64).fill_null(np.nan).to_numpy())
                rows.append(dict(kind="psi", subset=sub, value=st["psi"],
                                 detail=f"{feat}: ks {st['ks']:.3f}, median syn {st['med_a']:.4g} real "
                                        f"{st['med_b']:.4g}", n_syn=xs.height, n_real=xr.height))
        # v1.1 prediction profile: synthetic France (all S1, mirror) vs real France test (op_t03 predictions)
        import src.baseline_v11 as V11
        realp = pl.read_parquet(V11.op_dir("t03") / "pred_test_France.parquet", columns=["s1_id", "rec_id", "p"])
        mir_all = pl.read_parquet(d / "mirror.parquet", columns=["s1_id", "rec_id", "p"])
        for nm, sc in (("real_test_France", realp), ("synthetic_France", mir_all)):
            n = sc["s1_id"].n_unique()
            pred, multi = two_tau_one_owner(sc, 0.49, 0.74)
            top = sc.group_by("s1_id").agg(pmax=pl.col("p").max())
            amb = sc.filter((pl.col("p") >= 0.05) & (pl.col("p") <= 0.95)).height
            prof = dict(cands_per_s1=sc.height / n, preds_per_s1=pred.height / n,
                        share_empty=1 - pred["s1_id"].n_unique() / n,
                        share_s1_p_gt_09=float((top["pmax"] > 0.9).mean()),
                        amb_pairs_per_s1=amb / n, multi_claim_per1000=1000 * multi / n,
                        p_band_074_098_per1000=1000 * sc.filter((pl.col("p") >= 0.74) & (pl.col("p") < 0.98)).height
                        / n)
            for k, v in prof.items():
                rows.append(dict(kind=f"v11_profile_{nm}", subset="all", value=v, detail=k, n_syn=n, n_real=None))
                r.nums[f"{nm}:{k}"] = round(v, 4)
        t = pl.DataFrame(rows)
        path = BC.OUTD / f"b_fidelity_{tag}.csv"
        t.write_csv(path)
        r.outs.append(BC.rel(path))
        worst = t.filter((pl.col("kind") == "psi") & (pl.col("subset") == "all")).sort("value", descending=True).head(5)
        r.nums["worst_psi_all"] = "; ".join(f"{dd.split(':')[0]} {v:.3f}" for dd, v in zip(worst["detail"],
                                                                                          worst["value"]))
        BC.res_set(["fidelity", tag], t.to_dicts())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--tag", default="FR_b1")
    ap.add_argument("--preds", nargs="*", default=[])
    a = ap.parse_args(argv)
    if a.stage == "fidelity":
        stage_fidelity(a.tag)
    elif a.stage == "profile":
        stage_profile(a.preds)
    elif a.stage == "family":
        stage_family()




def _swap_class(a: list[str], b: list[str]) -> str:
    """Name-key token relation of S1 (a) vs record (b): 'equal', 'swap1' (exactly one content token replaced by a
    different word, not a typo: rapidfuzz ratio < 70), 'typo1' (one token replaced by a near-identical token),
    'drop_add' (>= 1 dropped and >= 1 added, not swap1/typo1), 'drop_only', 'add_only'."""
    from rapidfuzz import fuzz
    A, B = set(a or []), set(b or [])
    d, ad = A - B, B - A
    if not d and not ad:
        return "equal"
    if len(d) == 1 and len(ad) == 1:
        return "typo1" if fuzz.ratio(next(iter(d)), next(iter(ad))) >= 70 else "swap1"
    if d and ad:
        return "drop_add"
    return "drop_only" if d else "add_only"


def _classify(pairs: pl.DataFrame, n1: pl.DataFrame, np_: pl.DataFrame) -> pl.DataFrame:
    x = (pairs.join(n1.select(pl.col("entity_id").alias("s1_id"), a=pl.col("name_key")), on="s1_id", how="left")
         .join(np_.select(pl.col("entity_id").alias("rec_id"), b=pl.col("name_key")), on="rec_id", how="left"))
    cls = [_swap_class((a or "").split(), (b or "").split()) for a, b in zip(x["a"].to_list(), x["b"].to_list())]
    return x.with_columns(rel=pl.Series(cls))


def stage_family():
    """Label-free rate argument for the pair family B1 mostly removes: predicted EXTENSION pairs (not top-1) at the
    same house number and street whose name keys differ by exactly one content word replaced by another word
    ('swap1', not a typo).  Rate per 1,000 S1 on test France (B0; share removed by B1) vs US / India val (v1.1's own
    policy) with the val precision; bound on the France precision if France's true pairs produced swap1 pairs no
    more often (per S1) than US / India true pairs do (A-noise: France name noise is lower on every operation)."""
    import src.baseline_v1 as V
    import src.baseline_v11 as V11
    from src.france.ovh_b_sim import ranked, one_owner
    same = (pl.col("hn") == 1) & (pl.col("street_eq") == 1) & ~pl.col("top1")
    C = BC.SP.CACHE
    with BC.Run("family rates: predicted same-address extensions by name-key relation (swap1 / typo1 / drop_add / "
                "drop_only / add_only), test France B0 and B1 vs val US / India (v1.1 policy, precision from labels); "
                "France swap1 precision bound") as r:
        rows = []
        e = V.val_ents()
        vs = ranked(V11.op_scores("t03").join(e.select("s1_id"), on="s1_id", how="semi"))
        dg = V11.load_op_rows("t03", "val", ["hn", "street_eq"]).select("s1_id", "rec_id", "hn", "street_eq")
        n1 = pl.read_parquet(C / "v1" / "normx_train_s1.parquet", columns=["entity_id", "name_key"])
        npl = pl.concat([pl.read_parquet(C / "v1" / f"normx_train_{s}.parquet", columns=["entity_id", "name_key"])
                         for s in ("s2", "s3")])
        for c, tau in (("US", (0.58, 0.75)), ("India", (0.49, 0.73))):
            ec = e.filter(pl.col("country") == c)
            x = vs.join(ec.select("s1_id"), on="s1_id", how="semi")
            pred = B0.apply_policy(x, *tau).join(x, on=["s1_id", "rec_id"]).join(dg, on=["s1_id", "rec_id"],
                                                                                   how="left").filter(same)
            f = _classify(pred, n1, npl)
            for rel, g in f.group_by("rel"):
                rows.append(dict(set=f"val {c}", rel=rel[0], n_s1=ec.height, per1000=1000 * g.height / ec.height,
                                 precision=float(g["y"].mean()), true_per1000=1000 * float(g["y"].sum()) / ec.height,
                                 removed_by_B1=None))
        del n1, npl
        t1 = pl.read_parquet(C / "v1" / "normx_test_s1.parquet", columns=["entity_id", "name_key", "country"]).filter(
            pl.col("country") == "France")
        tp = pl.concat([pl.read_parquet(C / "v1" / f"normx_test_{s}.parquet", columns=["entity_id", "name_key",
                                                                                      "country"])
                        .filter(pl.col("country") == "France") for s in ("s2", "s3")])
        dt = pl.read_parquet(TEST_ROWS, columns=["s1_id", "rec_id", "hn", "street_eq"])
        n = dt["s1_id"].n_unique()
        sc0 = ranked(pl.read_parquet(BC.BW / "pred_test_France_v11.parquet", columns=["s1_id", "rec_id", "p"]))
        sc1 = ranked(pl.read_parquet(BC.BW / "pred_test_France_b1.parquet", columns=["s1_id", "rec_id", "p"]))
        b0 = one_owner(B0.apply_policy(sc0, 0.49, 0.74), sc0).join(sc0, on=["s1_id", "rec_id"]).join(
            dt, on=["s1_id", "rec_id"], how="left").filter(same)
        b1 = one_owner(B0.apply_policy(sc1, 0.45, 0.73), sc1).select("s1_id", "rec_id").with_columns(_k=pl.lit(1))
        f = _classify(b0, t1, tp).join(b1, on=["s1_id", "rec_id"], how="left")
        for rel, g in f.group_by("rel"):
            rows.append(dict(set="test France B0", rel=rel[0], n_s1=n, per1000=1000 * g.height / n, precision=None,
                             true_per1000=None, removed_by_B1=float(g["_k"].is_null().mean())))
        t = pl.DataFrame(rows, strict=False).sort("rel", "set")
        sw = {x["set"]: x for x in rows if x["rel"] == "swap1"}
        vt = max(sw["val US"]["true_per1000"], sw["val India"]["true_per1000"])
        bound = vt / sw["test France B0"]["per1000"]
        r.nums.update(fr_swap1_per1000=round(sw["test France B0"]["per1000"], 1),
                      us_swap1_per1000=round(sw["val US"]["per1000"], 1),
                      in_swap1_per1000=round(sw["val India"]["per1000"], 1),
                      us_swap1_prec=round(sw["val US"]["precision"], 3), in_swap1_prec=round(sw["val India"]["precision"], 3),
                      fr_swap1_removed_by_B1=round(sw["test France B0"]["removed_by_B1"], 3),
                      france_swap1_precision_bound=round(bound, 3))
        path = BC.OUTD / "b_family_rates.csv"
        t.write_csv(path)
        r.outs.append(BC.rel(path))
        BC.res_set(["family_rates"], t.to_dicts())
        print(t)

if __name__ == "__main__":
    main()
