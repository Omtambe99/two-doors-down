"""A-adv tool: fidelity of a SYNTHETIC France pair-feature file against the REAL France test pairs (label-free).

The adversarial study (a_adv_pair_features.md) shows that real France kept pairs are separable from the matcher's
US/India training rows (stage-1 features, AUC 0.995) while a country's own test and val samples are only weakly
separable (US 0.68, India 0.77).  A synthetic France generator is faithful at the pair-feature level when its pairs,
pushed through the SAME v1.1 path (blocking -> context -> pruner t03 -> features), are about as hard to tell from the
real France test pairs as US test is from US val:
    target: AUC(synthetic vs real France) <= ~0.75 on the 72 stage-1 features (all kept pairs and the ambiguous
    subset), and PSI < 0.1 on the France-flagged features (s_tok, q_addr_poolfreq, q_addr_s1freq, name-key
    frequencies, num_*, city, s_ta, cos_addr, addr_jacc).
Input: a parquet with s1_id, rec_id and the 72 stage-1 feature columns (optionally the 47 stage-2 features and the
final score p for the ambiguous subset).  r_indeg_rel is dequantized on both sides (see ovh_adv_analyze.dequantize;
pass --universe-m for the synthetic universe's mean in-degree if its minimum r_indeg_rel is not 1/m).
  python -m src.france.ovh_adv_fidelity --synthetic <kept_pairs.parquet> [--label name]
Writes eda_outputs/07_france_overhaul/a_adv_tables/fidelity_<label>.csv and one line in a_adv.log.
"""
from __future__ import annotations

from src.france import ovh_adv_common as C  # noqa: I001

import argparse  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from src.france.ovh_adv_analyze import S1F, S2F, adv_cv, load_kept, psi_ks  # noqa: E402

FLAGGED = ["s_tok", "q_addr_poolfreq", "q_addr_s1freq", "q_s1freq", "q_poolfreq", "q_nk2_s1freq", "q_nk2_poolfreq",
           "num_shared", "num_jacc", "num_extra", "city", "s_ta", "cos_addr", "addr_jacc", "addr_shared", "rank_q"]


def _deq(df: pl.DataFrame, seed: int = 1) -> pl.DataFrame:
    r = df["r_indeg_rel"].cast(pl.Float64)
    m = 1.0 / float(r.min())
    k = (r * m).round(0)
    rng = np.random.default_rng(seed)
    return df.with_columns(r_indeg_rel=((k + rng.uniform(-0.5, 0.5, df.height)) / m).cast(pl.Float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", required=True)
    ap.add_argument("--label", default="synthetic")
    a = ap.parse_args()
    real = load_kept("test_France")
    syn = _deq(pl.read_parquet(a.synthetic))
    rows = []
    with C.Run(f"fidelity [{a.label}]: synthetic France pair features ({a.synthetic}) vs real France test sample "
               f"(adversarial AUC + PSI on flagged features)") as r:
        subsets = [("all", pl.lit(True))]
        if "p" in syn.columns:
            subsets.append(("amb", (pl.col("p") >= 0.05) & (pl.col("p") <= 0.95)))
        for sub, f in subsets:
            x, y = syn.filter(f), real.filter(f)
            auc, gains, na, nb = adv_cv(x, y, S1F)
            rows.append(dict(kind="adv_auc_s1", subset=sub, value=auc, detail=", ".join(
                f"{g} {v:.2f}" for g, v in gains[:6]), n_syn=na, n_real=nb))
            r.nums[f"auc_s1_{sub}"] = round(auc, 4)
            if all(c in syn.columns for c in S2F):
                xs, ys = x.filter(pl.col(S2F[0]).is_not_null()), y.filter(pl.col("has_s2"))
                auc2, gains2, na2, nb2 = adv_cv(xs, ys, S2F)
                rows.append(dict(kind="adv_auc_s2", subset=sub, value=auc2, detail=", ".join(
                    f"{g} {v:.2f}" for g, v in gains2[:6]), n_syn=na2, n_real=nb2))
                r.nums[f"auc_s2_{sub}"] = round(auc2, 4)
            for feat in FLAGGED:
                st = psi_ks(x[feat].cast(pl.Float64).fill_null(np.nan).to_numpy(),
                            y[feat].cast(pl.Float64).fill_null(np.nan).to_numpy())
                rows.append(dict(kind="psi", subset=sub, value=st["psi"], detail=f"{feat}: ks {st['ks']:.3f}, median "
                                 f"syn {st['med_a']:.4g} real {st['med_b']:.4g}", n_syn=x.height, n_real=y.height))
        t = pl.DataFrame(rows)
        path = C.TAB / f"fidelity_{a.label}.csv"
        t.write_csv(path)
        r.outs.append(C.rel(path))
        worst = t.filter(pl.col("kind") == "psi").sort("value", descending=True).head(3)
        r.nums["worst_psi"] = "; ".join(f"{d.split(':')[0]} {v:.3f}" for d, v in zip(worst["detail"], worst["value"]))
        print(t)


if __name__ == "__main__":
    C.MEM.start()
    main()
