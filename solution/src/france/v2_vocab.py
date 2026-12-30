"""France v2, step 1: label-free vocabulary and rates of the one-token-substitution pattern, from test France itself.

From the France candidate pairs (v1.1 kept set, data_cache/v1/p/op_t03/pred_test_France.parquet; hn / street_eq /
x_nkey_eq from the same file; normx name keys of test S1 / S2 / S3), take the SAME-HOUSE-NUMBER-AND-STREET pairs whose
name keys differ by exactly one substituted token (src/france/v2_feat.sub1_pair) and record
  * the (out-token, in-token) counts, the in-token and out-token distributions,
  * the split by rapidfuzz ratio of the two tokens: >= 50 typo / synonym-like, < 50 unrelated (and the 3-band split
    of 08_france_stage.md: >= 80 / 50-80 / < 50),
  * the share of unrelated one-substitution pairs among same-address candidates (the target rate of step 2),
  * the same counts on the B0 France predictions (cross-check with 08_france_stage.md section 4.4) and on the synthetic
    universe syn_FR_b1 (kept pairs, same features; by generator record kind), which sizes the new orphan type.
Writes data_cache/fr/v2/vocab_sub1.json (+ vocab_sub1_pairs.parquet), one line in eda_outputs/08_france_v2.log.

  python -m src.france.v2_vocab
"""
from __future__ import annotations

from src.france import v2_common as VC  # noqa: I001
from src.france import v2_feat as VF  # noqa: E402

import json  # noqa: E402
from collections import Counter  # noqa: E402

import polars as pl  # noqa: E402
from rapidfuzz import fuzz  # noqa: E402

K = ["s1_id", "rec_id"]
OUT = VC.V2 / "vocab_sub1.json"


def b0_france_pairs() -> pl.DataFrame:
    """France (s1_id, rec_id) predictions of B0 = upload_queue/1_B0/matching_results.tsv."""
    fr = pl.read_parquet(VC.CACHE / "test_s1.parquet", columns=["entity_id", "country"]).filter(
        pl.col("country") == "France").select("entity_id")
    t = pl.read_csv(VC.ROOT / "upload_queue" / "1_B0" / "matching_results.tsv", separator="\t",
                    schema_overrides={"source1_entity_id": pl.String, "matched_entity_ids": pl.String})
    t = t.join(fr, left_on="source1_entity_id", right_on="entity_id", how="semi")
    return (t.filter(pl.col("matched_entity_ids").fill_null("") != "")
            .with_columns(pl.col("matched_entity_ids").str.split(",")).explode("matched_entity_ids")
            .select(pl.col("source1_entity_id").alias("s1_id"), pl.col("matched_entity_ids").alias("rec_id")))


def sub1_table(df: pl.DataFrame, source: str) -> pl.DataFrame:
    """Rows of df (s1_id, rec_id, hn, street_eq) at the same house number + street with a one-token substitution:
    + q_tok, r_tok, sim, band."""
    q, r = VF.name_keys(source)
    x = (df.filter((pl.col("hn") == 1) & (pl.col("street_eq") == 1))
         .join(q, on="s1_id", how="left").join(r, on="rec_id", how="left"))
    pr = [VF.sub1_pair(a, b) for a, b in zip(x["_qk"].to_list(), x["_rk"].to_list())]
    x = x.with_columns(q_tok=pl.Series([p[0] if p else None for p in pr], dtype=pl.String),
                       r_tok=pl.Series([p[1] if p else None for p in pr], dtype=pl.String))
    x = x.with_columns(_n_same=pl.lit(x.height))
    x = x.filter(pl.col("q_tok").is_not_null())
    x = x.with_columns(sim=pl.Series([float(fuzz.ratio(a, b)) for a, b in zip(x["q_tok"].to_list(),
                                                                                x["r_tok"].to_list())],
                                     dtype=pl.Float64))
    return x.with_columns(band=pl.when(pl.col("sim") >= 80).then(pl.lit("typo-like (>=80)"))
                          .when(pl.col("sim") >= 50).then(pl.lit("related (50-80)"))
                          .otherwise(pl.lit("unrelated (<50)")))


def summary(x: pl.DataFrame, n_same: int, n_all: int) -> dict:
    n = x.height
    u = x.filter(pl.col("sim") < 50).height
    bands = {b: int(c) for b, c in x.group_by("band").len().iter_rows()}
    return dict(pairs_all=n_all, pairs_same_addr=n_same, sub1=n, sub1_share_of_same_addr=n / max(n_same, 1),
                sub1_unrelated=u, sub1_related_or_typo=n - u, unrelated_share_of_sub1=u / max(n, 1),
                unrelated_share_of_same_addr=u / max(n_same, 1), bands=bands)


def main():
    with VC.Run("v2 step 1: one-token-substitution vocabulary and rates from the France candidate pairs (label-free); "
                "same measurement on B0 predictions and on syn_FR_b1 (by record kind)") as r:
        res: dict = {}
        # ---- real test France: all candidate pairs ----
        P = pl.read_parquet(VC.SP.REAL_P / "op_t03" / "pred_test_France.parquet",
                            columns=K + ["hn", "street_eq", "x_nkey_eq", "p"])
        n_same = P.filter((pl.col("hn") == 1) & (pl.col("street_eq") == 1)).height
        X = sub1_table(P, "test")
        res["France_candidates"] = summary(X, n_same, P.height)
        # in / out token distributions (unrelated band) + (out, in) pair counts
        U = X.filter(pl.col("sim") < 50)
        cin, cout = Counter(U["r_tok"].to_list()), Counter(U["q_tok"].to_list())
        cpair = Counter(zip(U["q_tok"].to_list(), U["r_tok"].to_list()))
        res["in_tokens_unrelated"] = [[t, c] for t, c in cin.most_common()]
        res["out_tokens_unrelated"] = [[t, c] for t, c in cout.most_common()]
        res["pairs_unrelated_top50"] = [[a, b, c] for (a, b), c in cpair.most_common(50)]
        R = X.filter(pl.col("sim") >= 50)
        res["in_tokens_related_top40"] = Counter(R["r_tok"].to_list()).most_common(40)
        res["pairs_related_top40"] = [[a, b, c] for (a, b), c in
                                      Counter(zip(R["q_tok"].to_list(), R["r_tok"].to_list())).most_common(40)]
        res["in_token_is_decoy_suffix_share_unrelated"] = float(U["r_tok"].is_in(list(VC.DECOY_SUFFIX)).mean())
        res["distinct_in_tokens_unrelated"] = len(cin)
        # ---- B0 predictions (cross-check with 08_france_stage section 4.4: 100,670 / 62,382) ----
        B = b0_france_pairs().join(P, on=K, how="left")
        assert B["hn"].is_null().sum() == 0, "B0 France pair outside the candidate file"
        XB = X.join(B.select(K), on=K, how="semi")
        res["France_B0"] = summary(XB, B.filter((pl.col("hn") == 1) & (pl.col("street_eq") == 1)).height, B.height)
        # ---- synthetic FR_b1 (kept pairs; label-free measurement + by generator kind, with labels for reference) ----
        S = pl.read_parquet(VC.syn_dir("FR_b1") / "rows.parquet", columns=K + ["y", "hn", "street_eq", "x_nkey_eq"])
        meta = pl.read_parquet(VC.syn_dir("FR_b1") / "records_meta.parquet", columns=["entity_id", "kind"]).rename(
            {"entity_id": "rec_id"})
        ns = S.filter((pl.col("hn") == 1) & (pl.col("street_eq") == 1)).height
        XS = sub1_table(S, "FR_b1").join(meta, on="rec_id", how="left")
        res["syn_FR_b1"] = summary(XS, ns, S.height)
        res["syn_FR_b1"]["by_kind"] = {f"{k}|{b}": int(c) for k, b, c in
                                       XS.group_by("kind", "band").len().sort("kind", "band").iter_rows()}
        res["syn_FR_b1"]["unrelated_true_rate"] = float(XS.filter(pl.col("sim") < 50)["y"].mean())
        res["syn_FR_b1"]["orphans_total"] = int(meta.filter(pl.col("kind") != "match").height)
        # ---- sizing of the new orphan type (share s of the orphan pool): target share among same-address pairs ----
        tgt = res["France_candidates"]["unrelated_share_of_same_addr"]
        u0, s0 = res["syn_FR_b1"]["sub1_unrelated"], res["syn_FR_b1"]["pairs_same_addr"]
        keep = 0.95   # assumed share of sibsub orphans that end as kept same-address candidates (blocked + pruner)
        x_need = (tgt * s0 - u0) / (1 - tgt)           # extra unrelated same-address pairs needed
        n_sib = x_need / keep
        s = n_sib / res["syn_FR_b1"]["orphans_total"]
        res["sizing"] = dict(target_share=tgt, syn_b1_share=u0 / s0, extra_pairs_needed=x_need,
                             assumed_keep_rate=keep, sibsub_orphans=n_sib, sibsub_share_of_orphans=s)
        r.nums.update(fr_same_addr=n_same, fr_sub1=X.height, fr_sub1_unrelated=U.height,
                      fr_target_share=round(tgt, 4), b0_sub1=XB.height, b0_sub1_unrelated=XB.filter(pl.col("sim") < 50).height,
                      syn_b1_share=round(u0 / s0, 4), sibsub_share=round(s, 4), distinct_in=len(cin))
        OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        X.select(*K, "q_tok", "r_tok", "sim", "band", "p").write_parquet(VC.V2 / "vocab_sub1_pairs.parquet")
        r.outs += [VC.rel(OUT), VC.rel(VC.V2 / "vocab_sub1_pairs.parquet")]
        print(json.dumps({k: v for k, v in res.items() if k in ("France_candidates", "France_B0", "syn_FR_b1",
                                                                   "sizing")}, indent=1))
        print("top in-tokens (unrelated):", res["in_tokens_unrelated"][:30])
        print("top out-tokens (unrelated):", res["out_tokens_unrelated"][:20])
        print("top (out,in) pairs (unrelated):", res["pairs_unrelated_top50"][:25])
        print("top (out,in) pairs (related/typo):", res["pairs_related_top40"][:20])


if __name__ == "__main__":
    main()
