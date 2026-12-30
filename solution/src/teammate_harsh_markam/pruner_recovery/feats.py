"""R1 step 2b (CPU): label-free pair-text features for the extra pairs (identical code for train / val; test = split 'test').

s1text (22 universe S1-text counts + equalities), f4feats (build + add_anum + add_extra + add_df), rapidfuzz similarities
on P2-normalised and raw text.  f4 query-side counts (f4_qtb / f4_qta) are computed over the S1's EXTRA pairs (pp>=0.001).
  python feats.py val|tr  -> feats_val.parquet / feats_tr.parquet
"""
import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import os
import sys
os.environ.setdefault("POLARS_MAX_THREADS", "8")
sys.path.insert(0, _TM_ROOT + "/ber_stage3")
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from rapidfuzz import fuzz, process  # noqa: E402

import f4feats  # noqa: E402
import s1text  # noqa: E402

R1 = _TM_ROOT + "/recovery/B1/"  # B1: copy of R1 feats.py, only this path changed
P2 = _TM_P2 + "/"
RAW = _TM_ROOT + "/ce_run/data_cache/"
K = ["s1_id", "rec_id"]
PC = ["entity_id", "n_lat", "n_core", "n_key", "n_nospace", "n_init", "a_text", "a_words", "a_house", "a_street", "a_state"]


def fuzzy(pairs: pl.DataFrame, split: str) -> pl.DataFrame:
    x = pairs.select(K)
    s1 = pl.read_parquet(P2 + f"norm_{split}_s1.parquet", columns=PC).join(
        x.select(pl.col("s1_id").alias("entity_id")).unique(), on="entity_id", how="semi")
    rc = pl.concat([pl.read_parquet(P2 + f"norm_{split}_s{k}.parquet", columns=PC) for k in (2, 3)]).join(
        x.select(pl.col("rec_id").alias("entity_id")).unique(), on="entity_id", how="semi")
    raw1 = pl.read_parquet(RAW + f"{split}_s1.parquet", columns=["entity_id", "business_name", "business_address"])
    raw2 = pl.concat([pl.read_parquet(RAW + f"{split}_s{k}.parquet", columns=["entity_id", "business_name", "business_address"])
                      for k in (2, 3)])
    s1 = s1.join(raw1, on="entity_id", how="left")
    rc = rc.join(raw2, on="entity_id", how="left")
    x = (x.join(s1.rename({c: c + "_1" for c in s1.columns if c != "entity_id"}).rename({"entity_id": "s1_id"}), on="s1_id", how="left")
         .join(rc.rename({c: c + "_2" for c in rc.columns if c != "entity_id"}).rename({"entity_id": "rec_id"}), on="rec_id", how="left"))
    g = lambda c: x[c].fill_null("").str.to_lowercase().to_list()  # noqa: E731
    out = {}
    specs = [("lat", "n_lat", [("r", fuzz.ratio), ("ts", fuzz.token_set_ratio), ("tso", fuzz.token_sort_ratio),
                                ("pr", fuzz.partial_ratio)]),
             ("core", "n_core", [("r", fuzz.ratio), ("ts", fuzz.token_set_ratio)]),
             ("nos", "n_nospace", [("r", fuzz.ratio)]),
             ("adr", "a_text", [("r", fuzz.ratio), ("ts", fuzz.token_set_ratio), ("pr", fuzz.partial_ratio)]),
             ("aw", "a_words", [("ts", fuzz.token_set_ratio)]),
             ("st", "a_street", [("r", fuzz.ratio)]),
             ("rn", "business_name", [("r", fuzz.ratio), ("ts", fuzz.token_set_ratio)]),
             ("ra", "business_address", [("r", fuzz.ratio), ("ts", fuzz.token_set_ratio)])]
    for nm, col, scs in specs:
        a, b = g(col + "_1"), g(col + "_2")
        for sn, sc in scs:
            out[f"z_{nm}_{sn}"] = process.cpdist(a, b, scorer=sc, workers=8).astype(np.float32)
    x = x.with_columns(**{k: pl.Series(v) for k, v in out.items()})
    e = lambda c: pl.when((pl.col(c + "_1").fill_null("") == "") | (pl.col(c + "_2").fill_null("") == "")).then(None) \
        .otherwise(pl.col(c + "_1") == pl.col(c + "_2")).cast(pl.Int8)  # noqa: E731
    x = x.with_columns(z_eq_house=e("a_house"), z_eq_street=e("a_street"), z_eq_state=e("a_state"), z_eq_init=e("n_init"),
                       z_eq_nos=e("n_nospace"),
                       z_len1=pl.col("n_lat_1").fill_null("").str.len_chars().cast(pl.Int16),
                       z_len2=pl.col("n_lat_2").fill_null("").str.len_chars().cast(pl.Int16),
                       z_alen1=pl.col("a_text_1").fill_null("").str.len_chars().cast(pl.Int16),
                       z_alen2=pl.col("a_text_2").fill_null("").str.len_chars().cast(pl.Int16))
    return x.select(K + [c for c in x.columns if c.startswith("z_")])


def main(which: str):
    split = "train"
    src = R1 + ("extras_val.parquet" if which == "val" else "extras_tr.parquet")
    pairs = pl.read_parquet(src, columns=K)
    print(which, pairs.height, flush=True)
    f = s1text.val_feats(pairs)
    print("s1text done", flush=True)
    g = f4feats.build(pairs, split)
    g = f4feats.add_anum(g, split)
    g = f4feats.add_extra(g, split)
    g = f4feats.add_df(g, split)
    print("f4 done", flush=True)
    z = fuzzy(pairs, split)
    print("fuzzy done", flush=True)
    out = pairs.join(f, on=K, how="left").join(g, on=K, how="left").join(z, on=K, how="left")
    assert out.height == pairs.height
    out.write_parquet(R1 + f"feats_{which}.parquet")
    print(which, "written", out.shape, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
