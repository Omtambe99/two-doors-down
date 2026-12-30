"""Label-free universe S1-TEXT uniqueness features for (s1_id, rec_id) pairs -- identical code for validation and test.

For a pair (S1 s, record r) inside universe U (val: train universe US_A / US_B / IN over ALL its S1s, both roles;
test: the test country over ALL its test S1s), with P2-normalised text keys
    lat = n_lat, core = n_core, key = n_key (sorted tokens), cl = core|legal, hs = house|street, ch = core|house
features:
    o_<k>    = number of S1s in U OTHER than s whose key <k> equals the RECORD's key <k>   (0 if the record key is empty)
    twin_<k> = number of S1s in U other than s whose key <k> equals s's own key <k>          (lat, core)
    eq_<k>   = record key == s key (lat, core, key, cl);  legal_rel 0 same / 1 one side empty / 2 differ
    r_empty  = record address empty;  lvl_self / lvl_oth = best text level of s / of any other S1 of U for this
               record (3 = same lat, 2 = same core+legal, 1 = same core, 0 = none)
Only S1 TEXT is counted (no score, no candidate set, no label), over every S1 of the universe, so the feature does not
depend on which S1s are fold-0 queries; on test every S1 of the country is present, exactly as on validation.
"""
from __future__ import annotations

import polars as pl

from paths import P2_NORM, SPLIT as _SPLIT, OP, WORK  # noqa: E402
P2 = str(P2_NORM) + "/"
SPLIT = str(_SPLIT)
TCOLS = ["entity_id", "n_lat", "n_core", "n_key", "n_legal", "a_house", "a_street", "a_empty"]
KEYS = ["lat", "core", "key", "cl", "hs", "ch", "chs", "lhs"]
FEATS = ["o_lat", "o_core", "o_key", "o_cl", "o_hs", "o_ch", "twin_lat", "twin_core", "eq_lat", "eq_core", "eq_key",
         "eq_cl", "legal_rel", "r_empty", "lvl_self", "lvl_oth",
         "o_chs", "o_lhs", "twin_cl", "twin_hs", "eq_hs", "s_empty"]


def _nz(c: str) -> pl.Expr:
    return pl.when(pl.col(c) == "").then(None).otherwise(pl.col(c))


def keyed(t: pl.DataFrame) -> pl.DataFrame:
    """entity_id + key columns (null when the component is empty)."""
    core, leg, hou, st = _nz("n_core"), pl.col("n_legal"), _nz("a_house"), _nz("a_street")
    return t.select(
        "entity_id", "a_empty",
        _nz("n_lat").alias("lat"), core.alias("core"), _nz("n_key").alias("key"),
        pl.concat_str([core, leg], separator="|").alias("cl"),
        pl.concat_str([hou, st], separator="|").alias("hs"),
        pl.concat_str([core, hou], separator="|").alias("ch"),
        pl.concat_str([core, hou, st], separator="|").alias("chs"),
        pl.concat_str([_nz("n_lat"), hou, st], separator="|").alias("lhs"),
        leg.alias("legal"))


def pair_feats(pairs: pl.DataFrame, s1u: pl.DataFrame, rec: pl.DataFrame) -> pl.DataFrame:
    """pairs: s1_id, rec_id, universe.  s1u: keyed S1 table of ALL S1s with a `universe` column.  rec: keyed records."""
    x = pairs.select("s1_id", "rec_id", "universe")
    s = s1u.rename({"entity_id": "s1_id"})
    x = x.join(s.select("s1_id", *[pl.col(k).alias(k + "_1") for k in KEYS], pl.col("legal").alias("legal_1"),
                        pl.col("a_empty").fill_null(False).cast(pl.Int8).alias("s_empty")),
               on="s1_id", how="left")
    x = x.join(rec.select(pl.col("entity_id").alias("rec_id"), "a_empty", *[pl.col(k).alias(k + "_2") for k in KEYS],
                          pl.col("legal").alias("legal_2")), on="rec_id", how="left")
    for k in KEYS:
        cnt = s.filter(pl.col(k).is_not_null()).group_by("universe", k).agg(pl.len().cast(pl.Int32).alias("_c"))
        x = x.join(cnt.rename({k: k + "_2"}), on=["universe", k + "_2"], how="left")
        same = (pl.col(k + "_1") == pl.col(k + "_2")).fill_null(False).cast(pl.Int32)
        x = x.with_columns((pl.col("_c").fill_null(0) - same).alias("o_" + k)).drop("_c")
        if k in ("lat", "core", "cl", "hs"):
            x = x.join(cnt.rename({k: k + "_1"}), on=["universe", k + "_1"], how="left")
            x = x.with_columns((pl.col("_c").fill_null(1) - 1).clip(0).alias("twin_" + k)).drop("_c")
    x = x.with_columns(
        *[(pl.col(k + "_1") == pl.col(k + "_2")).fill_null(False).cast(pl.Int8).alias("eq_" + k)
          for k in ("lat", "core", "key", "cl", "hs")],
        pl.when(pl.col("legal_1") == pl.col("legal_2")).then(0)
        .when((pl.col("legal_1") == "") | (pl.col("legal_2") == "")).then(1).otherwise(2).cast(pl.Int8).alias("legal_rel"),
        pl.col("a_empty").fill_null(False).cast(pl.Int8).alias("r_empty"))
    x = x.with_columns(
        pl.when(pl.col("eq_lat") == 1).then(3).when(pl.col("eq_cl") == 1).then(2).when(pl.col("eq_core") == 1).then(1)
        .otherwise(0).cast(pl.Int8).alias("lvl_self"),
        pl.when(pl.col("o_lat") > 0).then(3).when(pl.col("o_cl") > 0).then(2).when(pl.col("o_core") > 0).then(1)
        .otherwise(0).cast(pl.Int8).alias("lvl_oth"))
    return x.select("s1_id", "rec_id", *FEATS)


def val_feats(pairs: pl.DataFrame) -> pl.DataFrame:
    """pairs: s1_id, rec_id of fold-0 val queries.  Universe S1s = every S1 of val_split (train + val roles)."""
    spl = pl.read_parquet(SPLIT, columns=["s1_id", "universe"])
    s1 = keyed(pl.read_parquet(P2 + "norm_train_s1.parquet", columns=TCOLS)).join(
        spl.rename({"s1_id": "entity_id"}), on="entity_id", how="inner")
    need = pairs.select(pl.col("rec_id").alias("entity_id")).unique()
    rec = pl.concat([keyed(pl.read_parquet(P2 + f"norm_train_s{k}.parquet", columns=TCOLS)
                           .join(need, on="entity_id", how="semi")) for k in (2, 3)])
    pairs = pairs.select("s1_id", "rec_id").join(spl, on="s1_id", how="left")
    assert pairs["universe"].null_count() == 0
    return pair_feats(pairs, s1, rec)


def test_feats(pairs: pl.DataFrame, country: str) -> pl.DataFrame:
    """pairs: s1_id, rec_id of one test country.  Universe S1s = every test S1 of that country."""
    s1 = keyed(pl.read_parquet(P2 + "norm_test_s1.parquet", columns=TCOLS + ["country"])
               .filter(pl.col("country") == country).drop("country")).with_columns(universe=pl.lit(country))
    need = pairs.select(pl.col("rec_id").alias("entity_id")).unique()
    rec = pl.concat([keyed(pl.read_parquet(P2 + f"norm_test_s{k}.parquet", columns=TCOLS)
                           .join(need, on="entity_id", how="semi")) for k in (2, 3)])
    assert rec.height == need.height, (rec.height, need.height)
    pairs = pairs.select("s1_id", "rec_id").with_columns(universe=pl.lit(country))
    return pair_feats(pairs, s1, rec)


S1T_FEATS = FEATS[:16]          # the validated set ("s1t_eq": 8 universe counts + 8 pair-text equalities)
K = ["s1_id", "rec_id"]


def build():
    """work/s1t_val.parquet (every fold-0 kept pair) and work/s1t_test_{US,India}.parquet (every test kept pair)."""
    vp = pl.read_parquet(OP / "valpred.parquet", columns=K)
    f = val_feats(vp)
    assert f.height == vp.height and f.select(K).unique().height == f.height
    f.write_parquet(WORK / "s1t_val.parquet")
    print(f"s1t_val: {f.height:,} pairs")
    for c in ("US", "India"):
        tp = pl.read_parquet(OP / f"pred_test_{c}.parquet", columns=K)
        g = test_feats(tp, c)
        assert g.height == tp.height and g.select(K).unique().height == g.height
        g.write_parquet(WORK / f"s1t_test_{c}.parquet")
        print(f"s1t_test_{c}: {g.height:,} pairs")


if __name__ == "__main__":
    build()