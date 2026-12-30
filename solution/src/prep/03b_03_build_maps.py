"""03b step 3 - build the deliverable maps from role=='train' alignments only.

  eda_outputs/03b_indic_token_dict.parquet : indic_token, latin_token (majority), latin_canon, support, total,
                                             purity, script, alt_latin, romanized (rule fallback, for reference)
  eda_outputs/03b_legal_map.parquet        : Indic legal-form tokens -> latin legal token
  eda_outputs/03b_latin_canon.parquet      : symmetric Latin variant canonicalization (sree->shree, pvt->private...)
  eda_outputs/03b_state_map.parquet        : native-script state -> English state (+ S3 2-letter codes, kind='code')
Thresholds: SUPPORT_MIN, PURITY_MIN (below).  Variant groups: Latin tokens sharing one Indic token, each >= 10 %.
"""
import os

os.environ.setdefault("POLARS_MAX_THREADS", "6")
import json
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.translit import romanize_indic  # noqa: E402

OUT = ROOT / "eda_outputs"
WORK = OUT / "03b_work"
SUPPORT_MIN = 5  # occurrences of the winning Latin token
PURITY_MIN = 0.30  # share of the winning Latin token among all alignments of the Indic token
VARIANT_SHARE = 0.10
VARIANT_SCRIPTS = 3
LEGAL_LATIN = {"private", "pvt", "limited", "ltd", "llp", "llc", "inc", "co", "company", "corporation", "corp",
               "public", "plc", "opc", "pte"}


def build_dict():
    c = (pl.read_parquet(WORK / "align_counts.parquet").group_by("indic_token", "latin_token", "script")
         .agg(pl.col("n").sum()))
    tot = c.group_by("indic_token").agg(pl.col("n").sum().alias("total"))
    c = c.join(tot, on="indic_token").with_columns(share=pl.col("n") / pl.col("total"))
    ranked = c.sort(["indic_token", "n"], descending=[False, True]).group_by("indic_token", maintain_order=True)
    best = ranked.agg(pl.col("latin_token").first(), pl.col("script").first(), pl.col("n").first().alias("support"),
                      pl.col("total").first(), pl.col("share").first().alias("purity"),
                      pl.col("latin_token").get(1, null_on_oob=True).alias("alt_latin"),
                      pl.col("share").get(1, null_on_oob=True).alias("alt_share"))
    # variant groups (union-find over Latin tokens that share an Indic token with >= VARIANT_SHARE each)
    var = c.filter(pl.col("share") >= VARIANT_SHARE)
    # a Latin pair is a spelling-variant pair only if it shares an Indic token in >= VARIANT_SCRIPTS scripts
    multi = var.group_by("indic_token").agg(pl.col("latin_token").sort().alias("lts"), pl.col("script").first())         .filter(pl.col("lts").list.len() >= 2)
    pair_scripts = multi.with_columns(pair=pl.col("lts").list.join("|")).group_by("pair").agg(
        pl.col("script").n_unique().alias("n_scripts"))
    good_pairs = set(pair_scripts.filter(pl.col("n_scripts") >= VARIANT_SCRIPTS)["pair"].to_list())
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x

    for _, g in var.group_by("indic_token"):
        toks = sorted(g["latin_token"].to_list())
        if len(toks) < 2 or "|".join(toks) not in good_pairs:
            continue
        for t in toks[1:]:
            a, b = find(toks[0]), find(t)
            if a != b:
                parent[b] = a
    lat_n = var.group_by("latin_token").agg(pl.col("n").sum())
    lat_n = dict(zip(lat_n["latin_token"], lat_n["n"]))
    groups = {}
    for t in lat_n:
        groups.setdefault(find(t), []).append(t)
    canon_rows = []
    for members in groups.values():
        if len(members) < 2:
            continue
        canon = max(members, key=lambda t: (lat_n[t], -len(t)))
        for m in members:
            canon_rows.append((m, canon, lat_n[m], len(members)))
    canon = pl.DataFrame(canon_rows, schema=["variant", "canon", "support", "group_size"], orient="row").sort("canon")
    cmap = dict(zip(canon["variant"], canon["canon"]))
    best = best.with_columns(latin_canon=pl.col("latin_token").replace(cmap))
    kept = best.filter((pl.col("support") >= SUPPORT_MIN) & (pl.col("purity") >= PURITY_MIN))
    kept = kept.with_columns(romanized=pl.col("indic_token").map_elements(romanize_indic, return_dtype=pl.String))
    kept = kept.select("indic_token", "latin_token", "latin_canon", "support", "total", "purity", "script",
                       "alt_latin", "alt_share", "romanized").sort("script", "total", descending=[False, True])
    kept.write_parquet(OUT / "03b_indic_token_dict.parquet")
    canon.write_parquet(OUT / "03b_latin_canon.parquet")
    legal = kept.filter(pl.col("latin_canon").is_in(LEGAL_LATIN) | pl.col("latin_token").is_in(LEGAL_LATIN))
    legal.select("indic_token", "latin_token", "latin_canon", "support", "purity", "script").write_parquet(
        OUT / "03b_legal_map.parquet")
    stats = dict(n_candidates=best.height, n_kept=kept.height, support_min=SUPPORT_MIN, purity_min=PURITY_MIN,
                 occ_covered_pct=round(100 * kept["total"].sum() / best["total"].sum(), 4),
                 n_purity_lt_0_9=int((kept["purity"] < 0.9).sum()),
                 purity_ge_0_999_share=round(float((kept["purity"] >= 0.999).mean()), 4),
                 min_total=int(best["total"].min()), n_latin_words=kept["latin_token"].n_unique(),
                 per_script=dict(zip(*kept.group_by("script").len().sort("script").to_dict(as_series=False).values())),
                 canon_groups=canon.group_by("canon").agg(pl.col("variant")).sort("canon").rows(),
                 n_legal_tokens=legal.height)
    return stats


def build_state():
    rec = pl.read_parquet(WORK / "indic_records.parquet").filter(
        (pl.col("split") == "train") & (pl.col("owner_role") == "train") & pl.col("addr_script").is_not_null())
    s1 = pl.read_parquet(ROOT / "data_cache" / "train_s1.parquet", columns=["entity_id", "business_address"]).rename(
        {"entity_id": "owner_s1", "business_address": "s1_addr"})
    x = rec.select("rec_id", "owner_s1", "business_address").join(s1, on="owner_s1")
    x = x.with_columns(native=pl.col("business_address").str.split(", ").list.eval(
        pl.element().filter(pl.element().str.contains("[ऀ-ൿ]"))).list.first().str.strip_chars(),
        s1c=pl.col("s1_addr").str.split(", "))
    # candidate English states = the 16+ most frequent last components of S1 India addresses that also appear
    # as a component of the owner address; count native x component, pick max purity
    pairs = (x.select("native", "s1c").with_row_index().explode("s1c", empty_as_null=True).unique(["index", "s1c"])
             .group_by("native", "s1c").len())
    ntot = x.group_by("native").len("n_native")
    pairs = pairs.join(ntot, on="native").with_columns(purity=pl.col("len") / pl.col("n_native"))
    best = pairs.sort("len", descending=True).group_by("native").first().rename(
        {"s1c": "state", "len": "support"}).with_columns(kind=pl.lit("native"))
    # S3 2-letter codes (Latin), same procedure on train S3 India records owned by role=='train' entities
    ru = pl.read_parquet(ROOT / "data_cache" / "train_record_universe.parquet",
                         columns=["rec_id", "owner_s1", "owner_fold"]).filter(pl.col("owner_fold") >= 1)
    s3 = (pl.scan_parquet(ROOT / "data_cache" / "train_s3.parquet").filter(pl.col("country") == "India")
          .select(pl.col("entity_id").alias("rec_id"), "business_address").collect()
          .join(ru, on="rec_id").join(s1, on="owner_s1"))
    s3 = s3.with_columns(code=pl.col("business_address").str.extract(r"(?:^|, )([A-Z]{2})$", 1)).filter(
        pl.col("code").is_not_null())
    cp = s3.select("code", pl.col("s1_addr").str.split(", ").alias("s1c")).with_row_index().explode("s1c", empty_as_null=True).unique(
        ["index", "s1c"]).group_by("code", "s1c").len()
    ct = s3.group_by("code").len("n_native")
    cp = cp.join(ct, on="code").with_columns(purity=pl.col("len") / pl.col("n_native"))
    cbest = cp.sort("len", descending=True).group_by("code").first().rename(
        {"code": "native", "s1c": "state", "len": "support"}).with_columns(kind=pl.lit("code"))
    cbest = cbest.filter(pl.col("support") >= 20)
    st = pl.concat([best, cbest.select(best.columns)]).sort("kind", "support", descending=[True, True])
    st.write_parquet(OUT / "03b_state_map.parquet")
    return st


def main():
    stats = build_dict()
    st = build_state()
    stats["state_map"] = st.select("kind", "native", "state", "support", pl.col("purity").round(4)).rows()
    (WORK / "maps_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k not in ("state_map", "per_script")}, ensure_ascii=False))
    with pl.Config(tbl_rows=60, fmt_str_lengths=40):
        print(st.select("kind", "native", "state", "support", pl.col("purity").round(4)))


if __name__ == "__main__":
    main()
