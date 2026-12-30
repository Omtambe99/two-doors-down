"""Build the data/ folder of the cloud cross-encoder package (run LOCALLY, from the project root).

  python cloud_ce_xl/tools/build_data.py [--tmp data_cache/cexl/tmp]
      -> cloud_ce_xl/data/{texts,pairs_train,pairs_val,pairs_test,pairs_syn}.parquet + manifest.json

Low-memory stages (intermediates in --tmp, each stage skipped when its output exists): meta -> entity texts per
namespace -> global text table (dedup by 64-bit text hash, collision-checked) -> pair files.

Pairs (every pair gets a global integer pair_id):
  train  kept pairs of ALL training queries, data_cache/v1/p/op_t03full/train_rows_{US_A,US_B,IN}.parquet (folds 1-4,
         8,066,535 rows).  group A = folds 1-2, group B = folds 3-4 (fold = eda_outputs/val_split_s1_ids.parquet; the
         two agree, checked).  train_ok = True.
  val    val fold 0 kept pairs, data_cache/v1/p/op_t03/valpred.parquet (never trained on; group '-').
  test   kept test pairs, data_cache/v1/p/op_t03/pred_test_{US,India,France}.parquet (= output_v11 candidates).
         France rows carry a pseudo label y_pseudo: 1 if the B1 France model's final p >= 0.98 AND the pair is in B1's
         France prediction (upload_queue/4_B1/matching_results.tsv), 0 if p <= 0.02, else null.
  syn    every kept pair of the synthetic France universes data_cache/fr/ovh/syn_FR_v2 and syn_FR_b1 (all folds, y from
         the generator); text from each universe's own test_s1/test_s2/test_s3.parquet.

France groups.  Both synthetic universes are built on the SAME 259,452 real test-France S1 (same ids, same strings)
with the SAME fold per S1 (checked).  One fold per France S1 is therefore used for all three France sources:
fold 1-2 -> group A, fold 3-4 -> group B, fold 0 -> '-' (never trained on by either model = the synthetic val).
Pseudo-labelled real test-France pairs of fold-0 S1 are NOT trained on (otherwise the synthetic val would score S1
strings a model has already seen).  A France S1 is thus seen by at most one model, and the import step scores it with
the other one (see src/v1/cexl_import.py).

train_ok (row is a training row of its group's model):
  train rows: all.  syn_FR_v2: folds 1-4.  syn_FR_b1: folds 1-4 and its (S1 text, record text) pair not already a
  syn_FR_v2 pair (b1 overlaps v2 on 69% of its pairs; the rest are extra decoys).  test_France: group A/B and
  y_pseudo not null.  France rows whose (S1 text, record text) carries both labels across the France sources are
  dropped from training.  No other filter (US/India rows follow the existing recipe exactly).

Text = business_name + " | " + business_address (nulls -> ""), exactly src/v1/ce_features._txt().  Texts are
deduplicated: texts.parquet (text_id -> text); pairs carry a_text_id (S1) and b_text_id (record).
qid = integer query id per real S1 entity (the France S1 of the synthetic universes are the real test S1, so a France
S1 has ONE qid across syn_FR_v2, syn_FR_b1 and test_France); the 3% held-out slice is drawn over qids.
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "6")

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402

ROOT = Path.cwd()
CACHE = ROOT / "data_cache"
OUT = Path(__file__).resolve().parents[1] / "data"
LOG = ROOT / "eda_outputs" / "09_cexl_package.log"
K = ["s1_id", "rec_id"]
POS_P, NEG_P = 0.98, 0.02
FR_UNIVERSES = ("syn_FR_v2", "syn_FR_b1")
NS = ("train", "test") + FR_UNIVERSES
HSEED = 20260926
E_SPLIT = pl.Enum(["train", "val", "test", "syn"])
E_SOURCE = pl.Enum(["usin", "test_US", "test_India", "test_France", "syn_FR_v2", "syn_FR_b1"])
E_NS = pl.Enum(list(NS))
E_COUNTRY = pl.Enum(["US", "India", "France"])
E_GROUP = pl.Enum(["A", "B", "-"])
ENUMS = {"split": E_SPLIT, "source": E_SOURCE, "ns": E_NS, "country": E_COUNTRY, "group": E_GROUP}


def say(*a):
    try:
        import psutil
        rss = f" rss={psutil.Process().memory_info().rss / 1e9:.1f}G"
    except Exception:  # noqa: BLE001
        rss = ""
    print(f"[{_dt.datetime.now():%H:%M:%S}{rss}]", *a, flush=True)


def log_line(step: str, status: str, nums: str):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{_dt.datetime.now():%Y-%m-%d %H:%M:%S} | {step} | {status} | {nums}\n")


def txt() -> pl.Expr:
    return pl.col("business_name").fill_null("") + pl.lit(" | ") + pl.col("business_address").fill_null("")


def ns_files(ns: str) -> list[Path]:
    if ns == "train":
        return [CACHE / f"train_s{s}.parquet" for s in (1, 2, 3)]
    if ns == "test":
        return [CACHE / f"test_s{s}.parquet" for s in (1, 2, 3)]
    return [CACHE / "fr/ovh" / ns / f"test_s{s}.parquet" for s in (1, 2, 3)]


# ---------------------------------------------------------------------------------------------------------------------
def stage_meta(tmp: Path) -> dict:
    out = tmp / "meta.parquet"
    info_f = tmp / "meta_info.json"
    if out.exists() and info_f.exists():
        say("meta: exists")
        return json.loads(info_f.read_text())
    vs = pl.read_parquet(ROOT / "eda_outputs" / "val_split_s1_ids.parquet", columns=["s1_id", "fold"])
    tr = pl.concat([pl.read_parquet(CACHE / "v1/p/op_t03full" / f"train_rows_{U}.parquet", columns=K + ["y", "fold"])
                    .with_columns(country=pl.lit("India" if U == "IN" else "US"))
                    for U in ("US_A", "US_B", "IN")])
    chk = tr.select("s1_id", "fold").unique().join(vs.rename({"fold": "vfold"}), on="s1_id", how="left")
    assert chk["vfold"].null_count() == 0 and int((chk["fold"].cast(pl.Int16) != chk["vfold"]).sum()) == 0
    del chk, vs
    tr = tr.with_columns(split=pl.lit("train"), source=pl.lit("usin"), ns=pl.lit("train"),
                         group=pl.when(pl.col("fold") <= 2).then(pl.lit("A")).otherwise(pl.lit("B")),
                         y=pl.col("y").cast(pl.Int8), fold=pl.col("fold").cast(pl.Int8),
                         y_pseudo=pl.lit(None, pl.Int8), train_ok=pl.lit(True))
    va = pl.read_parquet(CACHE / "v1/p/op_t03/valpred.parquet", columns=K + ["y", "country"])
    va = va.with_columns(split=pl.lit("val"), source=pl.lit("usin"), ns=pl.lit("train"), group=pl.lit("-"),
                         y=pl.col("y").cast(pl.Int8), fold=pl.lit(0, pl.Int8), y_pseudo=pl.lit(None, pl.Int8),
                         train_ok=pl.lit(False))
    # France S1 folds (shared by both universes)
    fv2 = pl.read_parquet(CACHE / "fr/ovh/syn_FR_v2/folds.parquet")
    fb1 = pl.read_parquet(CACHE / "fr/ovh/syn_FR_b1/folds.parquet")
    jf = fv2.join(fb1, on="s1_id", how="full", suffix="_b1", coalesce=True)
    assert jf["fold"].null_count() == 0 and jf["fold_b1"].null_count() == 0
    assert int((jf["fold"] != jf["fold_b1"]).sum()) == 0, "syn_FR_v2 / syn_FR_b1 folds differ"
    fr_fold = fv2.select("s1_id", fr_fold=pl.col("fold").cast(pl.Int8))
    ts1c = pl.read_parquet(CACHE / "test_s1.parquet", columns=["entity_id", "country"])
    fr_s1 = ts1c.filter(pl.col("country") == "France").select(pl.col("entity_id").alias("s1_id"))
    assert fr_s1.height == fr_fold.height and fr_s1.join(fr_fold, on="s1_id", how="anti").height == 0
    te = pl.concat([pl.read_parquet(CACHE / "v1/p/op_t03" / f"pred_test_{c}.parquet", columns=K)
                    .with_columns(country=pl.lit(c), source=pl.lit(f"test_{c}")) for c in ("US", "India", "France")])
    b1p = pl.read_parquet(CACHE / "fr/ovh/b/pred_test_France_b1.parquet", columns=K + ["p"])
    m = pl.read_csv(ROOT / "upload_queue/4_B1/matching_results.tsv", separator="\t",
                    schema_overrides={"matched_entity_ids": pl.String})
    m = m.rename({m.columns[0]: "s1_id"}).join(fr_s1, on="s1_id", how="semi")
    pred = (m.with_columns(pl.col("matched_entity_ids").str.split(","))
            .explode("matched_entity_ids", empty_as_null=True).rename({"matched_entity_ids": "rec_id"})
            .filter(pl.col("rec_id").is_not_null() & (pl.col("rec_id") != "")).select(K)
            .with_columns(in_pred=pl.lit(True)))
    frp = (b1p.join(pred, on=K, how="left").with_columns(pl.col("in_pred").fill_null(False))
           .with_columns(y_pseudo=pl.when((pl.col("p") >= POS_P) & pl.col("in_pred")).then(pl.lit(1, pl.Int8))
                         .when(pl.col("p") <= NEG_P).then(pl.lit(0, pl.Int8)).otherwise(pl.lit(None, pl.Int8))))
    n_fr_test = te.filter(pl.col("country") == "France").height
    assert frp.height == n_fr_test and pred.join(b1p, on=K, how="anti").height == 0
    info = {"test_France_pairs": n_fr_test, "b1_prediction_pairs": pred.height,
            "pos_all": int((frp["y_pseudo"] == 1).sum()), "neg_all": int((frp["y_pseudo"] == 0).sum()),
            "p_ge_098_not_in_B1_prediction": int(((frp["p"] >= POS_P) & ~frp["in_pred"]).sum()),
            "p_between_thresholds": int(frp["y_pseudo"].null_count())}
    te = (te.join(frp.select(*K, "y_pseudo"), on=K, how="left", maintain_order="left")
          .join(fr_fold, on="s1_id", how="left", maintain_order="left"))
    del b1p, m, pred, frp, ts1c
    te = te.with_columns(split=pl.lit("test"), ns=pl.lit("test"), y=pl.lit(None, pl.Int8),
                         fold=pl.col("fr_fold"),
                         group=pl.when(pl.col("country") == "France").then(
                             pl.when(pl.col("fr_fold").is_between(1, 2)).then(pl.lit("A"))
                             .when(pl.col("fr_fold").is_between(3, 4)).then(pl.lit("B")).otherwise(pl.lit("-")))
                         .otherwise(pl.lit("-"))).drop("fr_fold")
    assert te.filter(pl.col("country") == "France")["fold"].null_count() == 0
    te = te.with_columns(train_ok=(pl.col("country") == "France") & pl.col("group").is_in(["A", "B"])
                         & pl.col("y_pseudo").is_not_null())
    grp = (pl.when(pl.col("fold").is_between(1, 2)).then(pl.lit("A"))
           .when(pl.col("fold").is_between(3, 4)).then(pl.lit("B")).otherwise(pl.lit("-")))
    sy_parts = []
    for u in FR_UNIVERSES:
        r = pl.read_parquet(CACHE / "fr/ovh" / u / "rows.parquet", columns=K + ["y", "fold"])
        assert r.select(K).unique().height == r.height
        r = r.with_columns(split=pl.lit("syn"), source=pl.lit(u), ns=pl.lit(u), country=pl.lit("France"),
                           y=pl.col("y").cast(pl.Int8), fold=pl.col("fold").cast(pl.Int8),
                           y_pseudo=pl.lit(None, pl.Int8)).with_columns(group=grp,
                                                                        train_ok=pl.col("fold").is_between(1, 4))
        chk = r.select("s1_id", "fold").unique().join(fr_fold, on="s1_id", how="left")
        assert chk["fr_fold"].null_count() == 0 and int((chk["fold"] != chk["fr_fold"]).sum()) == 0
        sy_parts.append(r)
    sy = pl.concat(sy_parts)
    del sy_parts
    cols = ["split", "source", "ns", "s1_id", "rec_id", "country", "fold", "group", "y", "y_pseudo", "train_ok"]

    def enum(d: pl.DataFrame) -> pl.DataFrame:
        return d.select(cols).with_columns([pl.col(c).cast(t) for c, t in ENUMS.items()])

    allp = pl.concat([enum(tr), enum(va), enum(te), enum(sy)])
    info.update(train=tr.height, val=va.height, test=te.height, syn=sy.height)
    del tr, va, te, sy
    gc.collect()
    allp = allp.with_row_index("pair_id").with_columns(pl.col("pair_id").cast(pl.Int64))
    # qid: one per real S1 entity (train/val S1 in the training namespace; test + synthetic S1 = real test S1)
    allp = allp.with_columns(qns=pl.when(pl.col("split").is_in(["train", "val"])).then(pl.lit(0, pl.Int8))
                             .otherwise(pl.lit(1, pl.Int8)))
    q = allp.select("qns", "s1_id").unique().sort("qns", "s1_id").with_row_index("qid").with_columns(
        pl.col("qid").cast(pl.Int32))
    allp = allp.join(q, on=["qns", "s1_id"], how="left", maintain_order="left").drop("qns")
    info["queries"] = q.height
    info["s1_id_in_both_train_and_test"] = q.group_by("s1_id").len().filter(pl.col("len") > 1).height
    for src in E_SOURCE.categories.to_list():
        x = allp.filter(pl.col("source") == src).select(pl.struct(K).is_duplicated().any()).item()
        assert not x, f"duplicate pair key in {src}"
    allp.write_parquet(out)
    info_f.write_text(json.dumps(info, indent=1))
    say("meta written", allp.height, info)
    return info


def stage_ent(tmp: Path):
    for ns in NS:
        out = tmp / f"ent_{ns}.parquet"
        if out.exists():
            say(f"ent {ns}: exists")
            continue
        sub = pl.scan_parquet(tmp / "meta.parquet").filter(pl.col("ns") == ns)
        ids = pl.concat([sub.select(pl.col("s1_id").alias("eid")).collect(),
                         sub.select(pl.col("rec_id").alias("eid")).collect()]).unique()
        parts = []
        for f in ns_files(ns):
            parts.append(pl.scan_parquet(f).select(pl.col("entity_id").alias("eid"), txt().alias("text"))
                         .join(ids.lazy(), on="eid", how="semi").collect())
        e = pl.concat(parts)
        del parts
        assert e["eid"].n_unique() == e.height, f"duplicate entity ids in {ns}"
        assert e.height == ids.height, f"{ns}: {ids.height - e.height} entity ids without text"
        e = e.with_columns(h=pl.col("text").hash(seed=HSEED))
        e.write_parquet(out)
        say(f"ent {ns}: {e.height:,} entities")
        del e, ids
        gc.collect()


def stage_texts(tmp: Path) -> int:
    out_t = OUT / "texts.parquet"
    out_h = tmp / "hmap.parquet"
    if out_t.exists() and out_h.exists():
        say("texts: exist")
        return pl.scan_parquet(out_t).select(pl.len()).collect().item()
    u = (pl.scan_parquet([str(tmp / f"ent_{ns}.parquet") for ns in NS]).select("h", "text")
         .unique(subset="h", keep="any").collect(engine="streaming").sort("text"))  # text order: compresses well
    u = u.with_row_index("text_id").with_columns(pl.col("text_id").cast(pl.Int32))
    say(f"texts: {u.height:,} unique hashes")
    # collision check: every entity text equals the text kept for its hash
    for ns in NS:
        e = pl.read_parquet(tmp / f"ent_{ns}.parquet", columns=["h", "text"])
        bad = e.join(u.select("h", pl.col("text").alias("t2")), on="h", how="left").filter(
            pl.col("t2").is_null() | (pl.col("t2") != pl.col("text"))).height
        assert bad == 0, f"{ns}: {bad} hash collisions"
        del e
        gc.collect()
    u.select("text_id", "text").write_parquet(out_t, compression="zstd", compression_level=9,
                                              row_group_size=1_000_000)
    u.select("h", "text_id").write_parquet(out_h)
    n = u.height
    del u
    gc.collect()
    return n


def stage_pairs(tmp: Path, info: dict) -> dict:
    hmap = pl.read_parquet(tmp / "hmap.parquet")
    emap = {}
    for ns in NS:
        emap[ns] = (pl.read_parquet(tmp / f"ent_{ns}.parquet", columns=["eid", "h"])
                    .join(hmap, on="h", how="left").select("eid", "text_id"))
        assert emap[ns]["text_id"].null_count() == 0
    del hmap
    gc.collect()
    keep = ["pair_id", "s1_id", "rec_id", "a_text_id", "b_text_id", "qid", "y", "y_pseudo", "train_ok", "group",
            "fold", "split", "source", "country"]

    def with_text(d: pl.DataFrame) -> pl.DataFrame:
        parts = []
        for ns in d["ns"].unique().sort().to_list():
            x = d.filter(pl.col("ns") == ns)
            x = (x.join(emap[ns].rename({"eid": "s1_id", "text_id": "a_text_id"}), on="s1_id", how="left",
                        maintain_order="left")
                 .join(emap[ns].rename({"eid": "rec_id", "text_id": "b_text_id"}), on="rec_id", how="left",
                       maintain_order="left"))
            assert x["a_text_id"].null_count() == 0 and x["b_text_id"].null_count() == 0
            parts.append(x)
        return pl.concat(parts).sort("pair_id")

    stats = {}
    meta = tmp / "meta.parquet"
    # France training filters need syn + test France together
    fr = with_text(pl.scan_parquet(meta).filter(pl.col("country") == "France").collect())
    v2key = fr.filter(pl.col("source") == "syn_FR_v2").select("a_text_id", "b_text_id").unique()
    b1_dup = (fr.filter((pl.col("source") == "syn_FR_b1") & pl.col("train_ok"))
              .join(v2key, on=["a_text_id", "b_text_id"], how="semi").select("pair_id"))
    fr = fr.with_columns(train_ok=pl.col("train_ok") & ~pl.col("pair_id").is_in(b1_dup["pair_id"].implode()))
    fr_tr = fr.filter(pl.col("train_ok")).with_columns(lab=pl.coalesce("y", "y_pseudo"))
    conf = fr_tr.group_by("a_text_id", "b_text_id").agg(nl=pl.col("lab").n_unique()).filter(pl.col("nl") > 1)
    conf_ids = fr_tr.join(conf, on=["a_text_id", "b_text_id"], how="semi").select("pair_id")
    fr = fr.with_columns(train_ok=pl.col("train_ok") & ~pl.col("pair_id").is_in(conf_ids["pair_id"].implode()))
    stats["syn_FR_b1_pairs_duplicating_syn_FR_v2_not_trained"] = b1_dup.height
    stats["france_label_conflict_pairs_not_trained"] = conf_ids.height
    ps = fr.filter(pl.col("source") == "test_France")
    stats["pseudo_pos_trained"] = int(((ps["y_pseudo"] == 1) & ps["train_ok"]).sum())
    stats["pseudo_neg_trained"] = int(((ps["y_pseudo"] == 0) & ps["train_ok"]).sum())
    stats["pseudo_fold0_s1_pairs_not_trained"] = int((ps["y_pseudo"].is_not_null() & (ps["group"] == "-")).sum())
    stats["pseudo_pos_rate_trained"] = stats["pseudo_pos_trained"] / max(
        1, stats["pseudo_pos_trained"] + stats["pseudo_neg_trained"])
    stats["pseudo_s1_trained"] = ps.filter(pl.col("train_ok"))["s1_id"].n_unique()
    del ps, fr_tr, conf, v2key
    rows = {}
    agg = []
    for sp in ("train", "val", "test", "syn"):
        if sp == "syn":
            d = fr.filter(pl.col("split") == "syn")
        elif sp == "test":
            d = pl.concat([with_text(pl.scan_parquet(meta).filter((pl.col("split") == "test")
                                                                  & (pl.col("country") != "France")).collect()),
                           fr.filter(pl.col("split") == "test")]).sort("pair_id")
        else:
            d = with_text(pl.scan_parquet(meta).filter(pl.col("split") == sp).collect())
        d = d.select(keep).with_columns([pl.col(c).cast(pl.String) for c in ENUMS if c in keep])
        f = OUT / f"pairs_{sp}.parquet"
        d.write_parquet(f, compression="zstd", compression_level=9, row_group_size=1_000_000)
        rows[f.name] = d.height
        agg.append(d.with_columns(lab=pl.coalesce("y", "y_pseudo"))
                   .group_by("split", "source", "group").agg(
                       rows=pl.len(), train_rows=pl.col("train_ok").sum(), queries=pl.col("qid").n_unique(),
                       pos_rate=pl.col("lab").cast(pl.Float64).mean(),
                       pos_rate_train=pl.col("lab").filter(pl.col("train_ok")).cast(pl.Float64).mean()))
        say(f"wrote {f} {d.height:,}")
        del d
        gc.collect()
    by = pl.concat(agg).sort("split", "source", "group")
    stats["by_split_source_group"] = by.to_dicts()
    tg = by.filter(pl.col("train_rows") > 0).group_by("group").agg(pl.col("train_rows").sum()).sort("group")
    stats["train_rows_per_group"] = dict(zip(tg["group"].to_list(), tg["train_rows"].to_list()))
    say(by)
    return {"rows": rows, **stats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", default="data_cache/cexl/tmp")
    a = ap.parse_args()
    tmp = Path(a.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    info = stage_meta(tmp)
    gc.collect()
    stage_ent(tmp)
    n_texts = stage_texts(tmp)
    st = stage_pairs(tmp, info)
    sha = {}
    for f in sorted(OUT.glob("*.parquet")):
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for blk in iter(lambda: fh.read(1 << 24), b""):
                h.update(blk)
        sha[f.name] = {"sha256": h.hexdigest(), "bytes": f.stat().st_size,
                       "rows": st["rows"].get(f.name, n_texts if f.name == "texts.parquet" else None)}
    pseudo = {"pos_threshold": POS_P, "neg_threshold": NEG_P,
              **{k: info[k] for k in ("test_France_pairs", "b1_prediction_pairs", "pos_all", "neg_all",
                                      "p_ge_098_not_in_B1_prediction", "p_between_thresholds")},
              "pos_trained": st["pseudo_pos_trained"], "neg_trained": st["pseudo_neg_trained"],
              "pos_rate_trained": st["pseudo_pos_rate_trained"], "s1_trained": st["pseudo_s1_trained"],
              "fold0_s1_pairs_not_trained": st["pseudo_fold0_s1_pairs_not_trained"]}
    man = {"built": _dt.datetime.now().isoformat(timespec="seconds"),
           "pairs": sum(st["rows"].values()), "texts": n_texts, "queries": info["queries"],
           "s1_id_in_both_train_and_test": info["s1_id_in_both_train_and_test"],
           "pseudo": pseudo,
           "syn_FR_b1_pairs_duplicating_syn_FR_v2_not_trained": st["syn_FR_b1_pairs_duplicating_syn_FR_v2_not_trained"],
           "france_label_conflict_pairs_not_trained": st["france_label_conflict_pairs_not_trained"],
           "train_rows_per_group": st["train_rows_per_group"],
           "by_split_source_group": st["by_split_source_group"], "files": sha,
           "build_sec": round(time.time() - t0, 1)}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1, default=str), encoding="utf-8")
    log_line("step 3b build package data (cloud_ce_xl/tools/build_data.py, low-memory stages)", "OK",
             f"pairs={man['pairs']:,}; texts={n_texts:,}; queries={info['queries']:,}; train rows per group="
             f"{st['train_rows_per_group']}; pseudo all pos={pseudo['pos_all']:,} neg={pseudo['neg_all']:,}; "
             f"trained pos={pseudo['pos_trained']:,} neg={pseudo['neg_trained']:,} "
             f"pos_rate={pseudo['pos_rate_trained']:.4f} S1={pseudo['s1_trained']:,}; fold-0 pseudo not trained="
             f"{pseudo['fold0_s1_pairs_not_trained']:,}; b1 dup of v2 not trained="
             f"{man['syn_FR_b1_pairs_duplicating_syn_FR_v2_not_trained']:,}; France label conflicts not trained="
             f"{man['france_label_conflict_pairs_not_trained']:,}; data bytes="
             f"{sum(v['bytes'] for v in sha.values()):,}; {time.time() - t0:.0f}s")
    say("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
