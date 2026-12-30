"""Build the data/ folder of the cloud cross-encoder package v2 (run LOCALLY, from the project root).

  python cloud_ce_xl_v2/tools/build_data.py [--v1 cloud_ce_xl/data] [--tmp <scratch dir>]
      -> cloud_ce_xl_v2/data/{texts,pairs_train,pairs_val,pairs_test,pairs_syn}.parquet + manifest.json

v2 = v1's data (cloud_ce_xl/data: 22,378,107 pairs, pair_id 0..22,378,106; 23,781,596 texts, text_id 0..23,781,595)
     + the t01 extra candidate pairs (eda_outputs/13_recall_t01.md) as SCORE-ONLY rows.

Every v1 row is copied unchanged (same pair_id, a_text_id / b_text_id, qid, y, y_pseudo, train_ok, group, fold, split,
source, country) and gets the new column extra = False.  The training frame of ce_train.py (train_ok & group == G)
and its 3% held-out slice (drawn over the qids of that frame) are therefore identical to v1: the v2 models are the v1
recipe, only the scored set is wider.

Extras (extra = True, train_ok = False; pair_id continues after 22,378,106 in the order train, val, test):
  train  data_cache/t01/extra_pairs_train.parquet (1,777,069; folds 1-4, y = real label).  group A = folds 1-2,
         B = folds 3-4 (checked against the v1 fold / group of the same S1).  ce_train.py's `oof` split of model G
         = split in (train, syn) & group == other(G), so the fold 1-2 extras are scored by model B and the fold 3-4
         extras by model A: the same out-of-fold rule as the v1 training rows.
  val    data_cache/t01/extra_pairs_val.parquet (443,230; fold 0, y real): split val, scored by both models.
  test   data_cache/t01/extra_pairs_test.parquet (1,724,385: US 484,522, India 1,022,832, France 217,031): split
         test, y / y_pseudo null.  France rows carry the France S1 fold and group of v1 (fold 1-2 -> A, 3-4 -> B,
         0 -> '-') so the import scores them with the other group's model, as v1 does for test France.
  Every extra S1 already has v1 pairs (the pruner's top-1 rule keeps every query at t03), so qid / fold / country /
  group are taken from v1 and no new query is created.  No extra pair is a v1 pair (checked per split).
Texts: text = business_name + " | " + business_address (nulls -> ""), exactly as v1.  An entity of an extra pair gets
v1's text_id when its text is already in v1's texts.parquet (checked: wherever the entity itself appears in a v1 pair
of the same namespace, the id is v1's); new texts get ids after 23,781,595 (deduplicated across the train and test
namespaces).  texts.parquet = v1's rows unchanged + the new rows.
Manifest: v1's protocol numbers (pseudo labels, train rows per group: asserted equal) + an "extra" block + per-group
work counts + sha256 of the 5 files.  Log: eda_outputs/13_t01_prep.log (one line).  Threads: POLARS_MAX_THREADS (8).
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "8")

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
T01 = CACHE / "t01"
HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "data"
LOG = ROOT / "eda_outputs" / "13_t01_prep.log"
K = ["s1_id", "rec_id"]
COLS = ["pair_id", "s1_id", "rec_id", "a_text_id", "b_text_id", "qid", "y", "y_pseudo", "train_ok", "group", "fold",
        "split", "source", "country"]
COLS2 = [*COLS, "extra"]
SCHEMA = {"pair_id": pl.Int64, "s1_id": pl.String, "rec_id": pl.String, "a_text_id": pl.Int32, "b_text_id": pl.Int32,
          "qid": pl.Int32, "y": pl.Int8, "y_pseudo": pl.Int8, "train_ok": pl.Boolean, "group": pl.String,
          "fold": pl.Int8, "split": pl.String, "source": pl.String, "country": pl.String, "extra": pl.Boolean}
SPLITS = ("train", "val", "test", "syn")
NS = ("train", "test")


def say(*a):
    try:
        import psutil
        rss = f" rss={psutil.Process().memory_info().rss / 1e9:.1f}G"
    except Exception:  # noqa: BLE001
        rss = ""
    print(f"[{_dt.datetime.now():%H:%M:%S}{rss}]", *a, flush=True)


def log_line(step: str, status: str, nums: str):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{_dt.datetime.now():%Y-%m-%d %H:%M:%S} | {step} | {status} | {nums}\n")


def txt() -> pl.Expr:
    return pl.col("business_name").fill_null("") + pl.lit(" | ") + pl.col("business_address").fill_null("")


def ns_files(ns: str) -> list[Path]:
    return [CACHE / f"{ns}_s{s}.parquet" for s in (1, 2, 3)]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def v1_cols(v1: Path, sp: str, cols: list[str]) -> pl.DataFrame:
    return pl.read_parquet(v1 / f"pairs_{sp}.parquet", columns=cols)


# ------------------------------------------------------------------------------------------- 1. extras meta (no texts)
def stage_meta(tmp: Path, v1: Path) -> dict:
    out, info_f = tmp / "extras_meta.parquet", tmp / "extras_info.json"
    if out.exists() and info_f.exists():
        say("extras meta: exists")
        return json.loads(info_f.read_text(encoding="utf-8"))
    man1 = json.loads((v1 / "manifest.json").read_text(encoding="utf-8"))
    n1 = int(man1["pairs"])
    info: dict = {"v1_pairs": n1, "v1_built": man1["built"]}
    parts = []

    # ---- train extras: folds 1-4, real labels, group by fold; scored oof by the other group's model
    x = pl.read_parquet(T01 / "extra_pairs_train.parquet", columns=[*K, "fold", "y", "universe"])
    assert x.select(K).unique().height == x.height, "duplicate train extra"
    v1tr = v1_cols(v1, "train", [*K, "qid", "fold", "country", "group"])
    assert x.join(v1tr.select(K), on=K, how="semi").height == 0, "a train extra is a v1 train pair"
    q = v1tr.select("s1_id", "qid", vfold="fold", vcountry="country", vgroup="group").unique()
    assert q["s1_id"].n_unique() == q.height, "v1 train: an S1 with two (qid, fold, country, group)"
    del v1tr
    x = x.join(q, on="s1_id", how="left", maintain_order="left")
    assert x["qid"].null_count() == 0, "a train extra S1 without v1 pairs"
    x = x.with_columns(country=pl.when(pl.col("universe") == "IN").then(pl.lit("India")).otherwise(pl.lit("US")),
                       group=pl.when(pl.col("fold") <= 2).then(pl.lit("A")).otherwise(pl.lit("B")),
                       fold=pl.col("fold").cast(pl.Int8))
    assert int((x["fold"] != x["vfold"]).sum()) == 0, "train extra fold != v1 fold of the S1"
    assert int((x["country"] != x["vcountry"]).sum()) == 0 and int((x["group"] != x["vgroup"]).sum()) == 0
    info["train"] = dict(rows=x.height, per_fold={str(k): int((x["fold"] == k).sum()) for k in (1, 2, 3, 4)},
                         per_group={g: int((x["group"] == g).sum()) for g in ("A", "B")},
                         pos=int(x["y"].sum()), pos_rate=float(x["y"].cast(pl.Float64).mean()),
                         queries=x["s1_id"].n_unique())
    parts.append(x.select(*K, "qid", y=pl.col("y").cast(pl.Int8), y_pseudo=pl.lit(None, pl.Int8),
                          train_ok=pl.lit(False), group=pl.col("group"), fold=pl.col("fold"),
                          split=pl.lit("train"), source=pl.lit("usin"), country=pl.col("country"),
                          ns=pl.lit("train")))
    del x, q
    gc.collect()

    # ---- val extras: fold 0, real labels, never trained on, mean(A, B)
    x = pl.read_parquet(T01 / "extra_pairs_val.parquet", columns=[*K, "fold", "y", "universe"])
    assert x.select(K).unique().height == x.height and int((x["fold"] != 0).sum()) == 0
    v1va = v1_cols(v1, "val", [*K, "qid", "country"])
    assert x.join(v1va.select(K), on=K, how="semi").height == 0, "a val extra is a v1 val pair"
    q = v1va.select("s1_id", "qid", vcountry="country").unique()
    assert q["s1_id"].n_unique() == q.height
    del v1va
    x = x.join(q, on="s1_id", how="left", maintain_order="left")
    assert x["qid"].null_count() == 0, "a val extra S1 without v1 pairs"
    x = x.with_columns(country=pl.when(pl.col("universe") == "IN").then(pl.lit("India")).otherwise(pl.lit("US")))
    assert int((x["country"] != x["vcountry"]).sum()) == 0
    info["val"] = dict(rows=x.height, pos=int(x["y"].sum()), pos_rate=float(x["y"].cast(pl.Float64).mean()),
                       queries=x["s1_id"].n_unique())
    parts.append(x.select(*K, "qid", y=pl.col("y").cast(pl.Int8), y_pseudo=pl.lit(None, pl.Int8),
                          train_ok=pl.lit(False), group=pl.lit("-"), fold=pl.lit(0, pl.Int8),
                          split=pl.lit("val"), source=pl.lit("usin"), country=pl.col("country"),
                          ns=pl.lit("train")))
    del x, q
    gc.collect()

    # ---- test extras: no labels; France rows take the France S1 fold / group of v1 (other-group scoring rule)
    x = pl.read_parquet(T01 / "extra_pairs_test.parquet", columns=[*K, "country"])
    assert x.select(K).unique().height == x.height
    v1te = v1_cols(v1, "test", [*K, "qid", "country", "fold", "group"])
    assert x.join(v1te.select(K), on=K, how="semi").height == 0, "a test extra is a v1 test pair"
    q = v1te.select("s1_id", "qid", vcountry="country", fold="fold", group="group").unique()
    assert q["s1_id"].n_unique() == q.height, "v1 test: an S1 with two (qid, country, fold, group)"
    del v1te
    x = x.join(q, on="s1_id", how="left", maintain_order="left")
    assert x["qid"].null_count() == 0, "a test extra S1 without v1 pairs"
    assert int((x["country"] != x["vcountry"]).sum()) == 0
    fr = x.filter(pl.col("country") == "France")
    assert fr["fold"].null_count() == 0 and fr["group"].is_in(["A", "B", "-"]).all()
    ff = pl.read_parquet(CACHE / "fr/ovh/syn_FR_v2/folds.parquet").select("s1_id", ffold=pl.col("fold").cast(pl.Int8))
    chk = fr.select("s1_id", "fold").unique().join(ff, on="s1_id", how="left")
    assert chk["ffold"].null_count() == 0 and int((chk["fold"] != chk["ffold"]).sum()) == 0, "France fold mismatch"
    exp_g = (pl.when(pl.col("fold").is_between(1, 2)).then(pl.lit("A"))
             .when(pl.col("fold").is_between(3, 4)).then(pl.lit("B")).otherwise(pl.lit("-")))
    assert int((fr["group"] != fr.select(exp_g.alias("g"))["g"]).sum()) == 0
    nfr = x.filter(pl.col("country") != "France")
    assert nfr["fold"].null_count() == nfr.height and int((nfr["group"] != "-").sum()) == 0
    info["test"] = dict(rows=x.height, per_country={c: int((x["country"] == c).sum()) for c in ("US", "India", "France")},
                        france_per_group={g: int((fr["group"] == g).sum()) for g in ("A", "B", "-")},
                        queries=x["s1_id"].n_unique())
    parts.append(x.select(*K, "qid", y=pl.lit(None, pl.Int8), y_pseudo=pl.lit(None, pl.Int8),
                          train_ok=pl.lit(False), group=pl.col("group"), fold=pl.col("fold"),
                          split=pl.lit("test"), source=pl.lit("test_") + pl.col("country"), country=pl.col("country"),
                          ns=pl.lit("test")))
    del x, q, fr, nfr, chk, ff
    gc.collect()

    allx = pl.concat(parts, how="vertical")
    del parts
    allx = allx.with_row_index("pair_id").with_columns((pl.col("pair_id").cast(pl.Int64) + n1).alias("pair_id"))
    for src in allx["source"].unique().to_list():
        d = allx.filter(pl.col("source") == src)
        assert d.select(K).unique().height == d.height, f"duplicate extra key in {src}"
    info.update(rows=allx.height, pair_id_first=n1, pair_id_last=n1 + allx.height - 1)
    allx.write_parquet(out)
    info_f.write_text(json.dumps(info, indent=1), encoding="utf-8")
    say("extras meta written", allx.height, info)
    return info


# ------------------------------------------------------------------------------------------- 2. texts (v1 + new)
def stage_texts(tmp: Path, v1: Path) -> dict:
    out_t, info_f = OUT / "texts.parquet", tmp / "texts_info.json"
    if out_t.exists() and info_f.exists() and all((tmp / f"emap_{ns}.parquet").exists() for ns in NS):
        say("texts: exist")
        return json.loads(info_f.read_text(encoding="utf-8"))
    t1 = pl.read_parquet(v1 / "texts.parquet")
    n1 = t1.height
    assert t1.columns == ["text_id", "text"] and t1["text_id"].dtype == pl.Int32
    assert int(t1["text_id"].min()) == 0 and int(t1["text_id"].max()) == n1 - 1 and t1["text_id"].n_unique() == n1
    assert t1["text"].n_unique() == n1, "v1 texts are not unique"
    meta = pl.scan_parquet(tmp / "extras_meta.parquet")
    ents, info = {}, {}
    for ns in NS:
        sub = meta.filter(pl.col("ns") == ns)
        ids = pl.concat([sub.select(pl.col("s1_id").alias("eid")).collect(),
                         sub.select(pl.col("rec_id").alias("eid")).collect()]).unique()
        parts = [pl.scan_parquet(f).select(pl.col("entity_id").alias("eid"), txt().alias("text"))
                 .join(ids.lazy(), on="eid", how="semi").collect() for f in ns_files(ns)]
        e = pl.concat(parts)
        del parts
        assert e["eid"].n_unique() == e.height, f"duplicate entity ids in {ns}"
        assert e.height == ids.height, f"{ns}: {ids.height - e.height} entity ids without text"
        e = e.join(t1, on="text", how="left", maintain_order="left")
        ents[ns] = e
        info[ns] = dict(entities=e.height, text_in_v1=int(e["text_id"].is_not_null().sum()))
        say(f"ent {ns}: {e.height:,} entities, {info[ns]['text_in_v1']:,} with a v1 text")
        del ids
        gc.collect()
    # new texts: deduplicated across namespaces, ids after v1's
    new = pl.concat([e.filter(pl.col("text_id").is_null()).select("text") for e in ents.values()]).unique().sort("text")
    new = new.with_row_index("text_id").with_columns((pl.col("text_id").cast(pl.Int32) + n1).alias("text_id"))
    assert new.join(t1, on="text", how="semi").height == 0
    info["new_texts"] = new.height
    info["text_id_first_new"] = n1
    for ns in NS:
        e = ents[ns]
        e = (e.join(new.rename({"text_id": "nid"}), on="text", how="left", maintain_order="left")
             .with_columns(pl.coalesce("text_id", "nid").alias("text_id")).drop("nid"))
        assert e["text_id"].null_count() == 0
        # consistency with v1: wherever the entity itself is in a v1 pair of this namespace, its id must be v1's
        sps = ("train", "val") if ns == "train" else ("test",)
        v1e = pl.concat([pl.concat([v1_cols(v1, sp, ["s1_id", "a_text_id"]).select(eid="s1_id", tid="a_text_id"),
                                    v1_cols(v1, sp, ["rec_id", "b_text_id"]).select(eid="rec_id", tid="b_text_id")])
                         .unique() for sp in sps]).unique()
        v1e = v1e.join(e.select("eid"), on="eid", how="semi")
        assert v1e["eid"].n_unique() == v1e.height, f"{ns}: a v1 entity with two text ids"
        j = e.join(v1e, on="eid", how="inner")
        bad = int((j["text_id"] != j["tid"]).sum())
        assert bad == 0, f"{ns}: {bad} entities whose v2 text id differs from v1's"
        info[ns].update(entities_in_v1_pairs=j.height, text_id_mismatch_vs_v1=bad,
                        entities_new_text=int((e["text_id"] >= n1).sum()))
        e.select("eid", "text_id").write_parquet(tmp / f"emap_{ns}.parquet")
        say(f"emap {ns}: {e.height:,} entities ({j.height:,} checked against v1 ids, 0 mismatches; "
            f"{info[ns]['entities_new_text']:,} with a new text)")
        del e, v1e, j
        ents[ns] = None
        gc.collect()
    allt = pl.concat([t1, new.select("text_id", "text")])
    assert allt.height == n1 + new.height and allt["text"].n_unique() == allt.height
    allt.write_parquet(out_t, compression="zstd", compression_level=9, row_group_size=1_000_000)
    info["texts"] = allt.height
    del allt, new
    gc.collect()
    back = pl.read_parquet(out_t)
    assert back.height == info["texts"] and back.slice(0, n1).equals(t1), "written texts differ from v1 on the v1 rows"
    del back, t1
    gc.collect()
    info_f.write_text(json.dumps(info, indent=1), encoding="utf-8")
    say(f"texts: {info['texts']:,} = v1 {n1:,} + new {info['new_texts']:,} (v1 rows unchanged, verified)")
    return info


# ------------------------------------------------------------------------------------------- 3. pair files
def stage_pairs(tmp: Path, v1: Path) -> dict:
    emap = {ns: pl.read_parquet(tmp / f"emap_{ns}.parquet") for ns in NS}
    meta = pl.read_parquet(tmp / "extras_meta.parquet")
    rows, extra_rows, agg = {}, {}, []
    for sp in SPLITS:
        base = pl.read_parquet(v1 / f"pairs_{sp}.parquet")
        assert base.columns == COLS, base.columns
        assert base["pair_id"].is_sorted() and base["pair_id"].n_unique() == base.height
        base = base.with_columns(extra=pl.lit(False))
        if sp != "syn":
            ns = "train" if sp in ("train", "val") else "test"
            x = meta.filter(pl.col("split") == sp)
            x = (x.join(emap[ns].rename({"eid": "s1_id", "text_id": "a_text_id"}), on="s1_id", how="left",
                        maintain_order="left")
                 .join(emap[ns].rename({"eid": "rec_id", "text_id": "b_text_id"}), on="rec_id", how="left",
                       maintain_order="left"))
            assert x["a_text_id"].null_count() == 0 and x["b_text_id"].null_count() == 0
            x = x.with_columns(extra=pl.lit(True)).select(COLS2)
            x = x.with_columns([pl.col(c).cast(SCHEMA[c]) for c in COLS2])
            assert x.join(base.select(K), on=K, how="semi").height == 0
            d = pl.concat([base, x], how="vertical")
            extra_rows[f"pairs_{sp}.parquet"] = x.height
            del x
        else:
            d = base
            extra_rows[f"pairs_{sp}.parquet"] = 0
        del base
        assert d.columns == COLS2 and dict(d.schema) == SCHEMA, d.schema
        assert d["pair_id"].is_sorted() and d["pair_id"].n_unique() == d.height
        assert int((d["extra"] & d["train_ok"]).sum()) == 0, "an extra row is a training row"
        f = OUT / f"pairs_{sp}.parquet"
        d.write_parquet(f, compression="zstd", compression_level=9, row_group_size=1_000_000)
        rows[f.name] = d.height
        agg.append(d.with_columns(lab=pl.coalesce("y", "y_pseudo")).group_by("split", "source", "group").agg(
            rows=pl.len(), extra_rows=pl.col("extra").sum(), train_rows=pl.col("train_ok").sum(),
            queries=pl.col("qid").n_unique(), pos_rate=pl.col("lab").cast(pl.Float64).mean(),
            pos_rate_train=pl.col("lab").filter(pl.col("train_ok")).cast(pl.Float64).mean()))
        say(f"wrote {f} {d.height:,} (extras {extra_rows[f.name]:,})")
        del d
        gc.collect()
    by = pl.concat(agg).sort("split", "source", "group")
    tg = by.filter(pl.col("train_rows") > 0).group_by("group").agg(pl.col("train_rows").sum()).sort("group")
    say(by)
    return {"rows": rows, "extra_rows": extra_rows, "by_split_source_group": by.to_dicts(),
            "train_rows_per_group": dict(zip(tg["group"].to_list(), tg["train_rows"].to_list()))}


def work_per_group() -> dict:
    """Pairs each (model, group) job trains on / scores (the counts ce_train.py's check and plan use)."""
    sc = pl.scan_parquet([str(OUT / f"pairs_{s}.parquet") for s in SPLITS])
    out = {}
    for g in ("A", "B"):
        o = "B" if g == "A" else "A"
        def n(expr):
            return sc.filter(expr).select(pl.len()).collect().item()
        oof = pl.col("split").is_in(["train", "syn"]) & (pl.col("group") == o)
        parts = {"oof": n(oof), "val": n(pl.col("split") == "val"), "test": n(pl.col("split") == "test"),
                 "synval": n((pl.col("split") == "syn") & (pl.col("fold") == 0))}
        xparts = {"oof": n(oof & pl.col("extra")), "val": n((pl.col("split") == "val") & pl.col("extra")),
                  "test": n((pl.col("split") == "test") & pl.col("extra"))}
        out[g] = {"train_rows": n(pl.col("train_ok") & (pl.col("group") == g)),
                  "score": {**parts, "total": sum(parts.values())},
                  "score_extra": {**xparts, "total": sum(xparts.values())}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", default=str(ROOT / "cloud_ce_xl" / "data"), help="v1 package data (the base)")
    ap.add_argument("--tmp", default=str(Path(os.environ.get("T01PREP_TMP", ROOT / "data_cache" / "t01" / "cexl_v2_tmp"))))
    a = ap.parse_args()
    v1, tmp = Path(a.v1), Path(a.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    man1 = json.loads((v1 / "manifest.json").read_text(encoding="utf-8"))
    info = stage_meta(tmp, v1)
    gc.collect()
    tinfo = stage_texts(tmp, v1)
    gc.collect()
    st = stage_pairs(tmp, v1)
    assert st["train_rows_per_group"] == man1["train_rows_per_group"], (st["train_rows_per_group"],
                                                                         man1["train_rows_per_group"])
    assert sum(st["rows"].values()) == man1["pairs"] + info["rows"]
    work = work_per_group()
    sha = {}
    for f in sorted(OUT.glob("*.parquet")):
        sha[f.name] = {"sha256": sha256(f), "bytes": f.stat().st_size,
                       "rows": st["rows"].get(f.name, tinfo["texts"] if f.name == "texts.parquet" else None)}
    extra = {"train": info["train"], "val": info["val"], "test": info["test"], "rows": info["rows"],
             "pair_id_first": info["pair_id_first"], "pair_id_last": info["pair_id_last"],
             "text_id_first_new": tinfo["text_id_first_new"], "new_texts": tinfo["new_texts"],
             "entities": {ns: tinfo[ns] for ns in NS}, "rows_per_file": st["extra_rows"],
             "source_files": {s: f"data_cache/t01/extra_pairs_{s}.parquet" for s in ("train", "val", "test")}}
    man = {"built": _dt.datetime.now().isoformat(timespec="seconds"), "version": 2, "package": "cloud_ce_xl_v2",
           "v1": {"built": man1["built"], "pairs": man1["pairs"], "texts": man1["texts"],
                  "files": {k: v["sha256"] for k, v in man1["files"].items()}},
           "pairs": sum(st["rows"].values()), "texts": tinfo["texts"], "queries": man1["queries"],
           "s1_id_in_both_train_and_test": man1["s1_id_in_both_train_and_test"],
           "pseudo": man1["pseudo"],
           "syn_FR_b1_pairs_duplicating_syn_FR_v2_not_trained": man1["syn_FR_b1_pairs_duplicating_syn_FR_v2_not_trained"],
           "france_label_conflict_pairs_not_trained": man1["france_label_conflict_pairs_not_trained"],
           "train_rows_per_group": st["train_rows_per_group"],
           "extra": extra, "work_per_group": work,
           "by_split_source_group": st["by_split_source_group"], "files": sha,
           "build_sec": round(time.time() - t0, 1)}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1, default=str), encoding="utf-8")
    nums = (f"pairs={man['pairs']:,} (v1 {man1['pairs']:,} + extras {info['rows']:,}: train {info['train']['rows']:,} "
            f"val {info['val']['rows']:,} test {info['test']['rows']:,} {info['test']['per_country']}); texts="
            f"{man['texts']:,} (new {tinfo['new_texts']:,}); train rows per group={st['train_rows_per_group']} (= v1); "
            f"score per group A={work['A']['score']['total']:,} (extras {work['A']['score_extra']['total']:,}) "
            f"B={work['B']['score']['total']:,} (extras {work['B']['score_extra']['total']:,}); data bytes="
            f"{sum(v['bytes'] for v in sha.values()):,}; {time.time() - t0:.0f}s")
    log_line("C.1 build cloud_ce_xl_v2/data (tools/build_data.py: v1 pairs + t01 extras as score-only rows)", "OK", nums)
    say("done", nums)


if __name__ == "__main__":
    sys.exit(main())
