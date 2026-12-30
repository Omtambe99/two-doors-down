"""Import the cloud_ce_xl_v2 results (xlm-roberta-large = tag xlmr, trained with the v1 recipe, scoring v1's pairs +
the 3,944,684 score-only t01 extras) into the pipeline: the t01 twin of data_cache/cexl/ce_extra_cexl.parquet.

  1. put the zips brought back from the two boxes into data_cache/cexl/t01/incoming/:
       results_xlmr_A.zip  (account 1, group A)      results_xlmr_B.zip  (account 2, group B)
  2. python -m src.v1.cexl_import_v2    [--root data_cache/cexl/t01] [--pairs cloud_ce_xl_v2/data] [--tags xlmr]
                                        [--t01 data_cache/t01/ce_extra_t01.parquet] [--col cexl] [--allow-partial]

Each zip is checked (results_<G>.json complete, built from the same package data as cloud_ce_xl_v2/data) and extracted
to <root>/runs/<tag>/ (src/v1/cexl_import.unpack, unchanged).  A model is imported when both groups are there.

Score assignment = the v1 rules of src/v1/cexl_import.py (its add_model is reused, so the rule is the same code):
  train rows (folds 1-4, t03 pairs AND train extras)    the OTHER group's model (group A rows <- model B, B <- A)
  val (fold 0, t03 pairs and val extras), test US/India mean of model A and model B
  synthetic France folds 1-4 / fold 0                   the other group's model / mean of A and B
  test France (t03 pairs and extras)                    S1 of group A -> model B, group B -> model A, fold 0 -> mean
<col>_gap_q = max <col> over the query's pairs IN THAT FILE - <col> (over s1_id; France tables over (source, s1_id)),
so the gap of a test query differs between the t03-test and the t01-test files where an extra is the query maximum.

Outputs in --root (default data_cache/cexl/t01/; feature name xlmr -> cexl, or --col):
  ce_extra_cexl_t01.parquet        s1_id, rec_id, cexl, cexl_gap_q for EXACTLY the key set of data_cache/t01/
                                   ce_extra_t01.parquet (21,778,212 rows = v1's 19,557,913 t03 pairs incl. test France
                                   + 1,777,069 train extras + 443,230 val extras; test rows at t03; asserted), gap over
                                   that set.  Same schema as the weights-scorer output (task W).  V12_EXTRA hook:
                                   --extra data_cache/t01/ce_extra_t01.parquet,data_cache/cexl/t01/ce_extra_cexl_t01.parquet
  ce_extra_cexl_t01_testx.parquet  the 1,724,385 test extras (US, India, France): s1_id, rec_id, cexl, cexl_gap_q over
                                   the t01 TEST set (t03 test pairs + extras), for the test path at thr 0.01
  ce_extra_cexl_t01all.parquet     all 23,502,597 t01 pairs (the file above + the test extras), gap over the full t01
                                   set (the gap of a test row differs from ce_extra_cexl_t01 only where an extra is
                                   its query's maximum)
  ce_extra_cexl_v2_t03.parquet     v1's 19,557,913 keys with the v2 models' scores, gap over the t03 set (a drop-in
                                   for data_cache/cexl/ce_extra_cexl.parquet; compared with v1's scores in the results)
  france_cexl.parquet, cexl_syn_FR_v2.parquet, cexl_syn_FR_b1.parquet, cexl_test_France.parquet
                                   the v1 France tables (syn_FR_v2, syn_FR_b1, test France t03 pairs; the formats of
                                   cexl_import.py) from the v2 models
  france_cexl_test_extras.parquet  the 217,031 France test extras: source, s1_id, rec_id, fold, group, y, y_pseudo,
                                   cexl_A, cexl_B, cexl, cexl_gap_q over the t01 France test set
  cexl_test_France_t01.parquet     all 1,701,726 t01 France test pairs (t03 + extras): s1_id, rec_id, cexl, cexl_gap_q
                                   over the t01 set
  cexl_import_v2_results.json      coverage per split / country / extra, AUC of cexl vs ce2 (data_cache/t01/
                                   ce_extra_t01.parquet) on the same rows, v2-vs-v1 comparison on the t03 keys,
                                   training summaries
  cexl_import_v2.log               one line per run (also one line in eda_outputs/13_t01_prep.log)
--allow-partial (smoke runs): keeps only the pairs that have their score(s), accepts incomplete zips and key sets that
are subsets of the full ones.  Threads: POLARS_MAX_THREADS (6).
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "6")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v1 import cexl_import as CI  # noqa: E402  (unpack, read_scores, add_model, auc, col_of: the v1 code)

K = ["s1_id", "rec_id"]
META2 = ["pair_id", "s1_id", "rec_id", "split", "source", "group", "fold", "y", "y_pseudo", "country", "extra"]
FR_SOURCES = CI.FR_SOURCES
say = CI.say
PREP_LOG = ROOT / "eda_outputs" / "13_t01_prep.log"


def with_gap(d: pl.DataFrame, col: str, over: list[str]) -> pl.DataFrame:
    return d.with_columns((pl.col(col).max().over(over) - pl.col(col)).cast(pl.Float32).alias(f"{col}_gap_q"))


def auc_by(d: pl.DataFrame, keys: list[str], col: str, lab: str = "y", extra_cols: tuple[str, ...] = ()) -> dict:
    out = {}
    dd = d.filter(pl.col(lab).is_not_null() & pl.col(col).is_not_null())
    for kv, g in dd.group_by(keys, maintain_order=True):
        name = "_".join(str(v) for v in kv)
        r = dict(n=g.height, pos=int(g[lab].sum()), **{f"auc_{col}": CI.auc(g[lab].to_numpy(), g[col].to_numpy())})
        for c in extra_cols:
            if c in g.columns:
                gg = g.filter(pl.col(c).is_not_null())
                r[f"auc_{c}"] = CI.auc(gg[lab].to_numpy(), gg[c].to_numpy()) if gg.height else None
                r[f"n_{c}"] = gg.height
        out[name] = r
    return dict(sorted(out.items()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data_cache" / "cexl" / "t01"), help="output folder")
    ap.add_argument("--incoming", default="", help="folder with results_<tag>_<G>.zip (default <root>/incoming)")
    ap.add_argument("--pairs", default=str(ROOT / "cloud_ce_xl_v2" / "data"))
    ap.add_argument("--t01", default=str(ROOT / "data_cache" / "t01" / "ce_extra_t01.parquet"),
                    help="ce2 table of the t01 key set: key-set check + AUC comparison")
    ap.add_argument("--v1-cexl", default=str(ROOT / "data_cache" / "cexl" / "ce_extra_cexl.parquet"),
                    help="v1 xlm-roberta scores on the t03 keys: v2-vs-v1 comparison")
    ap.add_argument("--tags", default="", help="models to import (default: every tag under <root>/runs)")
    ap.add_argument("--col", default="", help="feature name for a single imported tag (default: by tag, xlmr -> cexl)")
    ap.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()
    root, pdir = Path(a.root), Path(a.pairs)
    incoming = Path(a.incoming) if a.incoming else root / "incoming"
    runs = root / "runs"
    for d in (root, incoming, runs):
        d.mkdir(parents=True, exist_ok=True)
    man = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
    assert man.get("version") == 2 and man.get("extra", {}).get("rows", 0) > 0, f"{pdir} is not cloud_ce_xl_v2 data"
    assert man["s1_id_in_both_train_and_test"] == 0
    res: dict = {"root": str(root), "pairs": str(pdir), "data_built": man["built"], "data_pairs": man["pairs"],
                 "allow_partial": a.allow_partial, "unpacked": CI.unpack(incoming, runs, man, a.allow_partial),
                 "models": {}}
    tags = [t for t in a.tags.split(",") if t] if a.tags else sorted(
        (p.name for p in runs.iterdir() if (p / "scores").is_dir()),
        key=lambda t: (CI.ORDER.index(t) if t in CI.ORDER else len(CI.ORDER), t))
    ready: dict[str, dict] = {}
    for tag in tags:
        sc, miss = CI.read_scores(runs / tag / "scores", a.allow_partial)
        if miss and not a.allow_partial:
            say(f"{tag}: NOT imported, missing {miss} (bring back both results_{tag}_A.zip and results_{tag}_B.zip)")
            res["models"][tag] = dict(imported=False, missing=miss)
            continue
        if sc:
            ready[tag] = sc
    if not ready:
        say("nothing to import: put results_<tag>_<A|B>.zip into " + str(incoming))
        (root / "cexl_import_v2_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        return 1
    if a.col:
        assert len(ready) == 1, "--col needs exactly one imported tag"
        cols = {t: a.col for t in ready}
    else:
        cols = {t: CI.col_of(t) for t in ready}
    say(f"importing {', '.join(f'{t} -> {c}' for t, c in cols.items())} from {pdir} ({man['pairs']:,} pairs, "
        f"{man['extra']['rows']:,} extras)")

    # ---- meta of every US/India pair + test France (the rows of ce_extra_*): t03 pairs and extras
    meta = pl.concat([pl.read_parquet(pdir / f"pairs_{s}.parquet", columns=META2) for s in ("train", "val", "test")])
    n_meta = meta.height
    t01_path, v1_path = Path(a.t01), Path(a.v1_cexl)
    t01 = pl.read_parquet(t01_path, columns=[*K, "ce"]) if t01_path.exists() else None
    key01 = pl.col("extra").not_() | pl.col("split").is_in(["train", "val"])     # = the ce_extra_t01 key set
    if t01 is not None and not a.allow_partial:
        m01 = meta.filter(key01).select(K)
        d1, d2 = m01.join(t01, on=K, how="anti").height, t01.select(K).join(m01, on=K, how="anti").height
        assert d1 == 0 and d2 == 0 and m01.height == t01.height, f"t01 key set != {t01_path} ({d1} / {d2} missing)"
        res["key_check_vs_ce_extra_t01"] = dict(rows=m01.height, identical_key_set=True)
        del m01
    for tag, sc in ready.items():
        c = cols[tag]
        r = res["models"].setdefault(tag, {})
        r.update(imported=True, col=c)
        x = CI.add_model(meta, sc, c, ["s1_id"]).drop(f"{c}_gap_q")      # v1 rule; gaps computed per file below
        r["coverage_usin"] = x.group_by("split", "country", "extra").agg(
            rows=pl.len(), covered=pl.col(c).is_not_null().sum()).sort("split", "country", "extra").to_dicts()
        if not a.allow_partial:
            assert x[c].null_count() == 0, f"{tag}: {x[c].null_count()} pairs without a score"
        else:
            x = x.filter(pl.col(c).is_not_null())
        assert int(x[c].is_nan().sum()) == 0
        # (1) the spec file: exactly the ce_extra_t01 key set, gap over that set
        f01 = with_gap(x.filter(key01), c, ["s1_id"])
        if t01 is not None:
            nin = f01.select(K).join(t01, on=K, how="anti").height
            assert nin == 0, f"{tag}: {nin} pairs of the t01 file are not in {t01_path}"
            if not a.allow_partial:
                assert f01.height == t01.height
        out01 = f01.select(*K, c, f"{c}_gap_q")
        out01.write_parquet(root / f"ce_extra_{c}_t01.parquet")
        r["ce_extra_t01_rows"] = out01.height
        say(f"wrote {root / f'ce_extra_{c}_t01.parquet'} ({out01.height:,} rows; key set of {t01_path.name})")
        # (2) all t01 pairs incl. the test extras, gap over the full t01 set; (3) the test extras alone
        fall = with_gap(x, c, ["s1_id"])
        fall.select(*K, c, f"{c}_gap_q").write_parquet(root / f"ce_extra_{c}_t01all.parquet")
        ftx = fall.filter(pl.col("extra") & (pl.col("split") == "test")).select(*K, c, f"{c}_gap_q")
        ftx.write_parquet(root / f"ce_extra_{c}_t01_testx.parquet")
        r["ce_extra_t01all_rows"] = fall.height
        r["ce_extra_t01_testx_rows"] = ftx.height
        j = f01.filter(pl.col("split") == "test").select(*K, g03=f"{c}_gap_q").join(
            fall.select(*K, g01=f"{c}_gap_q"), on=K, how="inner")
        r["test_t03_rows_gap_changed_by_test_extras"] = int((j["g01"] != j["g03"]).sum())
        r["test_extras_query_max"] = int((ftx[f"{c}_gap_q"] == 0).sum())
        say(f"wrote {root / f'ce_extra_{c}_t01all.parquet'} ({fall.height:,}) + ce_extra_{c}_t01_testx.parquet "
            f"({ftx.height:,} test extras, {r['test_extras_query_max']:,} are their query's maximum; "
            f"{r['test_t03_rows_gap_changed_by_test_extras']:,} t03 test rows get a larger gap)")
        del j, ftx, fall
        # (4) the t03 keys with the v2 scores, gap over the t03 set; compare with v1's cexl
        f03 = with_gap(x.filter(~pl.col("extra")), c, ["s1_id"]).select(*K, c, f"{c}_gap_q")
        f03.write_parquet(root / f"ce_extra_{c}_v2_t03.parquet")
        r["ce_extra_v2_t03_rows"] = f03.height
        if v1_path.exists():
            v1 = pl.read_parquet(v1_path, columns=[*K, "cexl", "cexl_gap_q"]).rename(
                {"cexl": "v1", "cexl_gap_q": "v1_gap"})
            jj = f03.join(v1, on=K, how="inner").join(meta.select(*K, "split", "country", "y"), on=K, how="left")
            cmp = dict(n=jj.height, corr=float(np.corrcoef(jj[c].to_numpy(), jj["v1"].to_numpy())[0, 1]) if jj.height > 2 else None,
                       mean_abs_diff=float((jj[c] - jj["v1"]).abs().mean()) if jj.height else None,
                       gap_corr=float(np.corrcoef(jj[f"{c}_gap_q"].to_numpy(), jj["v1_gap"].to_numpy())[0, 1]) if jj.height > 2 else None)
            vv = jj.filter(pl.col("split") == "val")
            if vv.height and vv["y"].n_unique() > 1:
                cmp["auc_val_v2"] = CI.auc(vv["y"].to_numpy(), vv[c].to_numpy())
                cmp["auc_val_v1"] = CI.auc(vv["y"].to_numpy(), vv["v1"].to_numpy())
            r["v2_vs_v1_on_t03_keys"] = cmp
            say(f"  v2 vs v1 xlm-roberta on {jj.height:,} t03 keys: corr {cmp['corr']}, mean |diff| {cmp['mean_abs_diff']}, "
                f"val AUC v2 {cmp.get('auc_val_v2')} vs v1 {cmp.get('auc_val_v1')}")
            del v1, jj, vv
        say(f"wrote {root / f'ce_extra_{c}_v2_t03.parquet'} ({f03.height:,} rows)")
        del f03
        # AUCs: cexl vs ce2 (t01 table) on the labelled rows, by split / country / extra
        lab = f01.select("split", "country", "extra", "y", *K, c)
        if t01 is not None:
            lab = lab.join(t01, on=K, how="left")
        r["auc_usin"] = auc_by(lab, ["split", "country", "extra"], c, "y", ("ce",))
        del lab, f01, x
        for g in ("A", "B"):
            ts = runs / tag / f"model_{g}" / "train_stats.json"
            if ts.exists():
                s = json.loads(ts.read_text(encoding="utf-8"))
                r[f"train_{g}"] = {k: s.get(k) for k in ("model", "steps", "total_steps", "best_step",
                                                          "best_holdout_logloss", "best_holdout_auc",
                                                          "stopped_deadline", "train_pairs_per_s", "train_pairs")}
    del meta, t01

    # ---- France tables: syn (all) + test France (t03 pairs and extras); gaps over (source, s1_id)
    fr = pl.concat([pl.read_parquet(pdir / "pairs_syn.parquet", columns=META2),
                    pl.read_parquet(pdir / "pairs_test.parquet", columns=META2).filter(
                        pl.col("source") == "test_France")])
    base = ["source", *K, "fold", "group", "y", "y_pseudo"]
    for tag, sc in ready.items():
        c = cols[tag]
        r = res["models"][tag]
        x = CI.add_model(fr, sc, c, ["source", "s1_id"]).drop(f"{c}_gap_q")
        r["coverage_france"] = x.group_by("source", "group", "extra").agg(
            rows=pl.len(), covered=pl.col(c).is_not_null().sum()).sort("source", "group", "extra").to_dicts()
        if not a.allow_partial:
            assert x[c].null_count() == 0, f"{tag}: {x[c].null_count()} France pairs without a score"
        else:
            x = x.filter(pl.col(c).is_not_null())
        f03 = with_gap(x.filter(~pl.col("extra")), c, ["source", "s1_id"]).select(*base, f"{c}_A", f"{c}_B", c, f"{c}_gap_q")
        f03.write_parquet(root / f"france_{c}.parquet")
        for s in FR_SOURCES:
            f03.filter(pl.col("source") == s).select(*K, c, f"{c}_gap_q").write_parquet(root / f"{c}_{s}.parquet")
        f01 = with_gap(x, c, ["source", "s1_id"])
        fx = f01.filter(pl.col("extra")).select(*base, f"{c}_A", f"{c}_B", c, f"{c}_gap_q")
        fx.write_parquet(root / f"france_{c}_test_extras.parquet")
        ft = f01.filter(pl.col("source") == "test_France").select(*K, c, f"{c}_gap_q")
        ft.write_parquet(root / f"{c}_test_France_t01.parquet")
        r["france_rows"] = f03.height
        r["france_test_extras_rows"] = fx.height
        r["test_France_t01_rows"] = ft.height
        fa = {}
        for s in ("syn_FR_v2", "syn_FR_b1"):
            d = f03.filter(pl.col("source") == s)
            for nm, m in (("val_fold0", pl.col("fold") == 0), ("oof_folds1_4", pl.col("fold") > 0)):
                dd = d.filter(m)
                fa[f"{s}_{nm}"] = dict(n=dd.height, **{f"auc_{c}": CI.auc(dd["y"].to_numpy(), dd[c].to_numpy()) if dd.height else None})
        tf = f03.filter((pl.col("source") == "test_France") & pl.col("y_pseudo").is_not_null())
        for g in ("A", "B", "-"):
            d = tf.filter(pl.col("group") == g)
            fa[f"test_France_vs_B1_pseudo_group_{g}"] = dict(
                n=d.height, **{f"auc_{c}": CI.auc(d["y_pseudo"].to_numpy(), d[c].to_numpy()) if d.height else None})
        r["auc_france"] = fa
        r["france_extras_query_max"] = int((fx[f"{c}_gap_q"] == 0).sum())
        say(f"wrote {root / f'france_{c}.parquet'} ({f03.height:,} rows) + {c}_{{{','.join(FR_SOURCES)}}}.parquet; "
            f"france_{c}_test_extras.parquet ({fx.height:,}), {c}_test_France_t01.parquet ({ft.height:,})")
        del x, f03, f01, fx, ft
    res["sec"] = round(time.time() - t0, 1)
    (root / "cexl_import_v2_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    short = {t: dict(col=r.get("col"), t01=r.get("ce_extra_t01_rows"), t01all=r.get("ce_extra_t01all_rows"),
                     testx=r.get("ce_extra_t01_testx_rows"), france=r.get("france_rows"),
                     fr_extras=r.get("france_test_extras_rows"),
                     val_auc={k: v.get(f"auc_{r.get('col')}") for k, v in r.get("auc_usin", {}).items() if k.startswith("val")},
                     v2_vs_v1=r.get("v2_vs_v1_on_t03_keys"))
             for t, r in res["models"].items() if r.get("imported")}
    line = (f"{_dt.datetime.now():%Y-%m-%d %H:%M:%S} | python -m src.v1.cexl_import_v2 --root {root}"
            f"{' --allow-partial' if a.allow_partial else ''} | OK | {json.dumps(short, default=str)} | {res['sec']}s\n")
    with open(root / "cexl_import_v2.log", "a", encoding="utf-8") as f:
        f.write(line)
    with open(PREP_LOG, "a", encoding="utf-8") as f:
        f.write(f"{_dt.datetime.now():%Y-%m-%d %H:%M:%S} | C.import cexl_import_v2 (root {root}"
                f"{', allow-partial' if a.allow_partial else ''}) | OK | {json.dumps(short, default=str)}; {res['sec']}s\n")
    say(f"done in {res['sec']}s; results {root / 'cexl_import_v2_results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
