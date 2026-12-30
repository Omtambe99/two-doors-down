"""Import the cloud cross-encoder results (package cloud_ce_xl/: xlm-roberta-large = tag xlmr, multilingual-e5-large =
tag e5) into the pipeline.

  1. put the zips brought back from the cloud boxes into data_cache/cexl/incoming/:
       results_xlmr_A.zip  results_e5_A.zip   (account 1, group A)
       results_xlmr_B.zip  results_e5_B.zip   (account 2, group B)
  2. python -m src.v1.cexl_import            [--root data_cache/cexl] [--pairs cloud_ce_xl/data] [--tags xlmr,e5]
                                              [--allow-partial]

Each zip is checked (its results_<G>.json says complete, built from the same package data as cloud_ce_xl/data) and
extracted to <root>/runs/<tag>/ (scores/scores_<G>_{oof,val,test,synval}.parquet = pair_id, logit; model_<G>/ train
stats; logs/).  A model is imported when both groups are there.  Feature name per tag: xlmr -> cexl, e5 -> ce5
(other tags -> ce_<tag>).

Which score a pair gets (<col>, a logit):
  train (US/India training folds 1-4)   the OTHER group's model = out of fold (group A rows <- model B, B <- A)
  val (fold 0), test US, test India     mean of model A and model B (neither trained on them)
  synthetic France folds 1-4            the other group's model (the France S1 of fold 1-2 is group A, 3-4 group B)
  synthetic France fold 0               mean of A and B (no model saw these S1)
  test France                           S1 of synthetic fold 1-2 -> model B, 3-4 -> model A, fold 0 -> mean(A, B).
                                        The model of the S1's own group trained on that S1 string (its synthetic
                                        records and its pseudo-labelled real pairs), so only the other model gives a
                                        score comparable with the synthetic training rows (<col>_A / <col>_B keep both).
<col>_gap_q = max <col> among the query's pairs - <col> (as ce_gap_q in src/v1/ce_oof_full.py); over s1_id for the
US/India table (train and test S1 ids never collide: manifest s1_id_in_both_train_and_test = 0), over (source, s1_id)
for the France tables.

Outputs (in --root)
  ce_extra_<col>.parquet         s1_id, rec_id, <col>, <col>_gap_q for exactly the 19,557,913 pairs of
                                 data_cache/ce/ce_extra_full.parquet (train 8,066,535 + val 2,016,699 + test 9,474,679)
  ce_extra_cexl_ce5.parquet      both models in one file (s1_id, rec_id, cexl, cexl_gap_q, ce5, ce5_gap_q), for the
                                 V12_EXTRA hook of src/baseline_v12full.py, e.g.
                                   python -m src.baseline_v12full --variant cexl \\
                                     --extra data_cache/ce/ce_extra_full.parquet,data_cache/cexl/ce_extra_cexl_ce5.parquet
  france_<col>.parquet           source (syn_FR_v2 | syn_FR_b1 | test_France), s1_id, rec_id, fold, group, y, y_pseudo,
                                 <col>_A, <col>_B, <col>, <col>_gap_q (all France pairs)
  france_cexl_ce5.parquet        the same keys with <col>, <col>_gap_q of both models
  <col>_syn_FR_v2.parquet, <col>_syn_FR_b1.parquet, <col>_test_France.parquet
                                 s1_id, rec_id, <col>, <col>_gap_q (the format of data_cache/fr/v3/ce_syn_<tag>.parquet)
  cexl_import_results.json       per model: coverage, train stats, AUCs vs the existing ce on the same rows
  cexl_import.log                one line per run
--allow-partial (smoke runs): keeps only the pairs that have their score(s), accepts incomplete zips and a key set
that is a subset of data_cache/ce/ce_extra_full.parquet.
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "6")

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402
from pathlib import Path, PurePosixPath  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
K = ["s1_id", "rec_id"]
SPLITS = ("oof", "val", "test", "synval")
FR_SOURCES = ("syn_FR_v2", "syn_FR_b1", "test_France")
META = ["pair_id", "s1_id", "rec_id", "split", "source", "group", "fold", "y", "y_pseudo", "country"]
META_U = ["pair_id", "s1_id", "rec_id", "split", "group", "y", "country"]     # enough for the US/India table
COLS = {"xlmr": "cexl", "e5": "ce5"}
ORDER = ["xlmr", "e5"]
ZIP_RE = re.compile(r"^results_(?P<tag>.+)_(?P<g>[AB])\.zip$")


def say(*a):
    print(f"[{_dt.datetime.now():%H:%M:%S}]", *a, flush=True)


def col_of(tag: str) -> str:
    return COLS.get(tag) or "ce_" + re.sub(r"[^A-Za-z0-9]+", "_", tag).strip("_").lower()


def auc(y: np.ndarray, s: np.ndarray) -> float | None:
    from sklearn.metrics import roc_auc_score
    if len(y) == 0 or y.min() == y.max():
        return None
    return float(roc_auc_score(y, s))


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ 1. unpack the zips
def unpack(incoming: Path, runs: Path, man: dict, allow_partial: bool) -> dict:
    report = {}
    for z in sorted(incoming.glob("results_*.zip")) if incoming.exists() else []:
        m = ZIP_RE.match(z.name)
        if not m:
            say(f"skip {z.name}: name is not results_<tag>_<A|B>.zip")
            continue
        tag, g = m["tag"], m["g"]
        digest = sha256(z)
        marker = runs / tag / f".from_results_{g}.json"
        if marker.exists() and json.loads(marker.read_text(encoding="utf-8")).get("sha256") == digest:
            report[z.name] = "already extracted"
            continue
        with zipfile.ZipFile(z) as f:
            names = f.namelist()
            info_name = f"{tag}/results_{g}.json"
            info = json.loads(f.read(info_name)) if info_name in names else {}
            problems = []
            if not info:
                problems.append(f"no {info_name}")
            if info and (info.get("data_built") != man.get("built") or info.get("data_pairs") != man.get("pairs")):
                problems.append(f"built from other package data ({info.get('data_built')}, {info.get('data_pairs')} "
                                f"pairs) than cloud_ce_xl/data ({man.get('built')}, {man.get('pairs')})")
            if info and not info.get("complete"):
                problems.append(f"incomplete: missing {info.get('missing')}")
            if problems and not allow_partial:
                raise SystemExit(f"{z.name}: " + "; ".join(problems) + " (use --allow-partial to import anyway)")
            for n in names:
                p = PurePosixPath(n)
                if p.is_absolute() or ".." in p.parts or not p.parts or p.parts[0] != tag:
                    raise SystemExit(f"{z.name}: unexpected member {n}")
            # replace this group's previous files of the tag (a re-run zip supersedes the old one)
            for old in (runs / tag / "scores").glob(f"*_{g}_*") if (runs / tag / "scores").exists() else []:
                old.unlink()
            if (runs / tag / f"model_{g}").exists():
                shutil.rmtree(runs / tag / f"model_{g}")
            f.extractall(runs)
        marker.write_text(json.dumps(dict(zip=str(z), sha256=digest, bytes=z.stat().st_size, info=info,
                                          problems=problems, time=str(_dt.datetime.now())), indent=1), encoding="utf-8")
        report[z.name] = "extracted" + (f" with problems: {problems}" if problems else "")
        say(f"{z.name}: {report[z.name]} -> {runs / tag}")
    return report


# ------------------------------------------------------------------------------------------------ 2. per-model scores
def read_scores(sdir: Path, allow_partial: bool) -> tuple[dict[str, pl.DataFrame], list[str]]:
    out, miss = {}, []
    for g in ("A", "B"):
        for sp in SPLITS:
            f = sdir / f"scores_{g}_{sp}.parquet"
            if not f.exists():
                miss.append(f.name)
                continue
            d = pl.read_parquet(f, columns=["pair_id", "logit"])
            assert d["pair_id"].n_unique() == d.height, f"duplicate pair_id in {f}"
            out[f"{g}_{sp}"] = d
    if miss and allow_partial:
        say(f"  {sdir}: missing {miss} (allowed: --allow-partial)")
    return out, miss


def per_model(sc: dict, g: str, name: str) -> pl.DataFrame:
    parts = [sc[f"{g}_{s}"] for s in SPLITS if f"{g}_{s}" in sc]
    if not parts:
        return pl.DataFrame(schema={"pair_id": pl.Int64, name: pl.Float32})
    return pl.concat(parts).unique("pair_id", keep="first").select("pair_id", pl.col("logit").cast(pl.Float32).alias(name))


def add_model(x: pl.DataFrame, sc: dict, col: str, gap_over: list[str]) -> pl.DataFrame:
    """x (META rows) + <col>_A, <col>_B, <col> (rule in the module docstring), <col>_gap_q."""
    x = (x.join(per_model(sc, "A", f"{col}_A"), on="pair_id", how="left", maintain_order="left")
         .join(per_model(sc, "B", f"{col}_B"), on="pair_id", how="left", maintain_order="left"))
    a, b = pl.col(f"{col}_A"), pl.col(f"{col}_B")
    rule = pl.when(pl.col("group") == "A").then(b).when(pl.col("group") == "B").then(a).otherwise((a + b) / 2)
    x = x.with_columns(rule.cast(pl.Float32).alias(col))
    return x.with_columns((pl.col(col).max().over(gap_over) - pl.col(col)).cast(pl.Float32).alias(f"{col}_gap_q"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data_cache" / "cexl"), help="output folder")
    ap.add_argument("--incoming", default="", help="folder with results_<tag>_<G>.zip (default <root>/incoming)")
    ap.add_argument("--pairs", default=str(ROOT / "cloud_ce_xl" / "data"))
    ap.add_argument("--ce", default=str(ROOT / "data_cache" / "ce" / "ce_extra_full.parquet"),
                    help="existing ce table: key-set check + AUC comparison")
    ap.add_argument("--tags", default="", help="models to import (default: every tag under <root>/runs)")
    ap.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()
    root, pdir = Path(a.root), Path(a.pairs)
    incoming = Path(a.incoming) if a.incoming else root / "incoming"
    runs = root / "runs"
    root.mkdir(parents=True, exist_ok=True)
    incoming.mkdir(parents=True, exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)
    man = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
    assert man["s1_id_in_both_train_and_test"] == 0
    res: dict = {"root": str(root), "pairs": str(pdir), "allow_partial": a.allow_partial,
                 "unpacked": unpack(incoming, runs, man, a.allow_partial), "models": {}}

    # ---- which models are ready
    tags = [t for t in a.tags.split(",") if t] if a.tags else sorted(
        (p.name for p in runs.iterdir() if (p / "scores").is_dir()),
        key=lambda t: (ORDER.index(t) if t in ORDER else len(ORDER), t))
    ready: dict[str, dict] = {}
    for tag in tags:
        sc, miss = read_scores(runs / tag / "scores", a.allow_partial)
        if miss and not a.allow_partial:
            say(f"{tag}: NOT imported, missing {miss} (bring back both results_{tag}_A.zip and results_{tag}_B.zip)")
            res["models"][tag] = dict(imported=False, missing=miss)
            continue
        if not sc:
            continue
        ready[tag] = sc
    if not ready:
        say("nothing to import: put results_<tag>_<A|B>.zip into " + str(incoming))
        (root / "cexl_import_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        return 1
    cols = {t: col_of(t) for t in ready}
    say(f"importing {', '.join(f'{t} -> {c}' for t, c in cols.items())}")

    # ---- US/India pipeline tables (V12_EXTRA format)
    meta = pl.concat([pl.read_parquet(pdir / f"pairs_{s}.parquet", columns=META_U) for s in ("train", "val", "test")])
    ce_path = Path(a.ce)
    ce = pl.read_parquet(ce_path, columns=[*K, "ce"]) if ce_path.exists() else None
    if ce is not None and not a.allow_partial:
        miss = meta.select(K).join(ce, on=K, how="anti").height
        assert miss == 0 and ce.height == meta.height, f"pair tables != {ce_path} ({miss} missing)"
        res["key_check_vs_ce_extra_full"] = dict(rows=meta.height, ce_rows=ce.height, identical_key_set=True)
    x = meta
    for tag, sc in ready.items():
        x = add_model(x, sc, cols[tag], ["s1_id"])
    del meta
    for tag in ready:
        c = cols[tag]
        r = res["models"].setdefault(tag, {})
        r.update(imported=True, col=c, coverage_usin=x.group_by("split").agg(
            rows=pl.len(), covered=pl.col(c).is_not_null().sum()).sort("split").to_dicts())
        ext = x.filter(pl.col(c).is_not_null()).select(*K, c, f"{c}_gap_q")
        if not a.allow_partial:
            assert ext.height == x.height, f"{tag}: {x.height - ext.height} pairs without a score"
        assert int(ext[c].is_nan().sum()) == 0
        if ce is not None:
            nin = ext.join(ce, on=K, how="anti").height
            assert nin == 0, f"{tag}: {nin} pairs not in {ce_path}"
            cmp = x.filter(pl.col(c).is_not_null() & pl.col("y").is_not_null()).select(
                "split", "country", "y", c, *K).join(ce, on=K, how="left")
            r["auc_usin"] = dict(sorted(
                (f"{sp}_{cn}", dict(n=d.height, **{f"auc_{c}": auc(d["y"].to_numpy(), d[c].to_numpy()),
                                                   "auc_ce": auc(d["y"].to_numpy(), d["ce"].to_numpy())}))
                for (sp, cn), d in cmp.group_by(["split", "country"])))
        ext.write_parquet(root / f"ce_extra_{c}.parquet")
        r["ce_extra_rows"] = ext.height
        say(f"wrote {root / f'ce_extra_{c}.parquet'} ({ext.height:,} rows)")
        for g in ("A", "B"):
            ts = runs / tag / f"model_{g}" / "train_stats.json"
            if ts.exists():
                s = json.loads(ts.read_text(encoding="utf-8"))
                r[f"train_{g}"] = {k: s.get(k) for k in ("model", "steps", "total_steps", "best_step",
                                                          "best_holdout_logloss", "best_holdout_auc",
                                                          "stopped_deadline", "train_pairs_per_s")}
    both = list(cols.values())
    if len(both) >= 2:
        keep = pl.all_horizontal(*[pl.col(c).is_not_null() for c in both])
        comb = x.filter(keep).select(*K, *[e for c in both for e in (c, f"{c}_gap_q")])
        if not a.allow_partial:
            assert comb.height == x.height
        name = f"ce_extra_{'_'.join(both)}.parquet"
        comb.write_parquet(root / name)
        res["combined"] = dict(file=name, rows=comb.height, columns=comb.columns)
        say(f"wrote {root / name} ({comb.height:,} rows, {comb.columns})")
        del comb
    del x, ce

    # ---- France tables
    fr = pl.concat([pl.read_parquet(pdir / "pairs_syn.parquet", columns=META),
                    pl.read_parquet(pdir / "pairs_test.parquet", columns=META).filter(
                        pl.col("source") == "test_France")])
    for tag, sc in ready.items():
        fr = add_model(fr, sc, cols[tag], ["source", "s1_id"])
    base = ["source", *K, "fold", "group", "y", "y_pseudo"]
    for tag in ready:
        c = cols[tag]
        r = res["models"][tag]
        r["coverage_france"] = fr.group_by("source", "group").agg(
            rows=pl.len(), covered=pl.col(c).is_not_null().sum()).sort("source", "group").to_dicts()
        f1 = fr.filter(pl.col(c).is_not_null()).select(*base, f"{c}_A", f"{c}_B", c, f"{c}_gap_q")
        if not a.allow_partial:
            assert f1.height == fr.height, f"{tag}: {fr.height - f1.height} France pairs without a score"
        f1.write_parquet(root / f"france_{c}.parquet")
        for s in FR_SOURCES:
            f1.filter(pl.col("source") == s).select(*K, c, f"{c}_gap_q").write_parquet(root / f"{c}_{s}.parquet")
        fa = {}
        for s in ("syn_FR_v2", "syn_FR_b1"):
            d = f1.filter(pl.col("source") == s)
            for nm, m in (("val_fold0", pl.col("fold") == 0), ("oof_folds1_4", pl.col("fold") > 0)):
                dd = d.filter(m)
                rr = dict(n=dd.height, **{f"auc_{c}": auc(dd["y"].to_numpy(), dd[c].to_numpy()) if dd.height else None})
                v3 = ROOT / "data_cache" / "fr" / "v3" / f"ce_syn_{s[4:]}.parquet"
                if v3.exists() and dd.height:
                    j = dd.select(*K, "y").join(pl.read_parquet(v3, columns=[*K, "ce"]), on=K, how="inner")
                    rr.update(n_ce=j.height, auc_ce=auc(j["y"].to_numpy(), j["ce"].to_numpy()))
                fa[f"{s}_{nm}"] = rr
        tf = f1.filter((pl.col("source") == "test_France") & pl.col("y_pseudo").is_not_null())
        for g in ("A", "B", "-"):
            d = tf.filter(pl.col("group") == g)
            fa[f"test_France_vs_B1_pseudo_group_{g}"] = dict(
                n=d.height, **{f"auc_{c}": auc(d["y_pseudo"].to_numpy(), d[c].to_numpy()) if d.height else None})
        r["auc_france"] = fa
        r["france_rows"] = f1.height
        say(f"wrote {root / f'france_{c}.parquet'} ({f1.height:,} rows) + {c}_{{{','.join(FR_SOURCES)}}}.parquet")
    if len(both) >= 2:
        keep = pl.all_horizontal(*[pl.col(c).is_not_null() for c in both])
        fc = fr.filter(keep).select(*base, *[e for c in both for e in (c, f"{c}_gap_q")])
        name = f"france_{'_'.join(both)}.parquet"
        fc.write_parquet(root / name)
        res["combined_france"] = dict(file=name, rows=fc.height, columns=fc.columns)
        say(f"wrote {root / name} ({fc.height:,} rows)")
    res["sec"] = round(time.time() - t0, 1)
    (root / "cexl_import_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    short = {t: dict(col=r.get("col"), rows=r.get("ce_extra_rows"), france=r.get("france_rows"),
                     val=[v.get(f"auc_{r.get('col')}") for k, v in r.get("auc_usin", {}).items() if k.startswith("val")],
                     synval=[r.get("auc_france", {}).get(f"{s}_val_fold0", {}).get(f"auc_{r.get('col')}")
                             for s in ("syn_FR_v2", "syn_FR_b1")])
             for t, r in res["models"].items() if r.get("imported")}
    line = (f"{_dt.datetime.now():%Y-%m-%d %H:%M:%S} | python -m src.v1.cexl_import --root {root}"
            f"{' --allow-partial' if a.allow_partial else ''} | OK | {json.dumps(short, default=str)}; combined "
            f"{res.get('combined', {}).get('file')} | {res['sec']}s\n")
    with open(root / "cexl_import.log", "a", encoding="utf-8") as f:
        f.write(line)
    say(f"done in {res['sec']}s; results {root / 'cexl_import_results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
