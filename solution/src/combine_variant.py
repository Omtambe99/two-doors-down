"""Combine the US + India rows of one submission file with the France rows of another.

  python -m src.combine_variant --usin upload_queue/6_CE/matching_results.tsv \
      --france upload_queue/4_B1/matching_results.tsv --out-dir data_cache/combo/CE_B1 [--stage upload_queue/11_CE_B1]

Implemented with src/france/make_variant.py: base = the --usin file (its US / India rows stay byte-identical), France
predictions = the France (s1_id, rec_id) pairs of the --france file taken as they are (they already carry their own
thresholds and one-owner), candidates check against output_v11/candidate_pairs.tsv, official validator.  After
writing, the France pair SET is compared with the --france file's France pairs (must be equal).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.france import make_variant as MV  # noqa: E402

MV.LOG = ROOT / "eda_outputs" / "08_combo.log"
CANDS = ROOT / "output_v11" / "candidate_pairs.tsv"
K = ["s1_id", "rec_id"]


def france_pairs_of(tsv) -> pl.DataFrame:
    fr = pl.read_parquet(ROOT / "data_cache" / "test_s1.parquet", columns=["entity_id", "country"]).filter(
        pl.col("country") == "France").select(pl.col("entity_id").alias("source1_entity_id"))
    t = pl.read_csv(tsv, separator="\t", schema_overrides={"source1_entity_id": pl.String,
                                                          "matched_entity_ids": pl.String}).join(
        fr, on="source1_entity_id", how="semi")
    return (t.filter(pl.col("matched_entity_ids").fill_null("") != "")
            .with_columns(pl.col("matched_entity_ids").str.split(",")).explode("matched_entity_ids")
            .select(pl.col("source1_entity_id").alias("s1_id"), pl.col("matched_entity_ids").alias("rec_id")))


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--usin", required=True)
    ap.add_argument("--france", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stage", default=None)
    ap.add_argument("--label", default=None)
    a = ap.parse_args(argv)
    usin, fr_file, out = ROOT / a.usin, ROOT / a.france, ROOT / a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    frp = france_pairs_of(fr_file)
    fp = out / "france_pairs.parquet"
    frp.write_parquet(fp)
    label = a.label or f"US+India of {a.usin} + France of {a.france}"
    rc = MV.main(["--base", str(usin), "--out-dir", str(out), "--candidates", str(CANDS), "--france-pairs", str(fp),
                  "--label", label])
    if rc != 0:
        raise SystemExit(f"make_variant failed rc={rc}")
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    got = france_pairs_of(out / "matching_results.tsv")
    same = got.join(frp, on=K, how="anti").height == 0 and frp.join(got, on=K, how="anti").height == 0
    assert same, "France pairs of the combined file differ from the --france file's"
    res = dict(usin=a.usin, usin_sha256=sha256(usin), france=a.france, france_sha256=sha256(fr_file),
               france_pairs=frp.height, validator=m["validator"], checks_all=all(m["checks"].values()),
               france_set_equal=same, sha256=m["output_sha256"])
    (out / "combo.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    if a.stage:
        st = ROOT / a.stage
        st.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out / "matching_results.tsv", st / "matching_results.tsv")
        assert sha256(st / "matching_results.tsv") == m["output_sha256"]
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
