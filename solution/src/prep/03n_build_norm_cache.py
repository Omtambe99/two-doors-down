"""03n - materialize normalized caches for all six source files + per-step coverage.

Writes data_cache/norm_{train,test}_{s1,s2,s3}.parquet  (entity_id, country + src.normalize.OUTPUT_COLUMNS, input order)
       eda_outputs/03n_coverage.csv       % rows affected per normalization step per file
       eda_outputs/03n_build_report.json  per-file runtime / rows / peak RSS
Run:  POLARS_MAX_THREADS=10 python eda_outputs/03n_build_norm_cache.py [--no-coverage]
"""
import json
import os
import sys
import time

os.environ.setdefault("POLARS_MAX_THREADS", "10")
import polars as pl

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/prep/<this file> -> project root
sys.path.insert(0, ROOT)
from src import normalize as N  # noqa: E402

CACHE = os.path.join(ROOT, "data_cache")
OUT = os.path.join(ROOT, "eda_outputs")
FILES = [(sp, s) for sp in ("train", "test") for s in ("s1", "s2", "s3")]


def rss_gb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e9
    except Exception:
        return float("nan")


def _any_tok(e, keys):
    return e.str.to_lowercase().str.split(" ").list.eval(pl.element().is_in(sorted(keys))).list.any()


def coverage(raw: pl.DataFrame, nrm: pl.DataFrame, label: str) -> list[dict]:
    """% of rows where each step fires (regex mirrors of the steps in src/normalize.py)."""
    n = pl.col("business_name")
    a = pl.col("business_address")
    nl = n.str.to_lowercase()
    al = a.str.to_lowercase()
    df = pl.concat([raw.select("business_name", "business_address"), nrm.drop("entity_id", strict=False)], how="horizontal")
    legal_filler = sorted(set(N.LEGAL_CANON) | set(N.FILLER))
    pre = pl.col("name_clean").str.split(" ").list.eval(
        pl.when(pl.element().is_in(legal_filler)).then(None).otherwise(pl.element())).list.drop_nulls().list.join(" ")
    hon = "|".join(N._HONORIFICS)
    flags = {
        # ---- names
        "name: mojibake / C1 chars": n.str.contains(r"[ÂâÃ][\x80-\x9f]|[\x80-\x9f]"),
        "name: control / ZWNJ / ZWJ / \\x1a": n.str.contains(r"[\x00-\x1f\x7f​-‏⁠﻿­]"),
        "name: curly quotes / degree signs": n.str.contains(r"[’‘‛′`´“”„″«»°º]"),
        "name: NFKC changes the string": n != n.str.normalize("NFKC"),
        "name: casefold (has uppercase)": n.str.contains(r"\p{Lu}"),
        "name: Latin accents stripped": n.str.normalize("NFKD").str.contains(r"\p{Latin}\p{Mn}"),
        "name: a/k/a|aka|d/b/a|dba|f/k/a|fka split": pl.col("name_alt").is_not_null(),
        "name: (ID: n) removed": nl.str.contains(r"\(\s*id\s*[:#.]?\s*\d+\s*\)"),
        "name: [bracket] chars dropped (content kept)": n.str.contains(r"[\[\]]"),
        "name: domain -> label": pl.col("name_is_domain"),
        "name: @handle": pl.col("name_is_handle"),
        "name: junk prefix stripped": n.str.contains(r"^[^\p{L}\p{N}]"),
        "name: dotted acronym joined (L.L.C.)": n.str.contains(r"\b\p{L}\.\p{L}"),
        "name: & -> and": n.str.contains("&"),
        "name: M/s prefix": nl.str.contains(r"^m\s*/\s*s\b"),
        "name: leading honorific removed": nl.str.contains(r"^[^\p{L}\p{N}]*(?:" + hon + r")\.?\s+\S"),
        "name: digit-for-letter repaired": nl.str.contains(r"[a-z][0135][a-z]|\b[0135][a-z]{3,}|[a-z]{3,}[0135]\b"),
        "name: ln -> in (OCR)": nl.str.contains(r"\bln[a-z]"),
        "name: punctuation -> space": n.str.contains(r"[^\p{L}\p{N}\p{M}\s]"),
        "name: double space collapsed": n.str.contains(r"\s{2,}"),
        "name: legal form found": pl.col("legal_form") != "",
        "name: filler token dropped": pl.col("name_clean").str.split(" ").list.eval(
            pl.element().is_in(sorted(N.FILLER))).list.any(),
        "name: trailing service(s) after legal form dropped": pl.col("name_clean").str.contains(
            r"\b(?:" + "|".join(sorted((k for k in N.LEGAL_CANON if k.isascii()), key=len, reverse=True))
            + r")(?:\s+services?)+$"),
        "name: name_core fell back to name_clean": pre == "",
        "name: Indic script (transliterated)": pl.col("name_script") != "latin",
        "name: mixed script": pl.col("name_script") == "mixed",
        # ---- addresses
        "addr: empty": a == "",
        "addr: mojibake / C1 chars": a.str.contains(r"[ÂâÃ][\x80-\x9f]|[\x80-\x9f]"),
        "addr: \\x1a / control / literal \\n": a.str.contains(r"[\x00-\x1f\x7f]|\\[nt]"),
        "addr: N° / degree sign": a.str.contains(r"[°º]"),
        "addr: curly quotes": a.str.contains(r"[’‘“”]"),
        "addr: fake-null component removed": al.str.contains(
            r"(?:^|,)\s*(?:null|<null>|n/a|na|nan|none|nil|-+)\s*(?:,|$)"),
        "addr: # / ## removed": a.str.contains("#"),
        "addr: H.NO prefix removed": al.str.contains(r"\bh\s*\.?\s*no\b"),
        "addr: NO./No before number removed": al.str.contains(r"\bno\b\s*[.:#-]*\s*\d"),
        "addr: zero-padded number de-padded": a.str.contains(r"\b0\d"),
        "addr: PMB / PO Box removed": al.str.contains(r"\b(?:pmb|p\s*\.?\s*o\s*\.?\s*box)\s*[#:.-]?\s*\d"),
        "addr: ordinal suffix stripped (4th -> 4)": al.str.contains(r"\b\d+(?:st|nd|rd|th)\b"),
        "addr: state found": pl.col("state_code").is_not_null(),
        "addr: state in native script": pl.col("state_code").is_not_null() & a.str.contains(f"[{N.INDIC}]"),
        "addr: house_number found": pl.col("house_number").is_not_null(),
        "addr: city found": pl.col("city").is_not_null(),
        "addr: addr_empty (empty or state/city only)": pl.col("addr_empty"),
    }
    res = df.select([f.alias(k) for k, f in flags.items()] + [pl.col("country")])
    # country-specific token maps
    per_c = []
    for (ctry,), g in res.with_columns(business_address=df["business_address"]).group_by(["country"]):
        tm = N._tok_map(ctry, frozenset())
        street = {k for k, v in tm.items() if k != v and k not in N._CITY_ALIAS_KEYS}
        alias = {k for k in tm if k in N._CITY_ALIAS_KEYS}
        toks = pl.col("business_address").str.to_lowercase().str.replace_all(r"[^\p{L}\p{N}]+", " ")
        extra = {"addr: street type / direction / ordinal word canonicalized": _any_tok(toks, street) if street else pl.lit(False)}
        extra["addr: city alias mapped"] = _any_tok(toks, alias) if alias else pl.lit(False)
        if ctry == "France":
            depts = sorted({d for v in N._FR_DEPTS.values() for d in v})
            extra["addr: FR department -> region"] = pl.col("business_address").str.split(",").list.eval(
                pl.element().str.to_lowercase().str.normalize("NFKD").str.replace_all(r"\p{Mn}", "")
                .str.replace_all(r"[^a-z]+", " ").str.strip_chars().is_in(depts)).list.any()
        else:
            extra["addr: FR department -> region"] = pl.lit(False)
        per_c.append(g.with_columns([v.alias(k) for k, v in extra.items()]).drop("business_address"))
    res = pl.concat(per_c, how="vertical_relaxed")
    rows = []
    for col in [c for c in res.columns if c != "country"]:
        r = {"step": col, "file": label, "all": 100 * res[col].mean()}
        for c in ("US", "India", "France"):
            sub = res.filter(pl.col("country") == c)[col]
            r[c] = 100 * sub.mean() if sub.len() else None
        rows.append(r)
    return rows


def main(do_cov=True):
    report, cov = [], []
    t_all = time.time()
    for sp, s in FILES:
        label = f"{sp}_{s}"
        t0 = time.time()
        raw = pl.read_parquet(os.path.join(CACHE, f"{label}.parquet"))
        t1 = time.time()
        nrm = N.normalize_records(raw)
        t2 = time.time()
        nrm.write_parquet(os.path.join(CACHE, f"norm_{label}.parquet"), compression="zstd")
        t3 = time.time()
        rec = {"file": label, "rows": raw.height, "read_s": round(t1 - t0, 2), "normalize_s": round(t2 - t1, 2),
               "write_s": round(t3 - t2, 2), "rows_per_s": int(raw.height / (t2 - t1)), "rss_gb": round(rss_gb(), 2)}
        if do_cov:
            cov += coverage(raw, nrm, label)
            rec["coverage_s"] = round(time.time() - t3, 2)
        report.append(rec)
        print(rec, flush=True)
        del raw, nrm
    total = {"total_rows": sum(r["rows"] for r in report),
             "total_normalize_s": round(sum(r["normalize_s"] for r in report), 1),
             "wall_s": round(time.time() - t_all, 1), "polars_threads": pl.thread_pool_size(), "files": report}
    with open(os.path.join(OUT, "03n_build_report.json"), "w") as f:
        json.dump(total, f, indent=1)
    if do_cov:
        pl.DataFrame(cov, infer_schema_length=None).write_csv(os.path.join(OUT, "03n_coverage.csv"))
    print({k: v for k, v in total.items() if k != "files"})


def coverage_only():
    cov = []
    for sp, s in FILES:
        label = f"{sp}_{s}"
        raw = pl.read_parquet(os.path.join(CACHE, f"{label}.parquet"))
        nrm = pl.read_parquet(os.path.join(CACHE, f"norm_{label}.parquet"))
        assert (raw["entity_id"] == nrm["entity_id"]).all(), label
        cov += coverage(raw, nrm, label)
        print(label, "coverage done", flush=True)
    pl.DataFrame(cov, infer_schema_length=None).write_csv(os.path.join(OUT, "03n_coverage.csv"))


if __name__ == "__main__":
    if "--coverage-only" in sys.argv:
        coverage_only()
    else:
        main(do_cov="--no-coverage" not in sys.argv)
