"""Final combination: US/India rows of the recovery file + France rows of file 25 (France v5).

  python combine_final.py --usin work/subs/rc_rec_rn02 --france data/file25/matching_results.tsv --out work/subs/final_rec_frv5

Checks: identical S1 row order in all inputs; file 25's US/India rows are byte-identical to file 24 (so it is France-only);
US/India rows taken byte-for-byte from the recovery file, France rows byte-for-byte from file 25; every predicted pair is
inside the recovery candidate file (copied as candidate_pairs.tsv); no record has 2+ owners beyond file 25's own;
official validator.
"""
from __future__ import annotations

import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import polars as pl

from paths import S1_COUNTRY, TEST_DIR, VALIDATOR

FILE24 = Path(os.environ.get("TM_FILE24", "artifacts/teammate/24_FCX_RC_FRV4/matching_results.tsv"))


def rows(p: Path, col: str = "matched_entity_ids") -> list[str]:
    t = p.read_text(encoding="utf-8")
    assert "\r" not in t
    ln = t.split("\n")
    assert ln[0] == f"source1_entity_id\t{col}" and ln[-1] == "", (p, ln[0])
    return ln


def owners(lines: list[str]) -> dict:
    o = {}
    for ln in lines[1:-1]:
        s, m = ln.split("\t")
        for r in filter(None, m.split(",")):
            o.setdefault(r, []).append(s)
    return o


def main(usin_dir: Path, france: Path, out: Path) -> None:
    s1c = dict(pl.read_parquet(S1_COUNTRY).iter_rows())
    a, f, b = rows(usin_dir / "matching_results.tsv"), rows(france), rows(FILE24)
    assert len(a) == len(f) == len(b)
    res, n = [a[0]], {"US": 0, "India": 0, "France": 0}
    fr_vs24 = 0
    for x, y, z in zip(a[1:-1], f[1:-1], b[1:-1]):
        sx, sy, sz = x.split("\t")[0], y.split("\t")[0], z.split("\t")[0]
        assert sx == sy == sz, "row order differs"
        c = s1c[sx]
        if c == "France":
            res.append(y)
            fr_vs24 += y != z
        else:
            assert y == z, f"file 25 changes a non-France row: {sx}"
            res.append(x)
        n[c] += res[-1] != z
    res.append("")
    out.mkdir(parents=True, exist_ok=True)
    (out / "matching_results.tsv").write_text("\n".join(res), encoding="utf-8", newline="\n")
    shutil.copyfile(usin_dir / "candidate_pairs.tsv", out / "candidate_pairs.tsv")
    cand = {}
    for ln in rows(out / "candidate_pairs.tsv", "candidate_entity_ids")[1:-1]:
        s, m = ln.split("\t")
        cand[s] = set(filter(None, m.split(",")))
    outside = sum(1 for ln in res[1:-1] for r in filter(None, ln.split("\t")[1].split(",")) if r not in cand[ln.split("\t")[0]])
    multi_final = {r: v for r, v in owners(res).items() if len(v) > 1}
    multi_25 = {r for r, v in owners(f).items() if len(v) > 1}
    pr = subprocess.run([sys.executable, str(VALIDATOR), "--matching", str(out / "matching_results.tsv"), "--candidate",
                         str(out / "candidate_pairs.tsv"), "--test-dir", str(TEST_DIR)], capture_output=True, text=True,
                        encoding="utf-8", errors="replace")
    h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    meta = dict(usin_from=str(usin_dir), france_from=str(france), rows_changed_vs_file24=n, france_rows_file25_vs_24=fr_vs24,
                pairs_outside_candidates=outside, records_with_2plus_owners=len(multi_final),
                multi_owner_not_from_file25=len(set(multi_final) - multi_25),
                predicted_pairs=sum(len(v) for v in owners(res).values()),
                validator="PASS" if pr.returncode == 0 and "PASS" in pr.stdout else "FAIL",
                sha256_matching=h(out / "matching_results.tsv"), sha256_candidates=h(out / "candidate_pairs.tsv"))
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))
    assert outside == 0 and meta["validator"] == "PASS"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--usin", required=True)
    ap.add_argument("--france", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    main(Path(a.usin), Path(a.france), Path(a.out))
