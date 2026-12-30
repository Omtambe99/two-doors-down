"""Pruner-recovery submission at a stricter text-filter cut (smaller candidate set).

  python rec_cut.py --rn 0.2 --out work/subs/rc_rec_rn02

US/India = two-tau (teammate taus) + one-owner over [teammate kept pairs with p] + [recovery extras with rn >= cut, score rp];
France rows and row order byte-identical to file 24; candidate_pairs.tsv = data/candidate_pairs.tsv + the kept extras.
The recovery features and scores are computed before the text filter (recovery/B1/rp_test_*), so the cut is exact.
"""
from __future__ import annotations

import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import polars as pl

from paths import CAND_FILE, TEST_DIR, VALIDATOR, TEAM_SRC  # noqa: F401  (TEAM_SRC puts teammate src on sys.path)
from src.france import make_variant as MV

K = ["s1_id", "rec_id"]
OP = Path("data/op_ce2x_rc")
REC = Path(_TM_ROOT + "/recovery/B1")
FILE24 = Path(os.environ.get("TM_FILE24", "artifacts/teammate/24_FCX_RC_FRV4/matching_results.tsv"))
TAUS = {"US": (0.54, 0.78), "India": (0.48, 0.75)}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(cut: float, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows, extras, stats = {}, [], {}
    for c in ("US", "India"):
        kept = pl.read_parquet(OP / f"pred_test_{c}.parquet", columns=K + ["p"])
        x = pl.read_parquet(REC / f"rp_test_{c}.parquet", columns=K + ["rn", "rp"]).filter(pl.col("rn") >= cut)
        assert x.join(kept, on=K, how="semi").height == 0, "extra overlaps kept"
        s = pl.concat([kept.rename({"p": "score"}), x.select(K + [pl.col("rp").alias("score")])])
        pred = MV.one_owner(MV.two_tau(s, *TAUS[c]), s)
        pred = pred.sort(["rec_id", "s1_id"]).unique("rec_id", keep="first", maintain_order=True)
        ext_pred = pred.join(x, on=K, how="semi").height
        g = pred.group_by("s1_id").agg(pl.col("rec_id").sort().str.join(","))
        rows.update(dict(zip(g["s1_id"].to_list(), g["rec_id"].to_list())))
        extras.append(x.select(K))
        stats[c] = dict(extras_in_candidates=x.height, extras_predicted=ext_pred, predicted_pairs=pred.height)
    ext = pl.concat(extras)
    # matching file: France + order from file 24
    base = FILE24.read_text(encoding="utf-8").split("\n")
    assert base[0] == "source1_entity_id\tmatched_entity_ids" and base[-1] == ""
    s1c = dict(pl.read_parquet("data/s1_country.parquet").iter_rows())
    lines, changed = [base[0]], {"US": 0, "India": 0, "France": 0}
    for ln in base[1:-1]:
        s, m = ln.split("\t")
        new = m if s1c[s] == "France" else rows.get(s, "")
        changed[s1c[s]] += set(filter(None, new.split(","))) != set(filter(None, m.split(",")))
        lines.append(f"{s}\t{new}")
    (out / "matching_results.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    # candidate file = old + kept extras
    add = {}
    for s, r in ext.iter_rows():
        add.setdefault(s, set()).add(r)
    cl = CAND_FILE.read_text(encoding="utf-8").split("\n")
    assert cl[-1] == ""
    newc, n_c = [cl[0]], 0
    for ln in cl[1:-1]:
        s, m = ln.split("\t")
        ids = set(filter(None, m.split(",")))
        if s in add:
            assert not (ids & add[s]), "extra already a candidate"
            ids |= add[s]
        n_c += len(ids)
        newc.append(f"{s}\t{','.join(sorted(ids))}")
    (out / "candidate_pairs.tsv").write_text("\n".join(newc) + "\n", encoding="utf-8", newline="\n")
    cand = {ln.split("\t")[0]: set(filter(None, ln.split("\t")[1].split(","))) for ln in newc[1:]}
    outside = sum(1 for ln in lines[1:] for r in filter(None, ln.split("\t")[1].split(",")) if r not in cand[ln.split("\t")[0]])
    owners = {}
    for ln in lines[1:]:
        for r in filter(None, ln.split("\t")[1].split(",")):
            owners[r] = owners.get(r, 0) + 1
    pr = subprocess.run([sys.executable, str(VALIDATOR), "--matching", str(out / "matching_results.tsv"), "--candidate",
                         str(out / "candidate_pairs.tsv"), "--test-dir", str(TEST_DIR)], capture_output=True, text=True,
                        encoding="utf-8", errors="replace")
    meta = dict(rn_cut=cut, taus=TAUS, **stats, rows_changed_vs_file24=changed, pairs_outside_candidates=outside,
                records_with_2plus_owners=sum(v > 1 for v in owners.values()), candidates=n_c,
                candidates_per_s1=round(n_c / (len(newc) - 1), 4),
                validator="PASS" if pr.returncode == 0 and "PASS" in pr.stdout else "FAIL",
                sha256_matching=sha(out / "matching_results.tsv"), sha256_candidates=sha(out / "candidate_pairs.tsv"))
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))
    if meta["validator"] != "PASS":
        print(pr.stdout[-2000:], pr.stderr[-2000:])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rn", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    main(a.rn, Path(a.out))
