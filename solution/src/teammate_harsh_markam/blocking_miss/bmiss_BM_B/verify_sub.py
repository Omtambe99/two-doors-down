"""Independent check of a submission folder vs TRANSFERHARSH1/final (the LB 0.990032 file).
  python verify_sub.py <dir> [name:tag:cut ...]   (BM_B proposal sets, e.g. fz:noce:0.8 hk:noce:0.8)
Checks: header/row order identical; France rows byte-identical; rows changed per country; old candidates kept;
added candidates == BM_A proposals (rbp>=0.8) [+ BM_B proposal sets name:tag:cut] exactly; every match inside the
candidates; no record owned twice; candidates per S1; sha256."""
import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import hashlib
import sys
from pathlib import Path
import polars as pl

FINAL = Path(_TM_ROOT + "/TRANSFERHARSH1/final")
S3 = Path(_TM_ROOT + "/ber_stage3")
BMA = Path(_TM_ROOT + "/bmiss/BM_A/v2")
BMB = Path(_TM_ROOT + "/bmiss/BM_B")
K = ["s1_id", "rec_id"]
d = Path(sys.argv[1])
s1c = dict(pl.read_parquet(S3 / "data/s1_country.parquet").iter_rows())


def rows(p):
    t = p.read_bytes().split(b"\n")
    assert t[-1] == b""
    return t[:-1]


def pairs(lines):
    out = set()
    for ln in lines[1:]:
        s, m = ln.decode().split("\t")
        for r in filter(None, m.split(",")):
            out.add((s, r))
    return out


bm, nm = rows(FINAL / "matching_results.tsv"), rows(d / "matching_results.tsv")
assert bm[0] == nm[0] and len(bm) == len(nm)
assert [x.split(b"\t")[0] for x in bm] == [x.split(b"\t")[0] for x in nm], "row order differs"
ch = {}
for a, b in zip(bm[1:], nm[1:]):
    c = s1c[a.split(b"\t")[0].decode()]
    ch.setdefault(c, [0, 0])
    ch[c][0] += 1
    ch[c][1] += a != b
print("rows (total, changed) per country:", ch)
assert ch["France"][1] == 0
bc, nc = rows(FINAL / "candidate_pairs.tsv"), rows(d / "candidate_pairs.tsv")
assert [x.split(b"\t")[0] for x in bc] == [x.split(b"\t")[0] for x in nc]
pb, pn = pairs(bc), pairs(nc)
assert pb <= pn
added = pn - pb
exp = set()
for c in ("US", "India"):
    exp |= set(pl.read_parquet(BMA / f"rbp_test_cef_{c}.parquet").filter(pl.col("rbp") >= 0.8).select(K).iter_rows())
    for spec in sys.argv[2:]:
        sn_, tg, ct = spec.split(":")
        f = BMB / sn_ / f"rbp_test_{tg}_{c}.parquet"
        if f.exists():
            exp |= set(pl.read_parquet(f).filter(pl.col("rbp") >= float(ct)).select(K).iter_rows())
assert added == exp, (len(added), len(exp))
ac = {}
for s, r in added:
    ac[s1c[s]] = ac.get(s1c[s], 0) + 1
m = pairs(nm)
assert m <= pn, "match outside candidates"
recs = [r for _, r in m]
assert len(recs) == len(set(recs)), "record owned twice"
mb = pairs(bm)
nus = sum(v[0] for k, v in ch.items() if k != "France")
print(f"candidates {len(pb):,} -> {len(pn):,} (+{len(added):,}; per country {ac}); per S1 {len(pb)/(len(bc)-1):.4f} -> "
      f"{len(pn)/(len(nc)-1):.4f}; added per US+India S1 {len(added)/nus:.5f}")
print(f"matched pairs {len(mb):,} -> {len(m):,}; new matched pairs {len(m - mb):,}; dropped {len(mb - m):,}; "
      f"new pairs that are added candidates {len((m - mb) & added):,}")
for f in ("matching_results.tsv", "candidate_pairs.tsv"):
    print(f, hashlib.sha256((d / f).read_bytes()).hexdigest())
print("VERIFY OK")
