"""Independent check of TRANSFERHARSH1/final (standard library only, Python 3.8+).

  python verify.py --file24 <24_FCX_RC_FRV4/matching_results.tsv> --file25 <25_FCXRC_FRV5/matching_results.tsv>
                   --s1 <dataset/test/test_source1.tsv> [--old-cand <output_v11/candidate_pairs.tsv>]

Checks (each prints PASS/FAIL):
  1. sha256 of final/matching_results.tsv and final/candidate_pairs.tsv = the values in NOTE.txt
  2. same header, S1 set and row order as file 24 and file 25
  3. every France row is byte-identical to file 25 (France v5)
  4. file 25's US/India rows are byte-identical to file 24 (so file 25 is France-only)
  5. US/India: only recovery rows differ from file 24 (counts printed; expected US 1,139 / India 4,370 rows)
  6. every matched id is inside final/candidate_pairs.tsv (same S1 row); ids unique per row; no record has 2+ owners
  7. (with --old-cand) the new candidate file contains the old output_v11 candidate file entirely
"""
import argparse
import csv
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FINAL = os.path.join(HERE, "final", "matching_results.tsv")
CAND = os.path.join(HERE, "final", "candidate_pairs.tsv")
SHA_FINAL = "bc7e5d0e9e31383b0ad7e13c32c4662a492315e7f2676a4f57025505e8551e86"
SHA_CAND = "562d451d0b41c0e8e84822b16d5b776f02df0444db53c375645f7b7b7d7aa23f"
csv.field_size_limit(sys.maxsize if sys.maxsize < 2**31 else 2**31 - 1)
ok_all = True


def report(name, ok, detail=""):
    global ok_all
    ok_all &= ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def lines(p):
    with open(p, "r", encoding="utf-8", newline="") as f:
        t = f.read()
    ln = t.split("\n")
    if ln and ln[-1] == "":
        ln = ln[:-1]
    return ln


def ids(line):
    return [x for x in line.split("\t", 1)[1].split(",") if x]


def main(a):
    report("1a sha256 matching_results.tsv", sha(FINAL) == SHA_FINAL)
    report("1b sha256 candidate_pairs.tsv", sha(CAND) == SHA_CAND)
    country = {}
    with open(a.s1, "r", encoding="utf-8", newline="") as f:
        r = csv.reader(f, delimiter="\t")
        h = next(r)
        ie, ic = h.index("entity_id"), h.index("country")
        for row in r:
            country[row[ie]] = row[ic]
    F, A, B = lines(FINAL), lines(a.file24), lines(a.file25)
    same = len(F) == len(A) == len(B) and F[0] == A[0] == B[0] and all(
        x.split("\t", 1)[0] == y.split("\t", 1)[0] == z.split("\t", 1)[0] for x, y, z in zip(F[1:], A[1:], B[1:]))
    report("2  header + S1 row order identical to files 24 and 25", same, f"{len(F) - 1:,} rows")
    s1set_ok = set(x.split("\t", 1)[0] for x in F[1:]) == set(country)
    report("2b S1 set = test_source1", s1set_ok)
    fr_ok, b25_ok = True, True
    diff = {"US": 0, "India": 0, "France": 0}
    added = {"US": 0, "India": 0}
    removed = {"US": 0, "India": 0}
    for x, y, z in zip(F[1:], A[1:], B[1:]):
        s = x.split("\t", 1)[0]
        c = country[s]
        if c == "France":
            fr_ok &= x == z
        else:
            b25_ok &= y == z
            if x != y:
                sx, sy = set(ids(x)), set(ids(y))
                added[c] += len(sx - sy)
                removed[c] += len(sy - sx)
        diff[c] += x != y
    report("3  France rows byte-identical to file 25", fr_ok, f"France rows differing from file 24: {diff['France']:,}")
    report("4  file 25 US/India rows byte-identical to file 24", b25_ok)
    report("5  US/India rows changed vs file 24 (recovery only)", diff["US"] == 1139 and diff["India"] == 4370,
           f"US {diff['US']:,} rows (+{added['US']:,}/-{removed['US']:,} pairs), "
           f"India {diff['India']:,} rows (+{added['India']:,}/-{removed['India']:,} pairs)")
    C = lines(CAND)
    cand = {ln.split("\t", 1)[0]: set(ids(ln)) for ln in C[1:]}
    outside, dup, owner = 0, 0, {}
    for x in F[1:]:
        s = x.split("\t", 1)[0]
        m = ids(x)
        dup += len(m) != len(set(m))
        for rid in m:
            outside += rid not in cand.get(s, ())
            owner[rid] = owner.get(rid, 0) + 1
    multi = sum(1 for v in owner.values() if v > 1)
    n_cand = sum(len(v) for v in cand.values())
    report("6  matches inside candidates, unique ids, one owner per record", outside == 0 and dup == 0 and multi == 0,
           f"outside {outside}, duplicate-id rows {dup}, multi-owner records {multi}; "
           f"candidates {n_cand:,} = {n_cand / (len(C) - 1):.4f}/S1")
    if a.old_cand:
        old = lines(a.old_cand)
        miss = 0
        for ln in old[1:]:
            s = ln.split("\t", 1)[0]
            miss += len(set(ids(ln)) - cand.get(s, set()))
        report("7  new candidate file contains output_v11 candidates", miss == 0, f"missing {miss}")
    print("\nALL CHECKS PASS" if ok_all else "\nSOME CHECKS FAILED")
    return 0 if ok_all else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--file24", required=True)
    ap.add_argument("--file25", required=True)
    ap.add_argument("--s1", required=True, help="dataset/test/test_source1.tsv")
    ap.add_argument("--old-cand", default="", help="output_v11/candidate_pairs.tsv (optional)")
    sys.exit(main(ap.parse_args()))
