"""Standalone check (stdlib only) of a blocking-miss build against the 0.990032 file it extends.

  python verify_bmiss.py --new <dir with matching_results.tsv + candidate_pairs.tsv> --base <dir of the 0.990032 final>
                         --file25 <25_FCXRC_FRV5/matching_results.tsv> --s1 <dataset/test/test_source1.tsv>

Checks: identical header/row order; France rows byte-identical to the base and to file 25; the new candidate file contains
the base candidate file in every row; every added candidate is a US/India pair; every match is inside the new candidates;
unique ids per row; one owner per record; US/India changes are additions of new-candidate pairs plus one-owner removals.
"""
import argparse
import csv
import hashlib
import os
import sys

csv.field_size_limit(2**31 - 1)


def lines(p):
    with open(p, "r", encoding="utf-8", newline="") as f:
        t = f.read()
    assert "\r" not in t
    ln = t.split("\n")
    assert ln[-1] == ""
    return ln[:-1]


def ids(line):
    return set(x for x in line.split("\t", 1)[1].split(",") if x)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(a):
    ok = True

    def rep(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    country = {}
    with open(a.s1, "r", encoding="utf-8", newline="") as f:
        r = csv.reader(f, delimiter="\t")
        h = next(r)
        for row in r:
            country[row[h.index("entity_id")]] = row[h.index("country")]
    N, B, F25 = (lines(os.path.join(a.new, "matching_results.tsv")), lines(os.path.join(a.base, "matching_results.tsv")),
                 lines(a.file25))
    NC, BC = lines(os.path.join(a.new, "candidate_pairs.tsv")), lines(os.path.join(a.base, "candidate_pairs.tsv"))
    print("sha256 new matching  ", sha(os.path.join(a.new, "matching_results.tsv")))
    print("sha256 new candidates", sha(os.path.join(a.new, "candidate_pairs.tsv")))
    order = [x.split("\t", 1)[0] for x in N] == [x.split("\t", 1)[0] for x in B] == [x.split("\t", 1)[0] for x in F25] \
        == [x.split("\t", 1)[0] for x in NC] == [x.split("\t", 1)[0] for x in BC]
    rep("header + row order identical (new, base, file 25, both candidate files)", order and N[0] == B[0], f"{len(N) - 1:,} rows")
    fr = all(x == y == z for x, y, z in zip(N[1:], B[1:], F25[1:]) if country[x.split("\t", 1)[0]] == "France")
    rep("France rows byte-identical to the base and to file 25", fr)
    nc = {x.split("\t", 1)[0]: ids(x) for x in NC[1:]}
    bc = {x.split("\t", 1)[0]: ids(x) for x in BC[1:]}
    sup = all(bc[s] <= nc[s] for s in bc)
    added = {s: nc[s] - bc[s] for s in nc}
    fr_added = sum(len(v) for s, v in added.items() if country[s] == "France")
    n_add = sum(len(v) for v in added.values())
    rep("new candidates contain the base candidates in every row; no France candidates added", sup and fr_added == 0,
        f"added {n_add:,}; per S1 {sum(len(v) for v in bc.values()) / len(bc):.4f} -> {sum(len(v) for v in nc.values()) / len(nc):.4f}")
    outside, dup, own = 0, 0, {}
    for x in N[1:]:
        s = x.split("\t", 1)[0]
        m = [i for i in x.split("\t", 1)[1].split(",") if i]
        dup += len(m) != len(set(m))
        for i in m:
            outside += i not in nc[s]
            own[i] = own.get(i, 0) + 1
    rep("matches inside new candidates, unique ids, one owner per record", outside == 0 and dup == 0 and
        sum(v > 1 for v in own.values()) == 0, f"outside {outside}, dup rows {dup}, multi-owner {sum(v > 1 for v in own.values())}")
    stats = {"US": [0, 0, 0, 0], "India": [0, 0, 0, 0]}
    bad_add = 0
    for x, y in zip(N[1:], B[1:]):
        s = x.split("\t", 1)[0]
        c = country[s]
        if c == "France" or x == y:
            continue
        a_, r_ = ids(x) - ids(y), ids(y) - ids(x)
        bad_add += len(a_ - added[s])
        st = stats[c]
        st[0] += 1
        st[1] += len(a_)
        st[2] += len(r_)
        st[3] += len(a_ & added[s])
    rep("every US/India addition is a newly added candidate pair", bad_add == 0,
        " | ".join(f"{c}: {v[0]:,} rows, +{v[1]:,} (new-candidate {v[3]:,}) / -{v[2]:,}" for c, v in stats.items()))
    print("\nALL CHECKS PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--file25", required=True)
    ap.add_argument("--s1", required=True)
    sys.exit(main(ap.parse_args()))
