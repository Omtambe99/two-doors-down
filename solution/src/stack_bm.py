"""Stack the teammate's blocking-miss (BM) recovery (TRANSFERHARSH2) onto any base submission.

  BM pairs      = pairs in <bm-new>/matching_results.tsv  not in <bm-base>/matching_results.tsv   (US/India only)
  BM displaced  = pairs in <bm-base>/matching_results.tsv not in <bm-new>/matching_results.tsv   (teammate's removals)
  BM candidates = pairs in <bm-new>/candidate_pairs.tsv   not in <bm-base>/candidate_pairs.tsv

Rule per BM pair (s, r) on the base file (conservative: the base matcher wins every conflict it did not share with 29):
  (a) (s, r) already predicted by the base                     -> skip   ("present")
  (b) r owned by another S1 s' in the base:
        (s', r) is one of the teammate's displaced pairs       -> displace: drop (s', r), add (s, r)
        otherwise                                              -> skip   ("owned_other")
  (c) r not predicted by the base                              -> add
Matching: dropped ids leave their list (other ids keep their order), added ids are appended (sorted) to the S1's list;
every other row is byte-identical to the base; header and row order identical.  Candidates: base candidate file + the BM
candidates appended (sorted) to each S1's list.  Optional --france-dir/--france-ref: France rows replaced by --france-dir's
after asserting that the output's France rows equal --france-ref's (France-only swap, e.g. France v6).

  python src/stack_bm.py --base-dir upload_queue/33_T01X_REC_FRV5 --bm-new <TRANSFERHARSH2>/final
                         --bm-base upload_queue/29_REC_FRV5 --out-dir upload_queue/37_T01X_REC_BM_FRV5
                         [--union-dir data_cache/TRANSFERSAHIL4/pre_pruner_test] [--france-eq upload_queue/25_FCXRC_FRV5]
                         [--france-dir upload_queue/27_FCXRC_FRV6 --france-ref upload_queue/25_FCXRC_FRV5] [--no-validator]
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "16")
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.datapath import student_resource  # noqa: E402

SR = student_resource()
K = ["s1_id", "rec_id"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def rows(p):
    t = Path(p).read_bytes().decode("utf-8")
    assert "\r" not in t, f"{p}: CR found"
    t = t.split("\n")
    assert t[-1] == "", f"{p}: no trailing newline"
    return t[0], t[1:-1]


def explode(lines):
    df = pl.DataFrame({"s1_id": [l.split("\t", 1)[0] for l in lines], "ids": [l.split("\t", 1)[1] for l in lines]})
    return df.with_columns(pl.col("ids").str.split(",")).explode("ids").filter(pl.col("ids") != "").rename({"ids": "rec_id"})


def s1s(lines):
    return [l.split("\t", 1)[0] for l in lines]


def by_country(df, ctry):
    d = df.join(ctry, on="s1_id", how="left").group_by("country").len()
    return {c: int(n) for c, n in d.iter_rows()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--bm-new", required=True)
    ap.add_argument("--bm-base", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--union-dir", default=str(ROOT / "data_cache" / "TRANSFERSAHIL4" / "pre_pruner_test"))
    ap.add_argument("--france-eq", action="append", default=[], help="dir(s) whose France rows the output must equal")
    ap.add_argument("--france-dir", default=None)
    ap.add_argument("--france-ref", default=None)
    ap.add_argument("--note", default="")
    ap.add_argument("--no-validator", action="store_true")
    a = ap.parse_args(argv)
    base, bnew, bold, out = Path(a.base_dir), Path(a.bm_new), Path(a.bm_base), Path(a.out_dir)
    assert not (out / "matching_results.tsv").exists(), f"{out} already has a matching_results.tsv (never overwrite)"

    ctry = pl.read_parquet(ROOT / "data_cache" / "test_s1.parquet", columns=["entity_id", "country"]).rename({"entity_id": "s1_id"})
    cmap = dict(zip(ctry["s1_id"].to_list(), ctry["country"].to_list()))
    hB, mB = rows(base / "matching_results.tsv"); hBc, cB = rows(base / "candidate_pairs.tsv")
    hN, mN = rows(bnew / "matching_results.tsv"); hNc, cN = rows(bnew / "candidate_pairs.tsv")
    hO, mO = rows(bold / "matching_results.tsv"); hOc, cO = rows(bold / "candidate_pairs.tsv")
    assert hB == hN == hO and hBc == hNc == hOc, "headers differ"
    order = s1s(mB)
    assert len(order) == len(cmap) == len(set(order)) and set(order) == set(cmap), "base rows != test S1"
    for x in (mN, mO, cB, cN, cO):
        assert s1s(x) == order, "row order differs"
    res = {"base_dir": str(base), "bm_new": str(bnew), "bm_base": str(bold),
           "sha_base_matching": sha(base / "matching_results.tsv"), "sha_base_candidates": sha(base / "candidate_pairs.tsv"),
           "sha_bm_new_matching": sha(bnew / "matching_results.tsv"), "sha_bm_new_candidates": sha(bnew / "candidate_pairs.tsv"),
           "sha_bm_base_matching": sha(bold / "matching_results.tsv"), "sha_bm_base_candidates": sha(bold / "candidate_pairs.tsv")}
    chk = {}

    # ---- the teammate's delta (bm-new vs bm-base) ----
    eB, eN, eO = explode(mB), explode(mN), explode(mO)
    ecB, ecN, ecO = explode(cB), explode(cN), explode(cO)
    bm = eN.join(eO, on=K, how="anti").join(ctry, on="s1_id")
    disp = eO.join(eN, on=K, how="anti").join(ctry, on="s1_id")
    bmc = ecN.join(ecO, on=K, how="anti").join(ctry, on="s1_id")
    res["bm_pairs"] = bm.height; res["bm_pairs_by_country"] = by_country(bm.select(K), ctry)
    res["bm_displaced"] = disp.height; res["bm_displaced_by_country"] = by_country(disp.select(K), ctry)
    res["bm_candidates"] = bmc.height; res["bm_candidates_by_country"] = by_country(bmc.select(K), ctry)
    chk["bm_no_france"] = bm.filter(pl.col("country") == "France").height == 0 and \
        disp.filter(pl.col("country") == "France").height == 0 and bmc.filter(pl.col("country") == "France").height == 0
    chk["bm_new_france_rows_eq_bm_base"] = all(x == y for x, y in zip(mN, mO) if cmap[x.split("\t", 1)[0]] == "France")
    chk["bm_new_cands_superset_bm_base"] = ecO.join(ecN, on=K, how="anti").height == 0
    chk["bm_pairs_are_bm_candidates"] = bm.join(bmc, on=K, how="anti").height == 0
    chk["bm_one_owner"] = bm["rec_id"].n_unique() == bm.height
    # classify the teammate's removals: record now owned by another S1 through a BM pair (one-owner) or not
    dcl = disp.join(bm.select(pl.col("rec_id"), pl.col("s1_id").alias("s_new")), on="rec_id", how="left")
    res["bm_displaced_one_owner"] = dcl.filter(pl.col("s_new").is_not_null() & (pl.col("s_new") != pl.col("s1_id"))).height
    res["bm_displaced_other"] = disp.height - res["bm_displaced_one_owner"]

    # ---- disjointness: BM pairs/candidates vs the base's candidate file and the blocking union ----
    res["bm_pairs_in_base_candidates"] = bm.join(ecB, on=K, how="semi").height
    res["bm_candidates_in_base_candidates"] = bmc.join(ecB, on=K, how="semi").height
    chk["bm_pairs_disjoint_base_candidates"] = res["bm_pairs_in_base_candidates"] == 0
    un_dir = Path(a.union_dir)
    if un_dir.exists():
        n_in = 0
        for c in ("US", "India"):
            un = pl.scan_parquet(un_dir / f"cand_test_{c}.parquet").select(K)
            n_in += un.join(bmc.lazy().select(K), on=K, how="semi").collect().height
        res["bm_candidates_in_blocking_union"] = n_in
        chk["bm_candidates_outside_union"] = n_in == 0

    # ---- apply the rule on the base ----
    own_b = eB.group_by("rec_id").agg(pl.col("s1_id").n_unique().alias("n"))
    res["base_multi_owner"] = own_b.filter(pl.col("n") > 1).height
    owner = eB.unique("rec_id", keep="first").select("rec_id", pl.col("s1_id").alias("owner"))
    x = (bm.select(*K, "country")
         .join(eB.select(K).with_columns(present=pl.lit(True)), on=K, how="left")
         .join(owner, on="rec_id", how="left")
         .join(disp.select(pl.col("s1_id").alias("owner"), "rec_id").with_columns(tm_disp=pl.lit(True)),
               on=["owner", "rec_id"], how="left"))
    x = x.with_columns(status=pl.when(pl.col("present").is_not_null()).then(pl.lit("present"))
                       .when(pl.col("owner").is_null()).then(pl.lit("add"))
                       .when(pl.col("tm_disp").is_not_null()).then(pl.lit("displace"))
                       .otherwise(pl.lit("skip_owned_other")))
    st = x.group_by("country", "status").len().sort("country", "status")
    res["status_by_country"] = {}
    for c, s, n in st.iter_rows():
        res["status_by_country"].setdefault(c, {})[s] = int(n)
    adds = x.filter(pl.col("status").is_in(["add", "displace"])).select(K)
    rems = x.filter(pl.col("status") == "displace").select(pl.col("owner").alias("s1_id"), "rec_id")
    res["added"] = adds.height; res["displaced"] = rems.height
    res["teammate_displaced_present_in_base"] = disp.join(eB, on=K, how="semi").height
    res["teammate_displaced_not_applied"] = disp.join(rems, on=K, how="anti").join(eB, on=K, how="semi").height
    add_map, rem_map = {}, {}
    for s, r in adds.sort(K).iter_rows():
        add_map.setdefault(s, []).append(r)
    for s, r in rems.iter_rows():
        rem_map.setdefault(s, set()).add(r)
    touched = set(add_map) | set(rem_map)

    new_m = []
    for l in mB:
        s, ids = l.split("\t", 1)
        if s in touched:
            lst = [i for i in ids.split(",") if i and i not in rem_map.get(s, ())] + add_map.get(s, [])
            l = f"{s}\t{','.join(lst)}"
        new_m.append(l)
    res["rows_changed_by_bm"] = sum(p != q for p, q in zip(new_m, mB))

    # ---- optional France swap ----
    if a.france_dir:
        hF, mF = rows(Path(a.france_dir) / "matching_results.tsv"); hR, mR = rows(Path(a.france_ref) / "matching_results.tsv")
        assert hF == hR == hB and s1s(mF) == order and s1s(mR) == order
        swapped = []
        for l, f, r in zip(new_m, mF, mR):
            if cmap[l.split("\t", 1)[0]] == "France":
                assert l == r, "base France row != --france-ref France row"
                swapped.append(f)
            else:
                assert f == r, "--france-dir differs from --france-ref outside France"
                swapped.append(l)
        res["france_rows_swapped_changed"] = sum(p != q for p, q in zip(swapped, new_m))
        res["france_dir"], res["france_ref"] = a.france_dir, a.france_ref
        new_m = swapped

    # ---- candidates ----
    bmc_add = bmc.select(K).join(ecB, on=K, how="anti")
    cadd = {}
    for s, r in bmc_add.sort(K).iter_rows():
        cadd.setdefault(s, []).append(r)
    new_c = []
    for l in cB:
        s, ids = l.split("\t", 1)
        if s in cadd:
            lst = [i for i in ids.split(",") if i] + cadd[s]
            l = f"{s}\t{','.join(lst)}"
        new_c.append(l)

    out.mkdir(parents=True, exist_ok=True)
    (out / "matching_results.tsv").write_bytes(("\n".join([hB] + new_m) + "\n").encode("utf-8"))
    (out / "candidate_pairs.tsv").write_bytes(("\n".join([hBc] + new_c) + "\n").encode("utf-8"))

    # ---- checks, re-read from disk ----
    h2, m2 = rows(out / "matching_results.tsv"); h2c, c2 = rows(out / "candidate_pairs.tsv")
    chk["header"] = h2 == hB and h2c == hBc
    chk["rows_1732544"] = len(m2) == len(c2) == len(mB) == 1732544
    chk["row_order_eq_base"] = s1s(m2) == order and s1s(c2) == order
    chk["one_tab_no_space_cr"] = all(l.count("\t") == 1 and " " not in l for l in m2) and \
        all(l.count("\t") == 1 and " " not in l for l in c2)
    fr_src = rows(Path(a.france_dir) / "matching_results.tsv")[1] if a.france_dir else mB
    chk["untouched_rows_byte_identical"] = all(
        (l == f) if cmap[l.split("\t", 1)[0]] == "France" else (l == b)
        for l, b, f in zip(m2, mB, fr_src) if l.split("\t", 1)[0] not in touched)
    chk["france_rows_eq_" + ("france_dir" if a.france_dir else "base")] = all(
        l == f for l, f in zip(m2, fr_src) if cmap[l.split("\t", 1)[0]] == "France")
    for d in a.france_eq:
        _, mq = rows(Path(d) / "matching_results.tsv")
        chk[f"france_rows_eq_{Path(d).name}"] = s1s(mq) == order and all(
            l == q for l, q in zip(m2, mq) if cmap[l.split("\t", 1)[0]] == "France")
    e2, ec2 = explode(m2), explode(c2)
    chk["no_dup_pairs"] = e2.height == e2.unique().height
    chk["no_multi_owner"] = e2.group_by("rec_id").agg(pl.col("s1_id").n_unique().alias("n")).filter(pl.col("n") > 1).height == 0
    chk["preds_inside_candidates"] = e2.join(ec2, on=K, how="anti").height == 0
    chk["no_dup_candidates"] = ec2.height == ec2.unique().height
    chk["candidates_superset_base"] = ecB.join(ec2, on=K, how="anti").height == 0
    chk["candidates_superset_bm_candidates"] = bmc.select(K).join(ec2, on=K, how="anti").height == 0
    chk["candidates_eq_base_plus_bm"] = ec2.height == ecB.height + bmc_add.height
    usin = lambda e: e.join(ctry, on="s1_id").filter(pl.col("country") != "France").select(K)  # noqa: E731
    exp = pl.concat([usin(eB).join(rems, on=K, how="anti"), adds])
    got = usin(e2)
    chk["usin_pairs_eq_base_minus_displaced_plus_added"] = got.height == exp.height and \
        got.join(exp, on=K, how="anti").height == 0 and exp.join(got, on=K, how="anti").height == 0
    res["pairs_base"], res["pairs_out"] = eB.height, e2.height
    res["candidates_base"], res["candidates_out"] = ecB.height, ec2.height
    res["candidates_per_s1_base"] = round(ecB.height / len(order), 4)
    res["candidates_per_s1_out"] = round(ec2.height / len(order), 4)
    res["kept_fraction_of_bm_net"] = round((adds.height - rems.height) / (bm.height - disp.height), 4)

    if not a.no_validator:
        p = subprocess.run([sys.executable, str(SR / "utils" / "validate_submission.py"), "--matching", "matching_results.tsv",
                            "--candidate", "candidate_pairs.tsv", "--test-dir", str(SR / "dataset" / "test"), "--check-ids"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(out))
        (out / "validator.out").write_text(p.stdout + p.stderr, encoding="utf-8")
        chk["validator_check_ids"] = p.returncode == 0 and "PASS" in p.stdout
        res["validator_tail"] = p.stdout[-400:]
    res["checks"] = chk
    res["all_pass"] = all(chk.values())
    res["sha256_matching"] = sha(out / "matching_results.tsv")
    res["sha256_candidates"] = sha(out / "candidate_pairs.tsv")
    res["argv"] = sys.argv[1:] if argv is None else argv
    (out / "stack.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, indent=1, default=str))
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
