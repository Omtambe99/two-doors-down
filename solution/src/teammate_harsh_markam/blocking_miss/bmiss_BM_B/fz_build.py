"""BM_B test file: current final (TRANSFERHARSH1/final) + BM_A reverse-blocking proposals (cef, rbp >= 0.8)
[+ BM_B proposal sets given as name:tag:cut, e.g. fz:noce:0.8 (fuzzy-name, BM_B/fz) hk:noce:0.8 (rare house token,
BM_B/hk, India only); each must be disjoint from BM_A's full proposal set; the union must have no duplicate pair].

US/India rows = two-tau (teammate taus) + one-owner over [teammate kept p] + [recovery extras rn >= 0.2, rp] +
[proposals]; France rows byte-identical to the final file; row order identical; candidate file = final candidates +
exactly the proposals that entered the decision.  First checks that the decision WITHOUT proposals reproduces the final
US/India rows (0 mismatches).
  python fz_build.py <out_dir> [name:tag:cut ...]
"""
import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import hashlib
import json
import os
import subprocess
import sys
os.environ.setdefault("POLARS_MAX_THREADS", "8")
from pathlib import Path  # noqa: E402
import polars as pl  # noqa: E402

S3 = Path(_TM_ROOT + "/ber_stage3")
FINAL = Path(_TM_ROOT + "/TRANSFERHARSH1/final")
REC = Path(_TM_ROOT + "/recovery/B1")
BMA = Path(_TM_ROOT + "/bmiss/BM_A/v2")
BMB = Path(_TM_ROOT + "/bmiss/BM_B")
K = ["s1_id", "rec_id"]
TAUS = {"US": (0.54, 0.78), "India": (0.48, 0.75)}
A_CUT = 0.8


def two_tau(s, t1, t2):
    x = s.sort(["s1_id", "score", "rec_id"], descending=[False, True, False]).with_columns(rk=pl.int_range(pl.len()).over("s1_id"))
    gate = x.filter((pl.col("rk") == 0) & (pl.col("score") >= t1)).select("s1_id")
    return x.join(gate, on="s1_id", how="semi").filter((pl.col("rk") == 0) | (pl.col("score") >= t2)).select(K)


def decide(s, c):
    pred = two_tau(s, *TAUS[c]).join(s, on=K, how="left")
    pred = pred.filter(pl.col("score") == pl.col("score").max().over("rec_id"))
    return pred.sort(["rec_id", "s1_id"]).unique("rec_id", keep="first", maintain_order=True).select(K)


def rows_of(pred):
    g = pred.group_by("s1_id").agg(pl.col("rec_id").sort().str.join(","))
    return dict(zip(g["s1_id"].to_list(), g["rec_id"].to_list()))


def main(out, specs):
    out.mkdir(parents=True, exist_ok=True)
    base = (FINAL / "matching_results.tsv").read_text(encoding="utf-8").split("\n")
    assert base[0] == "source1_entity_id\tmatched_entity_ids" and base[-1] == ""
    s1c = dict(pl.read_parquet(S3 / "data/s1_country.parquet").iter_rows())
    cur = {ln.split("\t")[0]: ln.split("\t")[1] for ln in base[1:-1]}
    new_rows, adds, stats = {}, [], {}
    for c in ("US", "India"):
        kept = pl.read_parquet(S3 / f"data/op_ce2x_rc/pred_test_{c}.parquet", columns=K + ["p"]).rename({"p": "score"})
        ex = pl.read_parquet(REC / f"rp_test_{c}.parquet", columns=K + ["rn", "rp"]).filter(pl.col("rn") >= 0.2) \
            .select(K + [pl.col("rp").alias("score")])
        un = pl.read_parquet(S3 / f"data/prepruner/pre_pruner_test/cand_test_{c}.parquet", columns=K)
        pa = pl.read_parquet(BMA / f"rbp_test_cef_{c}.parquet").filter(pl.col("rbp") >= A_CUT) \
            .select(K + [pl.col("rbp").alias("score")])
        props, extra = [pa], {}
        bma_all = pl.read_parquet(BMA / f"pf_test_{c}.parquet", columns=K)
        for spec in specs:
            nm, tg, ct = spec.split(":")
            f = BMB / nm / f"rbp_test_{tg}_{c}.parquet"
            if not f.exists():
                continue
            pz = pl.read_parquet(f).filter(pl.col("rbp") >= float(ct)).select(K + [pl.col("rbp").alias("score")])
            assert pz.join(bma_all, on=K, how="semi").height == 0
            props.append(pz)
            extra[nm] = pz
        pr = pl.concat(props)
        assert pr.select(K).is_duplicated().sum() == 0
        assert pr.join(un, on=K, how="semi").height == 0, "proposal inside the blocking union"
        assert pr.join(kept, on=K, how="semi").height == 0 and pr.join(ex, on=K, how="semi").height == 0
        b = pl.concat([kept, ex])
        rb = rows_of(decide(b, c))
        mism = sum(rb.get(s, "") != cur[s] for s in cur if s1c[s] == c)
        print(f"{c}: baseline reproduction mismatches vs final: {mism}", flush=True)
        assert mism == 0, "baseline decision does not reproduce the final file"
        pm = decide(pl.concat([b, pr]), c)
        rm = rows_of(pm)
        for s in cur:
            if s1c[s] == c:
                new_rows[s] = rm.get(s, "")
        adds.append(pr.select(K))
        n_s1 = sum(1 for s in cur if s1c[s] == c)
        stats[c] = dict(n_s1=n_s1, bma_proposals=pa.height, bma_predicted=pm.join(pa, on=K, how="semi").height,
                        **{f"{nm}_proposals": z.height for nm, z in extra.items()},
                        **{f"{nm}_predicted": pm.join(z, on=K, how="semi").height for nm, z in extra.items()},
                        **{f"{nm}_per_s1": round(z.height / n_s1, 5) for nm, z in extra.items()},
                        rows_changed=sum(new_rows[s] != cur[s] for s in cur if s1c[s] == c), predicted_pairs=pm.height)
        stats[c]["bma_per_s1"] = round(stats[c]["bma_proposals"] / n_s1, 5)
        print(c, stats[c], flush=True)
    lines = [base[0]]
    for ln in base[1:-1]:
        s, m = ln.split("\t")
        lines.append(ln if s1c[s] == "France" else f"{s}\t{new_rows[s]}")
    (out / "matching_results.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    add = {}
    for s, r in pl.concat(adds).iter_rows():
        add.setdefault(s, set()).add(r)
    cl = (FINAL / "candidate_pairs.tsv").read_text(encoding="utf-8").split("\n")
    assert cl[-1] == ""
    newc, n_c, n_old = [cl[0]], 0, 0
    for ln in cl[1:-1]:
        s, m = ln.split("\t")
        ids = set(filter(None, m.split(",")))
        n_old += len(ids)
        if s in add:
            assert not (ids & add[s])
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
    n_usin = sum(1 for s in cur if s1c[s] in ("US", "India"))
    sys.path.insert(0, str(S3))
    from paths import VALIDATOR, TEST_DIR
    pr_ = subprocess.run([sys.executable, str(VALIDATOR), "--matching", str(out / "matching_results.tsv"), "--candidate",
                          str(out / "candidate_pairs.tsv"), "--test-dir", str(TEST_DIR)], capture_output=True, text=True,
                         encoding="utf-8", errors="replace")
    h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    fr_same = all(lines[i] == base[i] for i in range(1, len(base) - 1) if s1c[base[i].split("\t")[0]] == "France")
    order_same = [ln.split("\t")[0] for ln in lines] == [ln.split("\t")[0] for ln in base[:-1]]
    ch_fr = sum(1 for i in range(1, len(base) - 1) if s1c[base[i].split("\t")[0]] == "France" and lines[i] != base[i])
    meta = dict(bma_cut=A_CUT, extra_sets=specs, **stats, france_rows_identical=fr_same, france_rows_changed=ch_fr,
                row_order_identical=order_same,
                candidates_before=n_old, candidates_after=n_c, cands_per_s1_before=round(n_old / (len(newc) - 1), 4),
                cands_per_s1_after=round(n_c / (len(newc) - 1), 4), added_per_usin_s1=round((n_c - n_old) / n_usin, 5),
                pairs_outside_candidates=outside, records_with_2plus_owners=sum(v > 1 for v in owners.values()),
                validator="PASS" if pr_.returncode == 0 and "PASS" in pr_.stdout else "FAIL",
                validator_tail=pr_.stdout[-600:],
                sha256_matching=h(out / "matching_results.tsv"), sha256_candidates=h(out / "candidate_pairs.tsv"))
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
