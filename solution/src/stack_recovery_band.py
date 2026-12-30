"""Stack the teammate's pruner-recovery pairs (file 29) that lie OUTSIDE a t01 candidate set onto a t01 file.

  python -m src.stack_recovery_band --t01-dir upload_queue/30_T01N_RC_FRV5 \
      --rec-dir upload_queue/29_REC_FRV5 --base24 upload_queue/24_FCX_RC_FRV4/matching_results.tsv \
      --out-dir data_cache/combo/T01N_REC --stage upload_queue/31_T01N_REC_FRV5

Why: file 29 = file 24 + recovery (pairs pruned away at t03 with pruner pp >= 0.003, text filter, recovery LightGBM,
file 24's taus + one-owner); LB 0.990032.  The t01 path re-decides every pair with pp >= 0.01 inside the main matcher,
so the recovery additions that are t01 candidates are superseded; the ones that are NOT t01 candidates (pp in
[0.003, 0.01), or cut by the cap of 10) are invisible to the t01 matcher and can be added unchanged.

Rules:
  recovery additions = US/India pairs of 29 not in 24;  band = recovery additions that are not in the t01 candidate file.
  A band pair (s1, rec) is dropped when rec is already matched to another S1 in the t01 file (one-owner; the t01
  matcher wins), or when two band pairs claim the same rec (none expected: 29 is one-owner).
  Matching = t01 file + kept band pairs (appended to the S1's list; rows, row order and every other row unchanged).
  Candidates = t01 candidate file + the recovery model's own candidates (29's candidate file minus output_v11), so the
  file stays "the exact set the models ran inference on" (problem statement, candidate_pairs.tsv).
Checks: France rows of the t01 file == France rows of 29 (both France v5); every match inside the new candidate file;
one row per test S1 in the test order; no duplicate id in a list; no record matched to two S1 beyond what the t01 file
already had; the official validator (--candidate --check-ids).  Writes stack.json + README.txt next to the files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
K = ["s1_id", "rec_id"]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.datapath import student_resource  # noqa: E402

SR = student_resource()
VALIDATOR = SR / "utils" / "validate_submission.py"
TEST_DIR = SR / "dataset" / "test"
CAND_V11 = ROOT / "output_v11" / "candidate_pairs.tsv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def read_rows(tsv: Path) -> pl.DataFrame:
    """(s1_id, ids) with the row order; ids = the raw comma list ("" when empty)."""
    d = pl.read_csv(tsv, separator="\t", quote_char=None, infer_schema=False)
    a, b = d.columns[:2]
    return d.select(pl.col(a).alias("s1_id"), pl.col(b).fill_null("").alias("ids")).with_row_index("row")


def pairs_of(rows: pl.DataFrame) -> pl.DataFrame:
    return (rows.filter(pl.col("ids") != "").select("s1_id", rec_id=pl.col("ids").str.split(","))
            .explode("rec_id").filter(pl.col("rec_id") != "").select(K))


def header_of(tsv: Path) -> str:
    with open(tsv, encoding="utf-8") as f:
        return f.readline().rstrip("\r\n")


def write_rows(rows: pl.DataFrame, add: pl.DataFrame, header: str, out: Path) -> int:
    """rows (row, s1_id, ids) + add (s1_id, rec_id) appended to each S1's list (sorted), same row order, LF endings."""
    extra = add.sort(K).group_by("s1_id", maintain_order=True).agg(pl.col("rec_id").str.join(",").alias("x"))
    r = rows.join(extra, on="s1_id", how="left").sort("row").with_columns(
        pl.when(pl.col("x").is_null()).then(pl.col("ids"))
        .when(pl.col("ids") == "").then(pl.col("x"))
        .otherwise(pl.col("ids") + "," + pl.col("x")).alias("ids"))
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(header + "\n")
        for s1, ids in zip(r["s1_id"].to_list(), r["ids"].to_list()):
            f.write(f"{s1}\t{ids}\n")
    return r.height


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--t01-dir", required=True, help="staged t01 folder (matching_results.tsv + candidate_pairs.tsv)")
    ap.add_argument("--rec-dir", default="upload_queue/29_REC_FRV5")
    ap.add_argument("--base24", default="upload_queue/24_FCX_RC_FRV4/matching_results.tsv")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stage", default=None)
    ap.add_argument("--no-validate", action="store_true")
    ap.add_argument("--cand-v11", default=str(CAND_V11),
                    help="the v1.1 candidate file (pruner pp >= 0.03 kept set); default output_v11/candidate_pairs.tsv")
    a = ap.parse_args(argv)
    t01d, recd, out = ROOT / a.t01_dir, ROOT / a.rec_dir, ROOT / a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    res: dict = dict(t01_dir=a.t01_dir, rec_dir=a.rec_dir, base24=a.base24,
                     t01_sha256=sha256(t01d / "matching_results.tsv"), rec_sha256=sha256(recd / "matching_results.tsv"))

    s1 = pl.read_parquet(ROOT / "data_cache" / "test_s1.parquet", columns=["entity_id", "country"]).rename(
        {"entity_id": "s1_id"})

    def tag(p: pl.DataFrame) -> pl.DataFrame:
        return p.join(s1, on="s1_id", how="left")

    t01_rows = read_rows(t01d / "matching_results.tsv")
    t01 = tag(pairs_of(t01_rows))
    rec = tag(pairs_of(read_rows(recd / "matching_results.tsv")))
    b24 = tag(pairs_of(read_rows(ROOT / a.base24)))
    assert t01["country"].null_count() == 0 and rec["country"].null_count() == 0
    assert t01_rows.height == s1.height, (t01_rows.height, s1.height)

    fr = lambda p: p.filter(pl.col("country") == "France").select(K)  # noqa: E731
    res["france_rows_equal_29"] = (fr(t01).join(fr(rec), on=K, how="anti").height == 0 and
                                   fr(rec).join(fr(t01), on=K, how="anti").height == 0)
    assert res["france_rows_equal_29"], "France pairs of the t01 file differ from 29's (both should be France v5)"

    usin = lambda p: p.filter(pl.col("country").is_in(["US", "India"]))  # noqa: E731
    rec_add = usin(rec).join(b24.select(K), on=K, how="anti")
    rec_rem = usin(b24).join(rec.select(K), on=K, how="anti")
    t01c_rows = read_rows(t01d / "candidate_pairs.tsv")
    t01c = pairs_of(t01c_rows)
    in_t01c = rec_add.join(t01c, on=K, how="semi")
    band = rec_add.join(t01c, on=K, how="anti")
    res.update(recovery_added_vs_24=rec_add.height, recovery_removed_vs_24=rec_rem.height,
               recovery_added_in_t01_candidates=in_t01c.height,
               recovery_added_in_t01_candidates_also_predicted_by_t01=in_t01c.join(t01, on=K, how="semi").height,
               band_pairs=band.height,
               band_by_country={c: int(band.filter(pl.col("country") == c).height) for c in ("US", "India")})

    owner = t01.select(pl.col("rec_id"), owner=pl.col("s1_id"))
    bj = band.join(owner, on="rec_id", how="left")
    conflict = bj.filter(pl.col("owner").is_not_null() & (pl.col("owner") != pl.col("s1_id")))
    already = bj.filter(pl.col("owner") == pl.col("s1_id"))
    keep = bj.filter(pl.col("owner").is_null()).select(*K, "country")
    dup = keep.group_by("rec_id").len().filter(pl.col("len") > 1)
    keep = keep.join(dup.select("rec_id"), on="rec_id", how="anti")
    res.update(band_dropped_owned_by_other_s1=conflict.height, band_already_in_t01=already.height,
               band_dropped_dup_rec=int(dup["len"].sum()) if dup.height else 0, band_kept=keep.height,
               band_kept_by_country={c: int(keep.filter(pl.col("country") == c).height) for c in ("US", "India")})

    # candidates: t01 set + the recovery model's own inference set (29's candidates minus output_v11)
    recc = pairs_of(read_rows(recd / "candidate_pairs.tsv"))
    v11c = pairs_of(read_rows(ROOT / a.cand_v11))
    rec_only_c = recc.join(v11c, on=K, how="anti")
    add_c = rec_only_c.join(t01c, on=K, how="anti")
    res.update(recovery_candidates_outside_v11=rec_only_c.height, candidates_added_to_t01=add_c.height,
               candidates_t01=t01c.height)
    assert keep.join(pl.concat([t01c, add_c]), on=K, how="anti").height == 0, "a kept band pair is not a candidate"

    mfile, cfile = out / "matching_results.tsv", out / "candidate_pairs.tsv"
    write_rows(t01_rows, keep.select(K), header_of(t01d / "matching_results.tsv"), mfile)
    write_rows(t01c_rows, add_c, header_of(t01d / "candidate_pairs.tsv"), cfile)

    # re-read and check
    new_rows = read_rows(mfile)
    new = tag(pairs_of(new_rows))
    newc = pairs_of(read_rows(cfile))
    per_list_dups = (new_rows.filter(pl.col("ids") != "").with_columns(pl.col("ids").str.split(","))
                     .filter(pl.col("ids").list.len() != pl.col("ids").list.unique().list.len()).height)
    multi = lambda p: int(p.group_by("rec_id").len().filter(pl.col("len") > 1).height)  # noqa: E731
    chk = dict(rows=new_rows.height == s1.height, order=new_rows["s1_id"].to_list() == t01_rows["s1_id"].to_list(),
               pairs=new.height == t01.height + keep.height, no_dup_in_list=per_list_dups == 0,
               inside_candidates=new.join(newc, on=K, how="anti").height == 0,
               multi_owner_not_increased=multi(new) <= multi(t01),
               france_unchanged=(fr(new).join(fr(t01), on=K, how="anti").height == 0 and
                                 fr(t01).join(fr(new), on=K, how="anti").height == 0),
               candidates_superset_t01=t01c.join(newc, on=K, how="anti").height == 0)
    res.update(checks=chk, checks_all=all(chk.values()), multi_owner_t01=multi(t01), multi_owner_new=multi(new),
               pairs_t01=t01.height, pairs_new=new.height, candidates_new=newc.height,
               candidates_per_s1=newc.height / s1.height,
               vs_29={c: dict(only_new=int(new.filter(pl.col("country") == c).join(rec, on=K, how="anti").height),
                              only_29=int(rec.filter(pl.col("country") == c).join(new, on=K, how="anti").height))
                      for c in ("US", "India", "France")},
               sha256=sha256(mfile), candidate_sha256=sha256(cfile))
    assert res["checks_all"], res["checks"]

    if not a.no_validate:
        cmd = [sys.executable, str(VALIDATOR), "--matching", str(mfile), "--candidate", str(cfile),
               "--test-dir", str(TEST_DIR), "--check-ids"]
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(out))
        (out / "validator.out").write_text(p.stdout + p.stderr, encoding="utf-8")
        res["validator"] = "PASS" if p.returncode == 0 else f"FAIL rc={p.returncode}"
        print(p.stdout[-1500:], p.stderr[-1500:])
        assert p.returncode == 0, "official validator failed (see validator.out)"

    # rough LB value of the kept band pairs: 29's recovery was +0.00028 LB (0.990032 - ~0.98975) for its net additions
    per_pair = 0.00028 / max(rec_add.height - rec_rem.height, 1)
    res["rough_lb_value_of_band"] = keep.height * per_pair
    (out / "stack.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    readme = [
        f"{Path(a.stage).name if a.stage else out.name}: {a.t01_dir} (US+India on the t01 candidate set, France v5) + "
        f"{res['band_kept']:,} recovery pairs of {a.rec_dir} that are outside the t01 candidate set "
        f"(US {res['band_kept_by_country']['US']:,}, India {res['band_kept_by_country']['India']:,}).",
        f"matching_results.tsv sha256 {res['sha256']}; candidate_pairs.tsv sha256 {res['candidate_sha256']} "
        f"(upload/package it with this file; {res['candidates_per_s1']:.3f} candidates per S1).",
        f"Recovery additions of 29 vs 24: {rec_add.height:,} (removed {rec_rem.height:,}); inside the t01 candidates "
        f"{in_t01c.height:,} (t01 predicts {res['recovery_added_in_t01_candidates_also_predicted_by_t01']:,} of them); "
        f"outside = band {band.height:,}: kept {keep.height:,}, dropped {conflict.height:,} (record owned by another S1 "
        f"in the t01 file), {res['band_dropped_dup_rec']} (same record twice), {already.height:,} already present.",
        f"Checks: {'PASS' if res['checks_all'] else 'FAIL'} {json.dumps(chk)}; validator {res.get('validator', 'skipped')}.",
        f"vs 29 (pairs only in this file / only in 29): {json.dumps(res['vs_29'])}.",
        f"Rough LB value of the kept band pairs (29's LB gain per net recovery pair x kept): "
        f"+{res['rough_lb_value_of_band']:.5f}.  READ: delta = LB(this) - LB(t01 file) if both are uploaded.",
        f"Rebuild: python -m src.stack_recovery_band --t01-dir {a.t01_dir} --rec-dir {a.rec_dir} --base24 {a.base24} "
        f"--out-dir {a.out_dir}" + (f" --stage {a.stage}" if a.stage else ""), ""]
    (out / "README.txt").write_text("\n".join(readme), encoding="utf-8")
    if a.stage:
        st = ROOT / a.stage
        st.mkdir(parents=True, exist_ok=True)
        for n in ("matching_results.tsv", "candidate_pairs.tsv", "README.txt", "stack.json", "validator.out"):
            if (out / n).exists():
                shutil.copyfile(out / n, st / n)
        assert sha256(st / "matching_results.tsv") == res["sha256"]
    print(json.dumps({k: v for k, v in res.items() if k not in ("checks",)}, indent=1, default=str))
    return res


if __name__ == "__main__":
    main()
