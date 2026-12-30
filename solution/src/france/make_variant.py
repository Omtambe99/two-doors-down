"""Build a France-only variant of a submission file: every non-France row stays byte-identical to the base.

  python -m src.france.make_variant --base output_v1/matching_results.tsv \
      --scores data_cache/v1/b/pred_test_France.parquet --score-col p --tau1 0.47 --tau2 0.99 \
      --candidates output_v1/candidate_pairs.tsv --out-dir data_cache/fr/probe_demo/tau2_0.99

France predictions (country = France in test_source1), in this order:
  1. --france-pairs FILE        use these (s1_id, rec_id) pairs as the France predictions, or else
     --scores FILE --tau1 --tau2 apply v1's two-threshold policy to (s1_id, rec_id, score): an S1 gets its top-1
                                 record when top-1 score >= tau1 (ties: rec_id ascending), then every other candidate
                                 with score >= tau2;
  2. --drop-pairs FILE          optional: remove these pairs (rule probes, e.g. a class of suspicious extensions);
  3. --add-pairs FILE           optional: add these pairs;
  4. --one-owner                optional: a record predicted for 2+ France S1 keeps only its best-scoring claimant
                                 (needs --scores).
Pair files: .parquet / .tsv / .csv with columns s1_id, rec_id (score files also need the --score-col column).

Checks (any failure = exit code 1, and the file is written with a .FAILED suffix instead):
  base header / one row per test S1 / S1 order = test_source1.tsv order; France pairs only for France S1 and only
  France S2/S3 records that exist; no duplicate pair; every non-France line byte-identical to the base (re-read from
  the written file); France matches a subset of the candidates when --candidates (candidate_pairs.tsv, streamed) or
  --candidate-pairs (pair file) is given; the official validator (utils/validate_submission.py --check-ids, on the
  matching file; it runs with cwd = out-dir so it never picks up an unrelated output/candidate_pairs.tsv; pass
  --validator-candidates to also give it the candidate file: needs ~10+ GB RAM for the full 95M-pair file).
Writes <out-dir>/matching_results.tsv, manifest.json (inputs + sha256, thresholds, counts, diff vs base, France
profile, checks) and validator.out.  Refuses to write into output/, output_v1/, output_v11/ or submission/.
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "5")

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
from src.datapath import student_resource  # noqa: E402

SR = student_resource()
TEST_DIR = SR / "dataset" / "test"
VALIDATOR = SR / "utils" / "validate_submission.py"
CACHE = ROOT / "data_cache"
PROTECTED = [ROOT / d for d in ("output", "output_v1", "output_v11", "submission")]
HEADER = "source1_entity_id\tmatched_entity_ids"
LOG = ROOT / "eda_outputs" / "06c_france_policy.log"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def read_pairs(path: str, score_col: str | None = None) -> pl.DataFrame:
    p = Path(path)
    cols = ["s1_id", "rec_id"] + ([score_col] if score_col else [])
    if p.suffix == ".parquet":
        df = pl.read_parquet(p, columns=cols)
    else:
        df = pl.read_csv(p, separator="\t" if p.suffix in (".tsv", ".txt") else ",", infer_schema=False,
                         columns=cols)
        if score_col:
            df = df.with_columns(pl.col(score_col).cast(pl.Float64))
    df = df.with_columns(pl.col("s1_id", "rec_id").cast(pl.String))
    if score_col:
        df = df.rename({score_col: "score"})
    if df["s1_id"].null_count() or df["rec_id"].null_count():
        raise ValueError(f"{path}: null ids")
    return df


def test_s1() -> pl.DataFrame:
    """entity_id, country in test_source1.tsv row order (parquet cache if present, else the raw TSV)."""
    cache = CACHE / "test_s1.parquet"
    if cache.exists():
        return pl.read_parquet(cache, columns=["row_idx", "entity_id", "country"]).sort("row_idx").drop("row_idx")
    return pl.read_csv(TEST_DIR / "test_source1.tsv", separator="\t", infer_schema=False, quote_char='"',
                       columns=["entity_id", "country"])


def country_records(country: str) -> pl.DataFrame:
    """rec_id of the test S2/S3 records of one country (parquet cache; raw TSV fallback on ids+last column)."""
    out = []
    for s in ("s2", "s3"):
        cache = CACHE / f"test_{s}.parquet"
        if cache.exists():
            out.append(pl.read_parquet(cache, columns=["entity_id", "country"]).filter(pl.col("country") == country)
                       .select(pl.col("entity_id").alias("rec_id")))
        else:
            ids = []
            with open(TEST_DIR / f"test_source{s[1]}.tsv", encoding="utf-8") as f:
                next(f)
                for line in f:
                    if line.strip() and line.rstrip("\n").rsplit("\t", 1)[-1].strip() == country:
                        ids.append(line.split("\t", 1)[0].strip())
            out.append(pl.DataFrame({"rec_id": ids}))
    return pl.concat(out)


def two_tau(scores: pl.DataFrame, tau1: float, tau2: float) -> pl.DataFrame:
    """v1 policy (baseline_v0.apply_policy) with deterministic ties: rank by score desc, then rec_id asc."""
    x = scores.sort(["s1_id", "score", "rec_id"], descending=[False, True, False]).with_columns(
        rk=pl.int_range(pl.len()).over("s1_id"))
    gate = x.filter((pl.col("rk") == 0) & (pl.col("score") >= tau1)).select("s1_id")
    return x.join(gate, on="s1_id", how="semi").filter((pl.col("rk") == 0) | (pl.col("score") >= tau2)).select(
        "s1_id", "rec_id")


def one_owner(pred: pl.DataFrame, scores: pl.DataFrame) -> pl.DataFrame:
    x = pred.join(scores.select("s1_id", "rec_id", "score"), on=["s1_id", "rec_id"], how="left")
    if x["score"].null_count():
        raise ValueError("--one-owner: some predicted pairs have no score")
    return x.filter(pl.col("score") == pl.col("score").max().over("rec_id")).select("s1_id", "rec_id")


def parse_base(path: Path, s1_order: list[str]) -> list[str]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        data = f.read()
    if "\r" in data:
        raise ValueError("base file contains CR characters (expected LF line endings)")
    lines = data.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    if lines[0] != HEADER:
        raise ValueError(f"base header {lines[0]!r} != {HEADER!r}")
    body = lines[1:]
    if len(body) != len(s1_order):
        raise ValueError(f"base has {len(body)} rows, test_source1 has {len(s1_order)}")
    for i, (ln, s1) in enumerate(zip(body, s1_order)):
        if ln.split("\t", 1)[0] != s1:
            raise ValueError(f"base row {i + 2}: S1 {ln.split(chr(9), 1)[0]!r} != test_source1 order {s1!r}")
        if ln.count("\t") != 1:
            raise ValueError(f"base row {i + 2}: expected exactly one tab")
    return lines


def candidate_subset_tsv(cand_path: Path, pred: dict[str, set], france: set) -> dict:
    """Stream candidate_pairs.tsv; check France predicted records are among the S1's candidates."""
    bad_s1, bad_pairs, seen = [], 0, 0
    with open(cand_path, encoding="utf-8") as f:
        head = f.readline().rstrip("\n")
        if head != "source1_entity_id\tcandidate_entity_ids":
            raise ValueError(f"candidate header {head!r}")
        for line in f:
            s1, _, rest = line.rstrip("\n").partition("\t")
            if s1 not in france:
                continue
            seen += 1
            p = pred.get(s1)
            if not p:
                continue
            c = set(rest.split(",")) if rest else set()
            miss = p - c
            if miss:
                bad_pairs += len(miss)
                if len(bad_s1) < 5:
                    bad_s1.append(s1)
    return dict(france_rows_seen=seen, pairs_outside_candidates=bad_pairs, examples=bad_s1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="base matching_results.tsv")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--country", default="France")
    ap.add_argument("--scores", help="France scores (s1_id, rec_id, <score-col>)")
    ap.add_argument("--score-col", default="score")
    ap.add_argument("--tau1", type=float)
    ap.add_argument("--tau2", type=float)
    ap.add_argument("--france-pairs", help="replacement France predictions (s1_id, rec_id)")
    ap.add_argument("--drop-pairs")
    ap.add_argument("--add-pairs")
    ap.add_argument("--one-owner", action="store_true")
    ap.add_argument("--candidates", help="candidate_pairs.tsv of the pipeline that produced the France predictions")
    ap.add_argument("--candidate-pairs", help="France candidate pairs file (s1_id, rec_id) instead of --candidates")
    ap.add_argument("--validator-candidates", action="store_true",
                    help="also pass --candidates to the official validator (heavy: ~10+ GB for 95M pairs)")
    ap.add_argument("--no-validate", action="store_true")
    ap.add_argument("--label", default="", help="free text stored in the manifest")
    a = ap.parse_args(argv)
    t0 = time.time()
    start = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    out_dir = Path(a.out_dir).resolve()
    for p in PROTECTED:
        if out_dir == p.resolve() or p.resolve() in out_dir.parents:
            raise SystemExit(f"refusing to write into protected folder {p}")
    out_dir.mkdir(parents=True, exist_ok=True)
    base = Path(a.base).resolve()
    checks, man = {}, {"label": a.label, "created": start, "country": a.country}

    # --- test S1 order, France S1, France records -------------------------------------------------------------------
    s1 = test_s1()
    order = s1["entity_id"].to_list()
    fr_s1 = set(s1.filter(pl.col("country") == a.country)["entity_id"].to_list())
    fr_rec = country_records(a.country)
    lines = parse_base(base, order)
    checks["base_rows_match_test_source1_order"] = True

    # --- France predictions ------------------------------------------------------------------------------------------
    scores = None
    if a.scores:
        scores = read_pairs(a.scores, a.score_col)
        scores = scores.unique(["s1_id", "rec_id"], keep="first")
        extra = scores.filter(~pl.col("s1_id").is_in(list(fr_s1)))
        if extra.height:
            raise SystemExit(f"--scores has {extra.height} rows for S1 outside {a.country}")
    if a.france_pairs:
        pred = read_pairs(a.france_pairs).unique()
        man["source"] = f"replacement pairs {a.france_pairs}"
    else:
        if scores is None or a.tau1 is None or a.tau2 is None:
            raise SystemExit("need --france-pairs, or --scores with --tau1 and --tau2")
        pred = two_tau(scores, a.tau1, a.tau2)
        man["source"] = f"two-tau policy tau1={a.tau1} tau2={a.tau2} on {a.scores}[{a.score_col}]"
    if a.drop_pairs:
        d = read_pairs(a.drop_pairs).unique()
        n0 = pred.height
        pred = pred.join(d, on=["s1_id", "rec_id"], how="anti")
        man["dropped_by_drop_pairs"] = n0 - pred.height
    if a.add_pairs:
        ad = read_pairs(a.add_pairs).unique()
        n0 = pred.height
        pred = pl.concat([pred, ad]).unique()
        man["added_by_add_pairs"] = pred.height - n0
    if a.one_owner:
        if scores is None:
            raise SystemExit("--one-owner needs --scores")
        n0 = pred.height
        pred = one_owner(pred, scores)
        man["removed_by_one_owner"] = n0 - pred.height
    pred = pred.unique().sort("s1_id", "rec_id")

    # --- id checks ---------------------------------------------------------------------------------------------------
    bad_s1 = pred.filter(~pl.col("s1_id").is_in(list(fr_s1)))
    bad_rec = pred.join(fr_rec, on="rec_id", how="anti")
    checks["pairs_only_for_country_s1"] = bad_s1.height == 0
    checks["records_exist_and_in_country"] = bad_rec.height == 0
    checks["no_s1_ids_as_matches"] = not bool(pred["rec_id"].str.starts_with("S1-").any())
    checks["no_duplicate_pairs"] = pred.height == pred.unique().height
    if a.candidate_pairs:
        cp = read_pairs(a.candidate_pairs)
        outside = pred.join(cp, on=["s1_id", "rec_id"], how="anti").height
        checks["subset_of_candidate_pairs"] = outside == 0
        man["candidate_check"] = dict(file=a.candidate_pairs, pairs_outside=outside)

    # --- write -------------------------------------------------------------------------------------------------------
    g = pred.group_by("s1_id").agg(pl.col("rec_id").sort().str.join(","))
    fr_rows = dict(zip(g["s1_id"].to_list(), g["rec_id"].to_list()))
    out_lines = [lines[0]]
    changed = 0
    base_fr_pairs = set()
    for ln in lines[1:]:
        sid, _, rest = ln.partition("\t")
        if sid in fr_s1:
            new = f"{sid}\t{fr_rows.get(sid, '')}"
            if rest:
                base_fr_pairs.update((sid, r) for r in rest.split(","))
            changed += new != ln
            out_lines.append(new)
        else:
            out_lines.append(ln)
    ok_ids = all(v for k, v in checks.items())
    final = out_dir / "matching_results.tsv"
    tmp = out_dir / "matching_results.tsv.tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out_lines) + "\n")
    # re-read and verify non-France lines byte-identical, France lines as intended
    with open(tmp, "r", encoding="utf-8", newline="") as f:
        back = f.read().split("\n")[:-1]
    checks["row_count_equal_base"] = len(back) == len(lines)
    checks["non_country_rows_byte_identical"] = all(
        b == o for b, o in zip(back, lines) if b.partition("\t")[0] not in fr_s1)
    checks["header_identical"] = back[0] == lines[0]
    new_pairs = set(zip(pred["s1_id"].to_list(), pred["rec_id"].to_list()))
    man["diff_vs_base"] = dict(country_rows=len(fr_s1), country_rows_changed=changed,
                               pairs_base=len(base_fr_pairs), pairs_variant=len(new_pairs),
                               pairs_removed=len(base_fr_pairs - new_pairs), pairs_added=len(new_pairs - base_fr_pairs))
    nk = pred.group_by("s1_id").len("k")
    man["country_profile"] = dict(share_empty=1 - nk.height / len(fr_s1), preds_per_s1=pred.height / len(fr_s1),
                                  share_ge6=float((nk["k"] >= 6).sum() / len(fr_s1)))

    if a.candidates:
        cs = candidate_subset_tsv(Path(a.candidates), {k: set(v.split(",")) for k, v in fr_rows.items() if v}, fr_s1)
        checks["subset_of_candidates_tsv"] = cs["pairs_outside_candidates"] == 0
        checks["candidates_tsv_has_all_country_rows"] = cs["france_rows_seen"] == len(fr_s1)
        man["candidate_check"] = dict(file=a.candidates, **cs)

    # --- official validator ------------------------------------------------------------------------------------------
    verdict = "SKIPPED"
    if not a.no_validate:
        cmd = [sys.executable, str(VALIDATOR), "--matching", str(tmp), "--test-dir", str(TEST_DIR), "--check-ids"]
        if a.validator_candidates and a.candidates:
            cmd += ["--candidate", str(Path(a.candidates).resolve())]
        pr = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(out_dir),
                            env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        # the validated bytes are renamed to the final name below; report them under that name
        txt = (pr.stdout + "\n" + pr.stderr).strip().replace(str(tmp), str(final)).replace(tmp.name, final.name)
        (out_dir / "validator.out").write_text(txt, encoding="utf-8")
        verdict = "PASS" if (pr.returncode == 0 and "PASS" in txt) else "FAIL"
        checks["official_validator_pass"] = verdict == "PASS"
    all_ok = all(checks.values())
    target = final if all_ok else out_dir / "matching_results.tsv.FAILED"
    if target.exists():
        target.unlink()
    tmp.replace(target)
    man.update(inputs={"base": str(base), "base_sha256": sha256(base),
                       **({"scores": str(Path(a.scores).resolve()), "scores_sha256": sha256(Path(a.scores))}
                          if a.scores else {}),
                       **({"france_pairs": a.france_pairs} if a.france_pairs else {}),
                       **({"drop_pairs": a.drop_pairs} if a.drop_pairs else {}),
                       **({"add_pairs": a.add_pairs} if a.add_pairs else {})},
               thresholds=dict(tau1=a.tau1, tau2=a.tau2), one_owner=a.one_owner, checks=checks,
               validator=verdict, output=str(target), output_sha256=sha256(target), seconds=round(time.time() - t0, 1))
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    d = man["diff_vs_base"]
    line = (f"{start} | {_dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | {time.time() - t0:.0f}s | make_variant "
            f"{a.label or man['source']} | {'OK' if all_ok else 'FAILED checks'} | rows_changed={d['country_rows_changed']};"
            f" pairs_removed={d['pairs_removed']}; pairs_added={d['pairs_added']}; validator={verdict}; "
            f"preds_per_s1={man['country_profile']['preds_per_s1']:.4f}; share_empty="
            f"{man['country_profile']['share_empty']:.4f} | out: {target} | -\n")
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line)
    except OSError:
        pass
    print(json.dumps({k: man[k] for k in ("source", "diff_vs_base", "country_profile", "checks", "validator",
                                          "output")}, indent=1))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
