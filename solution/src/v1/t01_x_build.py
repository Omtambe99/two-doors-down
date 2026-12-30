"""t01 chain, step 4: the submission files of upload 28_T01_RC_FRV5.

  python -m src.v1.t01_x_build candidates,build,stage

candidates  data_cache/t01/candidate_pairs.tsv: for the US / India S1 the t01 kept set (t03 pairs + t01 extras = exactly
            the pairs the matcher scored, data_cache/t01/rc_op_t01full_ce2x/test/pred_test_<C>.parquet), for every
            other S1 (France) the row of output_v11/candidate_pairs.tsv unchanged; same header / row order (test_source1)
            / format (sorted ids joined by ',') as output_v11/candidate_pairs.tsv.
build       US then India rows = two-tau (the rc arm s0 taus of the op) + one-owner via src/france/make_variant.py on
            top of upload_queue/25_FCXRC_FRV5/matching_results.tsv (France rows byte-identical to 25), the subset
            check against the NEW candidate file; then the final checks of rc_run.stage_build (rows / order, France
            rows byte-identical, US/India rows == recomputed two-tau + one-owner, every pair inside the new candidate
            file, no duplicates), src/v1/check_output.py's checks on both files (format bytes, row order, id prefixes,
            ids exist in test S2/S3 and in the S1's own country, no empty candidate list, <= 10 per S1, matches subset
            of candidates, candidate file == the scored pairs, matching == the policy re-applied), the official
            validator with --candidate <new file> --check-ids, and the test profile vs 25.
stage       upload_queue/28_T01_RC_FRV5/ = matching_results.tsv, candidate_pairs.tsv (the new one), validator.out,
            README.txt (val numbers, candidates per S1 per country, expected LB).  Never overwrites a staged folder
            holding different files.
"""
from __future__ import annotations

from src.v1 import t01_x_common as C  # noqa: I001  (thread env first)

import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402

K = C.K
say = C.say
HEAD_M = "source1_entity_id\tmatched_entity_ids"
HEAD_C = "source1_entity_id\tcandidate_entity_ids"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def read_lines(path: Path) -> list[str]:
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf") and b"\r" not in raw and raw.endswith(b"\n"), f"{path}: bytes"
    return raw.decode("utf-8").split("\n")[:-1]


def pairs_of(lines: list[str]) -> pl.DataFrame:
    p = [(sid, rid) for ln in lines for sid, _, rest in (ln.partition("\t"),) if rest for rid in rest.split(",")]
    return pl.DataFrame(p, schema=K, orient="row") if p else pl.DataFrame(schema={"s1_id": pl.String, "rec_id": pl.String})


def test_s1() -> pl.DataFrame:
    return pl.read_parquet(C.CACHE / "test_s1.parquet", columns=["entity_id", "country", "row_idx"]).sort("row_idx")


def rc_taus() -> dict:
    ev = json.loads(C.RC_RES.read_text(encoding="utf-8"))[C.OP]["eval"]
    arm = ev["staged_arm"]
    return {c: tuple(ev[arm]["taus"][c]) for c in ("US", "India")}, arm, ev


def scored_keys(ctry: str) -> pl.DataFrame:
    return pl.read_parquet(C.RCD / "test" / f"pred_test_{ctry}.parquet", columns=K)


# ---------------------------------------------------------------------------------------------------------------------
def stage_candidates():
    out = C.CAND_T01
    with C.Run(f"candidates: {C.rel(out)} = t01 kept set for {'/'.join(C.COUNTRIES)} S1 (the pairs the matcher scored), "
               f"output_v11 rows for every other S1") as r:
        s1 = test_s1()
        ctry_of = dict(zip(s1["entity_id"].to_list(), s1["country"].to_list()))
        v11 = read_lines(C.CAND_V11)
        assert v11[0] == HEAD_C and [ln.partition("\t")[0] for ln in v11[1:]] == s1["entity_id"].to_list()
        newmap = {}
        for ctry in C.COUNTRIES:
            keys = scored_keys(ctry)
            dk = pl.read_parquet(C.D / f"pred_test_{ctry}.parquet", columns=K)
            assert keys.height == dk.height and keys.join(dk, on=K, how="anti").height == 0, f"{ctry}: rc test pass " \
                                                                                             f"!= op test pass"
            exp = C.expected_test_keys(ctry)
            r.nums[f"{ctry}_only_new"] = keys.join(exp, on=K, how="anti").height
            r.nums[f"{ctry}_only_expected"] = exp.join(keys, on=K, how="anti").height
            if not C.SMOKE:
                assert r.nums[f"{ctry}_only_new"] == 0 and r.nums[f"{ctry}_only_expected"] == 0, r.nums
                assert keys["s1_id"].n_unique() == sum(1 for v in ctry_of.values() if v == ctry)
            g = keys.group_by("s1_id").agg(pl.col("rec_id").sort().str.join(","))
            newmap.update(dict(zip(g["s1_id"].to_list(), g["rec_id"].to_list())))
            per = keys.group_by("s1_id").len()
            r.nums[f"{ctry}_cands_per_s1"] = keys.height / per.height
            r.nums[f"{ctry}_max_per_s1"] = int(per["len"].max())
        lines, changed = [v11[0]], 0
        for ln in v11[1:]:
            sid = ln.partition("\t")[0]
            if sid in newmap:
                nl = f"{sid}\t{newmap[sid]}"
                changed += nl != ln
                lines.append(nl)
            else:
                lines.append(ln)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        back = read_lines(out)
        assert len(back) == len(v11) and back[0] == HEAD_C
        assert [ln.partition("\t")[0] for ln in back[1:]] == s1["entity_id"].to_list()
        other_same = all(b == o for b, o in zip(back[1:], v11[1:]) if b.partition("\t")[0] not in newmap)
        fr_same = all(b == o for b, o in zip(back[1:], v11[1:]) if ctry_of[b.partition("\t")[0]] == "France")
        empty = sum(1 for ln in back[1:] if not ln.partition("\t")[2])
        mx = max(len(ln.partition("\t")[2].split(",")) for ln in back[1:])
        tot = sum(len(ln.partition("\t")[2].split(",")) for ln in back[1:] if ln.partition("\t")[2])
        prof = {}
        for c in ("US", "India", "France"):
            rows = [ln for ln in back[1:] if ctry_of[ln.partition("\t")[0]] == c]
            n = sum(len(ln.partition("\t")[2].split(",")) for ln in rows if ln.partition("\t")[2])
            prof[c] = dict(s1=len(rows), pairs=n, cands_per_s1=n / len(rows))
        r.nums.update(rows=len(back) - 1, rows_changed=changed, france_rows_identical=fr_same,
                      other_rows_identical=other_same, empty_lists=empty, max_per_s1=mx, pairs=tot,
                      cands_per_s1=tot / (len(back) - 1), **{f"{c}_cps": v["cands_per_s1"] for c, v in prof.items()},
                      sha256=sha256(out), bytes=out.stat().st_size)
        assert fr_same and other_same and empty == 0 and mx <= C.CAP, r.nums
        r.outs.append(C.rel(out))
        C.res_set(["build", "candidates"], dict(r.nums, profile=prof))


# ---------------------------------------------------------------------------------------------------------------------
def run_validator(matching: Path, cand: Path | None, cwd: Path) -> tuple[str, str]:
    cmd = [sys.executable, str(C.VALIDATOR), "--matching", str(matching), "--test-dir", str(C.SR / "dataset" / "test"),
           "--check-ids"] + (["--candidate", str(cand)] if cand else [])
    pr = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(cwd),
                        env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    txt = (pr.stdout + "\n" + pr.stderr).strip()
    return ("PASS" if (pr.returncode == 0 and "PASS" in txt) else "FAIL"), txt


def check_output_style(final: Path, cand: Path, s1: pl.DataFrame, pol: dict, RC) -> dict:
    """= src/v1/check_output.py's checks 1-7 for this build (candidate = the pairs scored at t01 for US/India and the
    output_v11 rows for France; policy = two-tau + one-owner with the rc taus for US/India, France rows = file 25)."""
    import src.france.make_variant as MV
    out = {}
    m, c = read_lines(final), read_lines(cand)
    ids = s1["entity_id"].to_list()
    out["1_format_headers"] = m[0] == HEAD_M and c[0] == HEAD_C and all(ln.count("\t") == 1 for ln in m[1:] + c[1:])
    out["2_rows_order_both"] = [ln.partition("\t")[0] for ln in m[1:]] == ids == [ln.partition("\t")[0] for ln in c[1:]]
    mp, cp = pairs_of(m[1:]), pairs_of(c[1:])
    out["3_no_dup_ids_only_s2_s3"] = (mp.height == mp.unique().height and cp.height == cp.unique().height and
                                      bool(mp["rec_id"].str.contains(r"^S[23]-").all()) and
                                      bool(cp["rec_id"].str.contains(r"^S[23]-").all()))
    recs = pl.concat([pl.read_parquet(C.CACHE / f"test_{s}.parquet", columns=["entity_id", "country"])
                      for s in ("s2", "s3")]).rename({"entity_id": "rec_id", "country": "r_country"})
    s1c = s1.select(s1_id="entity_id", q_country="country")
    for name, x in (("matching", mp), ("candidate", cp)):
        j = x.join(recs, on="rec_id", how="left").join(s1c, on="s1_id", how="left")
        out[f"3_{name}_ids_exist_own_country"] = int(j["r_country"].is_null().sum()) == 0 and \
            int((j["r_country"] != j["q_country"]).fill_null(False).sum()) == 0
    per_c = cp.group_by("s1_id").len("n")
    out["4_no_empty_candidate_list"] = sum(1 for ln in c[1:] if not ln.partition("\t")[2]) == 0
    out["4_at_most_cap"] = int(per_c["n"].max()) <= C.CAP
    out["5_matches_subset_of_candidates"] = mp.join(cp, on=K, how="anti").height == 0
    ctry_of = dict(zip(ids, s1["country"].to_list()))
    v11 = read_lines(C.CAND_V11)
    scored = pl.concat([scored_keys(ctry) for ctry in C.COUNTRIES] +
                       [pairs_of([ln for ln in v11[1:] if ctry_of[ln.partition("\t")[0]] not in C.COUNTRIES])])
    if C.SMOKE:   # non-sampled US/India rows keep their output_v11 lists
        covered = set(pl.concat([C.smoke_test_ids(ctry) for ctry in C.COUNTRIES])["s1_id"].to_list())
        rest = [ln for ln in v11[1:] if ctry_of[ln.partition("\t")[0]] in C.COUNTRIES and
                ln.partition("\t")[0] not in covered]
        scored = pl.concat([scored, pairs_of(rest)])
    out["6_candidates_equal_scored_pairs"] = (cp.join(scored, on=K, how="anti").height == 0 and
                                              scored.join(cp, on=K, how="anti").height == 0 and
                                              scored.height == cp.height)
    exp = []
    for ctry in C.COUNTRIES:
        sc = pl.read_parquet(RC.arm_test_scores("s0", ctry), columns=[*K, "p"]).rename({"p": "score"})
        exp.append(MV.one_owner(MV.two_tau(sc, *pol[ctry]), sc))
    exp = pl.concat(exp)
    base = read_lines(C.BASE_FILE)
    fr_base = pairs_of([ln for ln in base[1:] if ctry_of[ln.partition("\t")[0]] not in C.COUNTRIES])
    exp = pl.concat([exp, fr_base])
    out["7_matching_equals_policy_reapplied"] = (mp.join(exp, on=K, how="anti").height == 0 and
                                                 exp.join(mp, on=K, how="anti").height == 0 and mp.height == exp.height)
    out["all_pass"] = all(out.values())
    return out


def stage_build():
    RC = C.configure_rc()
    pol, arm, ev = rc_taus()
    bdir = C.T01 / "build_x"
    base = C.BASE_FILE
    for ctry, sub in (("US", "US"), ("India", "IN")):
        if ctry not in C.COUNTRIES:
            continue
        od = bdir / f"step_{sub}"
        t = pol[ctry]
        with C.Run(f"build: make_variant --country {ctry} tau {t} --one-owner --candidates {C.rel(C.CAND_T01)} on top "
                   f"of {C.rel(base)} -> {C.rel(od)}") as r:
            cmd = [sys.executable, "-m", "src.france.make_variant", "--base", str(base), "--out-dir", str(od),
                   "--country", ctry, "--scores", str(RC.arm_test_scores(arm, ctry)), "--score-col", "p",
                   "--tau1", str(t[0]), "--tau2", str(t[1]), "--one-owner", "--candidates", str(C.CAND_T01),
                   "--label", f"{C.STAGE_DIR.name} = {C.BASE_FILE.parent.name} with {ctry} rescored by {C.OP} + rc "
                              f"({arm}) on the t01 candidate set"]
            p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                               cwd=str(C.ROOT), env=dict(os.environ, PYTHONIOENCODING="utf-8"))
            say(p.stdout[-2000:], p.stderr[-2000:])
            assert p.returncode == 0, f"make_variant failed for {ctry}"
            m = json.loads((od / "manifest.json").read_text(encoding="utf-8"))
            r.nums.update(rows_changed=m["diff_vs_base"]["country_rows_changed"],
                          pairs_removed=m["diff_vs_base"]["pairs_removed"], pairs_added=m["diff_vs_base"]["pairs_added"],
                          removed_by_one_owner=m.get("removed_by_one_owner"),
                          preds_per_s1=m["country_profile"]["preds_per_s1"],
                          share_empty=m["country_profile"]["share_empty"], validator=m["validator"],
                          candidate_check=str(m.get("candidate_check")))
            C.res_set(["build", "make_variant", ctry], dict(r.nums))
            base = od / "matching_results.tsv"
            r.outs.append(C.rel(base))
    final = base
    with C.Run(f"build: final checks (rows/order, France rows byte-identical to {C.rel(C.BASE_FILE)}, US/India rows = "
               f"recomputed two-tau + one-owner, subset of {C.rel(C.CAND_T01)}, check_output-style checks, official "
               f"validator --candidate --check-ids, test profile vs 25)") as r:
        import src.france.make_variant as MV
        s1 = test_s1()
        ctry_of = dict(zip(s1["entity_id"].to_list(), s1["country"].to_list()))
        exp = {}
        for ctry in C.COUNTRIES:
            sc = pl.read_parquet(RC.arm_test_scores(arm, ctry), columns=[*K, "p"]).rename({"p": "score"})
            pred = MV.one_owner(MV.two_tau(sc, *pol[ctry]), sc)
            g = pred.group_by("s1_id").agg(pl.col("rec_id").sort().str.join(","))
            exp.update(dict(zip(g["s1_id"].to_list(), g["rec_id"].to_list())))
        new, bl = read_lines(final), read_lines(C.BASE_FILE)
        assert len(new) == len(bl) and new[0] == bl[0] == HEAD_M
        ids = [x.partition("\t")[0] for x in new[1:]]
        assert ids == [x.partition("\t")[0] for x in bl[1:]] == s1["entity_id"].to_list()
        fr_same = all(n == b for n, b in zip(new[1:], bl[1:]) if ctry_of[n.partition("\t")[0]] not in C.COUNTRIES)
        usin_ok = all(n == f"{sid}\t{exp.get(sid, '')}" for n in new[1:] for sid in (n.partition("\t")[0],)
                      if ctry_of[sid] in C.COUNTRIES)
        pdf, bdf = pairs_of(new[1:]), pairs_of(bl[1:])
        cand = pairs_of(read_lines(C.CAND_T01)[1:])
        outside = pdf.join(cand, on=K, how="anti").height
        verdict, vtxt = run_validator(final, C.CAND_T01, final.parent)
        (final.parent / "validator_full.out").write_text(vtxt, encoding="utf-8")
        co = check_output_style(final, C.CAND_T01, s1, pol, RC)
        prof = {}
        for c in C.COUNTRIES:
            cid = [k for k, v in ctry_of.items() if v == c]
            a, b = RC.profile(new[1:], ctry_of, c), RC.profile(bl[1:], ctry_of, c)
            pa, pb = pdf.filter(pl.col("s1_id").is_in(cid)), bdf.filter(pl.col("s1_id").is_in(cid))
            inter = pa.join(pb, on=K, how="semi").height
            prof[c] = dict(new=a, base=b, d_preds_per_s1=a["preds_per_s1"] - b["preds_per_s1"],
                           d_share_empty=a["share_empty"] - b["share_empty"], pairs_common=inter,
                           pairs_only_new=pa.height - inter, pairs_only_base=pb.height - inter,
                           jaccard=inter / max(pa.height + pb.height - inter, 1),
                           rows_changed=sum(n != o for n, o in zip(new[1:], bl[1:]) if ctry_of[n.partition("\t")[0]] == c))
            r.nums.update({f"{c}_preds_per_s1": a["preds_per_s1"], f"{c}_d_preds_per_s1": prof[c]["d_preds_per_s1"],
                           f"{c}_d_share_empty": prof[c]["d_share_empty"], f"{c}_rows_changed": prof[c]["rows_changed"],
                           f"{c}_pairs_added": prof[c]["pairs_only_new"], f"{c}_pairs_removed": prof[c]["pairs_only_base"]})
        prof_ok = all(abs(prof[c]["d_preds_per_s1"]) <= 0.02 * prof[c]["base"]["preds_per_s1"] and
                      abs(prof[c]["d_share_empty"]) <= 0.02 for c in C.COUNTRIES)
        sha = sha256(final)
        r.nums.update(france_rows_byte_identical=fr_same, usin_rows_as_recomputed=usin_ok, pred_pairs=pdf.height,
                      pred_pairs_base=bdf.height, dup_pairs=pdf.height - pdf.unique().height,
                      pairs_outside_candidates=outside, validator=verdict, check_output_all_pass=co["all_pass"],
                      profile_ok=prof_ok, sha256=sha)
        checks_ok = bool(fr_same and usin_ok and outside == 0 and r.nums["dup_pairs"] == 0 and verdict == "PASS"
                         and co["all_pass"])
        info = dict(r.nums, policy={k: list(v) for k, v in pol.items()}, arm=arm, path=C.rel(final),
                    base=C.rel(C.BASE_FILE), base_sha256=sha256(C.BASE_FILE), profile=prof, check_output=co,
                    validator_tail=vtxt[-800:], candidate_sha256=sha256(C.CAND_T01))
        C.res_set(["build", "final"], info)
        r.outs += [C.rel(final), C.rel(final.parent / "validator_full.out")]
        assert checks_ok, {k: v for k, v in r.nums.items()} | {"check_output": co}
        if not prof_ok:
            C.log_line(f"WARNING build: test profile moved > 2% vs 25: " +
                       "; ".join(f"{c} preds/S1 {prof[c]['new']['preds_per_s1']:.4f} vs {prof[c]['base']['preds_per_s1']:.4f}, "
                                 f"empty {prof[c]['new']['share_empty']:.4f} vs {prof[c]['base']['share_empty']:.4f}"
                                 for c in C.COUNTRIES))


# ---------------------------------------------------------------------------------------------------------------------
def readme() -> str:
    info = C.res_get(["build", "final"])
    cd = C.res_get(["build", "candidates"])
    ev = json.loads(C.V11RES.read_text(encoding="utf-8"))["ops"][C.OP]["eval"]
    cmp = json.loads((C.T01 / "compare_x.json").read_text(encoding="utf-8")) if (C.T01 / "compare_x.json").exists() else {}
    rc = json.loads(C.RC_RES.read_text(encoding="utf-8"))[C.OP]["eval"]
    gate = json.loads((C.T01 / "gate.json").read_text(encoding="utf-8")) if (C.T01 / "gate.json").exists() else {}
    a, b = rc[info["arm"]], rc["base"]
    tp = C.res_get(["test", "predict"], {})
    dv = cmp.get("delta_v11", {})
    dh = cmp.get("delta_v11_heldout_applied_sub23", {})
    L = []
    if C.VARIANT == "nanx":
        L += [f"VARIANT nanx (tools_t01nan_chain.ps1): NO xlm-roberta score for the t01 extra pairs. Their cexl and "
              f"cexl_gap_q are MISSING (NaN) in training, val and test alike, so LightGBM learns them from ce2 + the 72 "
              f"features; every t03 pair keeps its production cexl.  Outputs in {C.rel(C.T01)}.  The model text below "
              f"that says the extras were scored with the cloud models does not apply to this variant.", ""]
    elif C.VARIANT:
        L += [f"VARIANT {C.VARIANT}: outputs in {C.rel(C.T01)}.", ""]
    L += [f"{C.STAGE_DIR.name}: US + India rows re-decided on the WIDER candidate set t01 (pruner pp >= 0.01 instead of 0.03), "
         f"France rows byte-identical to {C.rel(C.BASE_FILE)} (France v5).",
         f"Base file sha256 {info['base_sha256']}.",
         f"matching_results.tsv sha256 {info['sha256']}; candidate_pairs.tsv sha256 {info.get('candidate_sha256')} "
         f"(NEW: upload it with this matching file); official validator with --candidate --check-ids: {info['validator']}; "
         f"every match inside the new candidate file ({info['pairs_outside_candidates']} outside); check_output-style "
         f"checks: {'PASS' if info['check_output_all_pass'] else 'FAIL'}.",
         "",
         "Candidate set (candidate_pairs.tsv): US/India S1 = the t03 pairs (output_v11) + the t01 extras (pp in [0.01, 0.03) "
         "at ranks 2-10, from the production pruner scores, 13_recall_t01.md section 2); France S1 = output_v11 rows.",
         f"  candidates per S1: " + ", ".join(f"{c} {v['cands_per_s1']:.3f}" for c, v in cd.get("profile", {}).items()) +
         f"; all {cd.get('cands_per_s1', 0):.3f} (output_v11: 5.469; US 5.352, India 5.482, France 5.722); max per S1 "
         f"{cd.get('max_per_s1')}; {cd.get('pairs'):,} pairs.",
         "",
         f"Model (US+India): op {C.OP} = the t03full_ce2x recipe (v1.1 candidates, LightGBM stage 1 on all 1.76M training "
         f"queries + 4 OOF fold models, stage 2, ce2 MiniLM + xlm-roberta-large 'cexl' cross-encoder features) retrained on "
         f"the t01 kept set (t03full rows + 1.78M featurized extras, OOF pruner; cexl of the extras scored with the "
         f"cross-fitted cloud models), then record-competition (rc) stage-2 features (rc_run recipe, 30%-thinned claimant "
         f"pool, seeds 0/1, arm {info['arm']}).  Thresholds (val, in-sample at 30% thinning): US {info['policy']['US']}, "
         f"India {info['policy']['India']}; then one-owner over all test S1 of the country.",
         "",
         "Val (fold 0, mix = 0.45 US + 0.55 India, exact scorer):",
         f"  {C.OP} two-tau: mix {ev['mix']:.6f} (US {ev['US']:.6f}, India {ev['India']:.6f}); held-out applied "
         f"{ev['heldout']['applied_sub23']['mix']:.6f}",
         f"    vs t01full_ce2 (ce2 only, t01 set) 0.989754: {dv.get(C.REF_OP_CE2, {}).get('mix', float('nan')):+.6f} "
         f"(held-out {dh.get(C.REF_OP_CE2, float('nan')):+.6f})",
         f"    vs t03full_ce2x (the production matcher on the t03 set) 0.989896: "
         f"{dv.get(C.REF_OP_CE2X, {}).get('mix', float('nan')):+.6f} (US {dv.get(C.REF_OP_CE2X, {}).get('US', float('nan')):+.6f}, "
         f"India {dv.get(C.REF_OP_CE2X, {}).get('India', float('nan')):+.6f}; held-out {dh.get(C.REF_OP_CE2X, float('nan')):+.6f}); "
         f"candidates-only {cmp.get('delta_candidates_only', {}).get('mix', float('nan')):+.6f}, model-only "
         f"{cmp.get('delta_model_only_on_t03_set', {}).get('mix', float('nan')):+.6f}",
         f"  rc {info['arm']} (one-owner, 30% thinning): {a['t30']['mix']:.6f} (US {a['t30']['US']:.6f}, India "
         f"{a['t30']['India']:.6f}); base (op's own stage 2) {b['t30']['mix']:.6f}; rc gain d30 {a['d_t30']['mix']:+.6f}, "
         f"d0 {a['d_t00']['mix']:+.6f}, d50 {a['d_t50']['mix']:+.6f}; held-out {a['heldout_t30']['mix']:.6f} "
         f"({a['heldout_t30']['dir_01to23']:.6f} / {a['heldout_t30']['dir_23to01']:.6f})",
         f"    vs file 24/25's US+India model (rc on t03full_ce2x, 30% thinning) 0.990579: {a['t30']['mix'] - C.GATE_REF:+.6f}; "
         f"GATE (>= {C.GATE_REF + C.GATE_MARGIN:.6f}): {'PASS' if gate.get('passed') else 'FAIL'}; vs rc on t01full_ce2 0.990559: "
         f"{a['t30']['mix'] - C.REF_MIX['rc_t01full_ce2_t30']:+.6f}",
         f"  rc seeds: s0 {rc.get('s0', {}).get('t30', {}).get('mix', float('nan')):.6f}, s1 "
         f"{rc.get('s1', {}).get('t30', {}).get('mix', float('nan')):.6f}, bag {rc.get('bag', {}).get('t30', {}).get('mix', float('nan')):.6f}",
         "",
         "Test (kept set = t03 + extras, checked pair for pair; every kept pair has ce2 + cexl):"]
    for c in C.COUNTRIES:
        t = tp.get(c, {})
        p = info["profile"][c]
        L.append(f"  {c}: {t.get('pairs', 0):,} candidates ({t.get('cands_per_s1', 0):.3f}/S1, {t.get('extra_pairs_kept', 0):,} "
                 f"extras); preds/S1 {p['new']['preds_per_s1']:.4f} (25: {p['base']['preds_per_s1']:.4f}), empty share "
                 f"{p['new']['share_empty']:.4f} (25: {p['base']['share_empty']:.4f}), rows changed {p['rows_changed']:,}, "
                 f"pairs +{p['pairs_only_new']:,} / -{p['pairs_only_base']:,}, Jaccard {p['jaccard']:.5f}")
    L += ["",
          "EXPECTED LB delta vs 25: about +0.0004 (range +0.0002 to +0.0006) on the US+India part (13_recall_t01.md section 7: "
          "val +0.00036 two-tau / +0.00045 with rc + one-owner on the ce2 proxy; val -> LB ratio 1.2-1.24 for US+India changes; "
          "France unchanged).  -> LB(28) about 0.9901 (0.9899 - 0.9904) if LB(25) = 0.98975.",
          "READ: delta = LB(28) - LB(25); US+India-only change, France rows identical to 25, so it adds to any France base.",
          "Risk: the candidate file grows from 5.47 to about 6.34 pairs per S1 (organizer note on candidate-set size not "
          "stored verbatim, WORKLOG section 1 hand-off 3).",
          "",
          f"Rebuild: tools_t01_chain.ps1 (python -m src.v1.t01_x_features cexl,ce2test; t01_x_train train_s1,s2,evaluate,compare; "
          f"t01_x_rc feats,train,eval,gate; t01_x_test predict; t01_x_test testfeats,test,testcheck; t01_x_build "
          f"candidates,build,stage).  Log eda_outputs/13_t01_chain.log; numbers data_cache/t01/t01x_results.json, "
          f"v12full_v11res.json (ops.{C.OP}), rc_results.json ({C.OP}), compare_x.json, gate.json; report "
          f"eda_outputs/13_recall_t01.md.", ""]
    return "\n".join(L)


def stage_stage():
    info = C.res_get(["build", "final"])
    assert info is not None, "run build first"
    final = C.ROOT / info["path"] if not Path(info["path"]).is_absolute() else Path(info["path"])
    with C.Run(f"stage {C.rel(C.STAGE_DIR)}: matching_results.tsv, candidate_pairs.tsv (new), validator.out, README.txt") as r:
        sha = sha256(final)
        assert sha == info["sha256"], "built file changed since the checks"
        if C.STAGE_DIR.exists():
            for name, want in (("matching_results.tsv", sha), ("candidate_pairs.tsv", sha256(C.CAND_T01))):
                f = C.STAGE_DIR / name
                if f.exists() and sha256(f) != want:
                    raise FileExistsError(f"{f} holds a different file; not overwritten")
        C.STAGE_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(final, C.STAGE_DIR / "matching_results.tsv")
        shutil.copyfile(C.CAND_T01, C.STAGE_DIR / "candidate_pairs.tsv")
        shutil.copyfile(final.parent / "validator_full.out", C.STAGE_DIR / "validator.out")
        (C.STAGE_DIR / "README.txt").write_text(readme(), encoding="utf-8")
        assert sha256(C.STAGE_DIR / "matching_results.tsv") == sha
        assert sha256(C.STAGE_DIR / "candidate_pairs.tsv") == sha256(C.CAND_T01)
        r.nums.update(sha256=sha, candidate_sha256=sha256(C.CAND_T01), validator=info["validator"],
                      bytes_matching=(C.STAGE_DIR / "matching_results.tsv").stat().st_size,
                      bytes_candidates=(C.STAGE_DIR / "candidate_pairs.tsv").stat().st_size)
        r.outs += [C.rel(C.STAGE_DIR / n) for n in ("matching_results.tsv", "candidate_pairs.tsv", "README.txt")]
        C.res_set(["build", "staged"], dict(r.nums, dir=str(C.STAGE_DIR)))
        C.log_line(f"STAGED {C.rel(C.STAGE_DIR)}: matching sha256 {sha[:12]}..., candidates sha256 "
                   f"{r.nums['candidate_sha256'][:12]}..., validator {info['validator']}")


STAGES = {"candidates": stage_candidates, "build": stage_build, "stage": stage_stage}

if __name__ == "__main__":
    for st in sys.argv[1].split(","):
        STAGES[st]()
