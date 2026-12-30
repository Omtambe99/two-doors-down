"""cf step C: build upload_queue/40_CF_REC_BM_FRBM exactly the way file 39 was built, with the US/India t01 rows
re-decided by the cf matcher on the survivors.

  t01   data_cache/t01/cf/<tag>/build/t01: matching = upload_queue/28_T01_RC_FRV5 with every US/India row replaced by
        make_variant's two_tau + one_owner on scores_test_<C> (the cf s0 taus); France rows = 28's (France v5).
        candidate_pairs.tsv = 28's (the full t01 kept set: the band definition of 33/37/39 stays the same).
        --repro: the op's own test scores + taus instead -> must equal 28 byte-for-byte (procedure check).
  rec   python -m src.stack_recovery_band --t01-dir <t01> --rec-dir upload_queue/29_REC_FRV5
        --base24 upload_queue/24_FCX_RC_FRV4/matching_results.tsv --out-dir <rec> --no-validate
  bm    python src/stack_bm.py --base-dir <rec> --bm-new upload_queue/36_BM_REC_FRV5 --bm-base upload_queue/29_REC_FRV5
        --out-dir <bm> --france-eq upload_queue/25_FCXRC_FRV5 --france-eq upload_queue/29_REC_FRV5 --no-validator
  final matching = bm's with France rows = 39's (byte-for-byte); candidates = bm's with the t01 kept pairs that are NOT
        survivors removed from the US/India lists (so US/India = survivors + band candidates + BM candidates) and
        France rows = 39's.  Checks + official validator -> upload_queue/40_CF_REC_BM_FRBM (never overwritten).

  python -m src.cf.build t01,rec,bm,final --tag v1
"""
from __future__ import annotations

from src.cf import common as CC  # noqa: I001

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402

K = CC.K
ROOT = CC.ROOT
UQ = ROOT / "upload_queue"
F28, F29, F39 = UQ / "28_T01_RC_FRV5", UQ / "29_REC_FRV5", UQ / "39_T01X_REC_BM_FRBM"
STAGE = UQ / "40_CF_REC_BM_FRBM"
SR = ROOT / "6ab10eb3b23ba_student_resource" / "student_resource"
VALIDATOR = SR / "utils" / "validate_submission.py"
TEST_DIR = SR / "dataset" / "test"
A = None


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def read_lines(p: Path) -> list[str]:
    with open(p, "r", encoding="utf-8", newline="") as f:
        d = f.read()
    assert "\r" not in d and d.endswith("\n")
    return d[:-1].split("\n")


def write_lines(p: Path, lines: list[str]):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def pairs_of(lines: list[str]) -> pl.DataFrame:
    s, r = [], []
    for ln in lines:
        sid, _, ids = ln.partition("\t")
        if ids:
            for x in ids.split(","):
                s.append(sid)
                r.append(x)
    return pl.DataFrame({"s1_id": s, "rec_id": r})


def s1_meta() -> pl.DataFrame:
    return pl.read_parquet(CC.C.CACHE / "test_s1.parquet", columns=["entity_id", "country", "row_idx"]).sort("row_idx")


def bdir() -> Path:
    return CC.CF / A.tag / ("build_repro" if A.repro else "build")


def taus_scores(ctry: str):
    if A.repro:
        g = json.loads((CC.T01 / "gate.json").read_text(encoding="utf-8"))
        return tuple(g["taus"][ctry]), CC.ORIG_RC / "test" / f"scores_s0_{ctry}.parquet"
    ev = CC.res_get(["matcher", A.tag, "eval"])
    assert ev and ev["gate_pass"], "cf gate did not pass: nothing is built"
    return tuple(ev["s0"]["taus"][ctry]), CC.CF / A.tag / f"scores_test_{ctry}.parquet"


def stage_t01():
    import src.france.make_variant as MV
    out = bdir() / "t01"
    with CC.Step(f"[{A.tag}] build t01 ({'REPRO of 28' if A.repro else 'cf scores'}) -> {out}"):
        s1 = s1_meta()
        ctry_of = dict(zip(s1["entity_id"].to_list(), s1["country"].to_list()))
        exp, info = {}, {}
        for c in ("US", "India"):
            t, path = taus_scores(c)
            sc = pl.read_parquet(path, columns=[*K, "p"]).rename({"p": "score"})
            pred = MV.one_owner(MV.two_tau(sc, *t), sc)
            g = pred.group_by("s1_id").agg(pl.col("rec_id").sort().str.join(","))
            exp.update(dict(zip(g["s1_id"].to_list(), g["rec_id"].to_list())))
            info[c] = dict(taus=list(t), pred_pairs=pred.height, scored=sc.height,
                           multi_owner=int(pred.group_by("rec_id").len().filter(pl.col("len") > 1).height))
        base = read_lines(F28 / "matching_results.tsv")
        lines = [base[0]]
        for ln in base[1:]:
            sid = ln.partition("\t")[0]
            lines.append(f"{sid}\t{exp.get(sid, '')}" if ctry_of[sid] in ("US", "India") else ln)
        write_lines(out / "matching_results.tsv", lines)
        write_lines(out / "candidate_pairs.tsv", read_lines(F28 / "candidate_pairs.tsv"))
        info["sha256"] = sha256(out / "matching_results.tsv")
        info["equals_28"] = info["sha256"] == sha256(F28 / "matching_results.tsv")
        CC.res_set(["build", A.tag + ("_repro" if A.repro else ""), "t01"], info)
        CC.log(f"[{A.tag}] build t01: {json.dumps(info)}")
        if A.repro:
            assert info["equals_28"], "repro of 28 failed"


def run(cmd: list[str], name: str):
    b = bdir()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(ROOT),
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    (b / f"{name}.out").write_text(p.stdout + p.stderr, encoding="utf-8")
    assert p.returncode == 0, f"{name} failed (see {b / (name + '.out')})"


def stage_rec():
    b = bdir()
    with CC.Step(f"[{A.tag}] build rec (stack_recovery_band)"):
        run([sys.executable, "-m", "src.stack_recovery_band", "--t01-dir", str(b / "t01"), "--rec-dir",
             "upload_queue/29_REC_FRV5", "--base24", "upload_queue/24_FCX_RC_FRV4/matching_results.tsv",
             "--out-dir", str(b / "rec"), "--no-validate"], "rec")


def stage_bm():
    b = bdir()
    with CC.Step(f"[{A.tag}] build bm (stack_bm)"):
        run([sys.executable, "src/stack_bm.py", "--base-dir", str(b / "rec"), "--bm-new", "upload_queue/36_BM_REC_FRV5",
             "--bm-base", "upload_queue/29_REC_FRV5", "--out-dir", str(b / "bm"), "--france-eq",
             "upload_queue/25_FCXRC_FRV5", "--france-eq", "upload_queue/29_REC_FRV5", "--no-validator"], "bm")


def stage_final():
    b = bdir()
    out = (b / "final") if A.repro else STAGE
    if not A.repro:
        assert not (out / "matching_results.tsv").exists(), f"{out} exists (never overwrite)"
    with CC.Step(f"[{A.tag}] build final -> {out}"):
        s1 = s1_meta()
        ctry_of = dict(zip(s1["entity_id"].to_list(), s1["country"].to_list()))
        m_bm, c_bm = read_lines(b / "bm" / "matching_results.tsv"), read_lines(b / "bm" / "candidate_pairs.tsv")
        m39, c39 = read_lines(F39 / "matching_results.tsv"), read_lines(F39 / "candidate_pairs.tsv")
        assert len(m_bm) == len(m39) == len(c_bm) == len(c39) == s1.height + 1
        ids = s1["entity_id"].to_list()
        for L in (m_bm, m39, c_bm, c39):
            assert [x.partition("\t")[0] for x in L[1:]] == ids
        # removed from the candidate lists: t01 kept pairs that are not survivors (none when --repro)
        if A.repro:
            drop = set()
        else:
            kept = pl.concat([pl.read_parquet(CC.ORIG_D / f"pred_test_{c}.parquet", columns=K) for c in ("US", "India")])
            surv = pl.concat([pl.read_parquet(CC.CF / A.tag / f"surv_test_{c}.parquet") for c in ("US", "India")])
            d = kept.join(surv, on=K, how="anti")
            drop = set(zip(d["s1_id"].to_list(), d["rec_id"].to_list()))
        mlines, clines, removed = [m_bm[0]], [c_bm[0]], 0
        for i in range(1, len(m_bm)):
            sid = ids[i - 1]
            if ctry_of[sid] == "France":
                mlines.append(m39[i])
                clines.append(c39[i])
                continue
            mlines.append(m_bm[i])
            ln = c_bm[i]
            if drop:
                rid = ln.partition("\t")[2].split(",") if ln.partition("\t")[2] else []
                keep = [r for r in rid if (sid, r) not in drop]
                removed += len(rid) - len(keep)
                ln = f"{sid}\t{','.join(keep)}"
            clines.append(ln)
        out.mkdir(parents=True, exist_ok=True)
        mf, cf = out / "matching_results.tsv", out / "candidate_pairs.tsv"
        write_lines(mf, mlines)
        write_lines(cf, clines)
        # checks
        M, Cd = pairs_of(mlines[1:]), pairs_of(clines[1:])
        M39, C39 = pairs_of(m39[1:]), pairs_of(c39[1:])
        cty = s1.select(s1_id="entity_id", country="country")
        M, Cd, M39, C39 = (x.join(cty, on="s1_id", how="left") for x in (M, Cd, M39, C39))
        dup_list = sum(1 for ln in mlines[1:] + clines[1:]
                       if ln.partition("\t")[2] and len(set(ln.partition("\t")[2].split(","))) != len(ln.partition("\t")[2].split(",")))
        chk = dict(rows=len(mlines) - 1 == s1.height and len(clines) - 1 == s1.height,
                   header=mlines[0] == m39[0] and clines[0] == c39[0],
                   no_dup_pairs=M.height == M.select(K).unique().height and Cd.height == Cd.select(K).unique().height,
                   no_dup_in_list=dup_list == 0,
                   no_multi_owner=M.group_by("rec_id").len().filter(pl.col("len") > 1).height == 0,
                   preds_inside_candidates=M.join(Cd, on=K, how="anti").height == 0,
                   france_matching_eq_39=all(a == b for a, b, s in zip(mlines[1:], m39[1:], ids) if ctry_of[s] == "France"),
                   france_candidates_eq_39=all(a == b for a, b, s in zip(clines[1:], c39[1:], ids) if ctry_of[s] == "France"),
                   removed_eq_drop=removed == len(drop))
        if not A.repro:
            surv = pl.concat([pl.read_parquet(CC.CF / A.tag / f"surv_test_{c}.parquet") for c in ("US", "India")])
            usin = Cd.filter(pl.col("country") != "France").select(K)
            c39u = C39.filter(pl.col("country") != "France").select(K)
            kept = pl.concat([pl.read_parquet(CC.ORIG_D / f"pred_test_{c}.parquet", columns=K) for c in ("US", "India")])
            other39 = c39u.join(kept, on=K, how="anti")           # band + BM candidates of 39
            exp_c = pl.concat([surv, other39]).unique()
            chk["usin_candidates_eq_survivors_plus_band_bm"] = (usin.join(exp_c, on=K, how="anti").height == 0 and
                                                                exp_c.join(usin, on=K, how="anti").height == 0)
            chk["band_bm_candidates_count"] = other39.height
        r = {"checks": chk, "removed_candidates": removed}
        prof = {}
        for c in ("US", "India", "France"):
            n = s1.filter(pl.col("country") == c).height
            mc, m9 = M.filter(pl.col("country") == c).select(K), M39.filter(pl.col("country") == c).select(K)
            cc_, c9 = Cd.filter(pl.col("country") == c).select(K), C39.filter(pl.col("country") == c).select(K)
            prof[c] = dict(s1=n, pred_pairs=mc.height, pred_pairs_39=m9.height,
                           pairs_added_vs_39=mc.join(m9, on=K, how="anti").height,
                           pairs_removed_vs_39=m9.join(mc, on=K, how="anti").height,
                           cand=cc_.height, cand_39=c9.height, cps=cc_.height / n, cps_39=c9.height / n,
                           preds_per_s1=mc.height / n, preds_per_s1_39=m9.height / n)
        prof["all"] = dict(cand=Cd.height, cand_39=C39.height, cps=Cd.height / s1.height, cps_39=C39.height / s1.height)
        r["profile"] = prof
        vp = subprocess.run([sys.executable, str(VALIDATOR), "--matching", str(mf), "--candidate", str(cf), "--test-dir",
                             str(TEST_DIR), "--check-ids"], capture_output=True, text=True, encoding="utf-8",
                            errors="replace", cwd=str(out))
        (out / "validator.out").write_text(vp.stdout + vp.stderr, encoding="utf-8")
        r["validator"] = "PASS" if vp.returncode == 0 else f"FAIL rc={vp.returncode}"
        r["sha256"] = dict(matching=sha256(mf), candidates=sha256(cf))
        r["equals_39"] = (r["sha256"]["matching"] == sha256(F39 / "matching_results.tsv") and
                          r["sha256"]["candidates"] == sha256(F39 / "candidate_pairs.tsv"))
        chk_ok = all(v for k, v in chk.items() if isinstance(v, bool))
        r["checks_all"] = bool(chk_ok and r["validator"] == "PASS")
        (out / "stack.json").write_text(json.dumps(r, indent=1, default=str), encoding="utf-8")
        CC.res_set(["build", A.tag + ("_repro" if A.repro else ""), "final"], r)
        CC.log(f"[{A.tag}] build final{' (repro)' if A.repro else ''}: checks_all {r['checks_all']} validator "
               f"{r['validator']} equals_39 {r['equals_39']} cps {prof['all']['cps']:.4f} (39 {prof['all']['cps_39']:.4f}) "
               f"sha {r['sha256']}")
        assert r["checks_all"], r
        if A.repro:
            assert r["equals_39"], "procedure does not reproduce 39"


STAGES = {"t01": stage_t01, "rec": stage_rec, "bm": stage_bm, "final": stage_final}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stages")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--repro", action="store_true")
    A = ap.parse_args()
    for st in A.stages.split(","):
        STAGES[st]()
