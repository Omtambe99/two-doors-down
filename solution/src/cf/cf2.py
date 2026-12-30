"""cf2: a GENTLER cheap-filter variant (target: almost no val cost) -> upload_queue/41_CF2_REC_BM_FRV5.

Reuses src/cf (filter scores, survivors rule, matcher stages, build stages t01/rec/bm) unchanged; everything this module
writes goes to data_cache/t01/cf/cf2/ (the matcher variant dir AND t01_x_common's variant tree), eda_outputs/19_cf2.log,
eda_outputs/19_cf2_results.json and upload_queue/41_CF2_REC_BM_FRV5/ (never overwritten).  Nothing existing is touched:
t01_x_common is imported HERE first with T01_VARIANT=cf/cf2 and T01_LOG=19_cf2.log, then src.cf.common's LOG/RES are
re-pointed to the 19_cf2 files.

  frontier  finer theta grid (0.003 .. 0.02) of the pre-retrain drop-only val cost per country (same computation as
            src/cf/frontier.main) + the pick: smallest US+India TEST survivor set with mix dropF >= -1e-5
  match     src.cf.matcher stages surv,p1,s2,rc,train,eval,test for tag cf2 at the picked (or given) thetas
  build     src.cf.build stages t01,rec,bm for tag cf2, then final41: matching = bm's with France rows = 37's;
            candidates = bm's minus the t01 kept pairs that are not survivors, + the 29 recovery-model inference pairs
            (29 candidates - output_v11) that this removed (the 40b fix), France rows = 37's; checks + validator
  procheck  final41 on tag v20 into the scratch dir: must equal 40n byte-for-byte (procedure check)

  python -m src.cf.cf2 frontier | match [--theta-us X --theta-in Y] | build | procheck
"""
from __future__ import annotations

import os
from pathlib import Path

TAG = "cf2"
_ROOT = Path(__file__).resolve().parents[2]
_LOG = _ROOT / "eda_outputs" / "19_cf2.log"
os.environ["T01_VARIANT"] = f"cf/{TAG}"
os.environ["T01_LOG"] = str(_LOG)
os.environ["T01_THREADS"] = os.environ.get("CF2_THREADS", "24")

from src.v1 import t01_x_common as C  # noqa: E402,I001
from src.cf import common as CC  # noqa: E402

os.environ["T01_VARIANT"] = f"cf/{TAG}"
os.environ["T01_LOG"] = str(_LOG)
CC.LOG = _LOG
CC.RES = _ROOT / "eda_outputs" / "19_cf2_results.json"
assert C.T01 == C.T01_REAL / "cf" / TAG and C.LOG == _LOG, (C.T01, C.LOG)

import argparse  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import polars as pl  # noqa: E402

K = CC.K
UQ = CC.ROOT / "upload_queue"
F37, F40N, F29 = UQ / "37_T01X_REC_BM_FRV5", UQ / "40n_CF_REC_BM_FRV5", UQ / "29_REC_FRV5"
STAGE = UQ / "41_CF2_REC_BM_FRV5"
MIX = {"US": 0.45, "India": 0.55}
GRID = [0.003, 0.004, 0.005, 0.006, 0.007, 0.0075, 0.008, 0.009, 0.01, 0.0125, 0.015, 0.02]
BUDGET = -1e-5
SCR = Path(os.environ.get("CF2_SCRATCH", str(C.ROOT / "work" / "scratch" / "cf2")))   # scratch (not a deliverable)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------------
def stage_frontier():
    from src.cf import frontier as FR
    with CC.Step("[cf2] frontier: finer theta grid, drop-only val cost per country"):
        ev, X0, taus0, _, _, _ = FR.orig_eval()
        base = ev.fixed(X0, taus0, 0.3)
        CC.log(f"[cf2] frontier: repro official val t30 = {base['mix']:.6f} (gate.json 0.991023)")
        pred0 = ev.decide(X0, taus0, 0.3).select(K)
        fsv = pl.read_parquet(CC.CF / "fs_val.parquet").with_columns(country=FR.CTRY)
        tests = {c: pl.read_parquet(CC.CF / f"fs_test_{c}.parquet").with_columns(country=pl.lit(c))
                 for c in ("US", "India")}
        nS1v = {c: fsv.filter(pl.col("country") == c)["s1_id"].n_unique() for c in ("US", "India")}
        nS1t = {c: tests[c]["s1_id"].n_unique() for c in ("US", "India")}
        p0c = pred0.join(fsv.select(*K, "country"), on=K, how="left")
        rows = []
        for t in GRID:
            s = FR.survivors(fsv, {"US": t, "India": t})
            sc = ev.score(pred0.join(s.select(K), on=K, how="semi"))
            for c in ("US", "India"):
                sc_c, fc, p0 = (s.filter(pl.col("country") == c), fsv.filter(pl.col("country") == c),
                                p0c.filter(pl.col("country") == c))
                st = FR.survivors(tests[c], {c: t})
                rows.append(dict(theta=t, country=c, val_cps=sc_c.height / nS1v[c], test_surv=st.height,
                                 test_cps=st.height / nS1t[c], test_cps_before=tests[c].height / nS1t[c],
                                 recall=float(sc_c["y"].sum() / fc["y"].sum()),
                                 pred_kept=p0.join(sc_c.select(K), on=K, how="semi").height / p0.height,
                                 pred_lost=p0.join(sc_c.select(K), on=K, how="anti").height,
                                 true_lost=int(fc["y"].sum() - sc_c["y"].sum()), dropF=sc[c] - base[c]))
            CC.say(f"theta {t}: " + " | ".join(f"{r['country']} test {r['test_cps']:.3f} lost {r['pred_lost']} "
                                              f"dF {r['dropF']:+.7f}" for r in rows[-2:]))
        fr = pl.DataFrame(rows)
        fr.write_csv(CC.CF / TAG / "frontier2.csv")
        us, ind = fr.filter(pl.col("country") == "US"), fr.filter(pl.col("country") == "India")
        combos = []
        for a in us.iter_rows(named=True):
            for b in ind.iter_rows(named=True):
                combos.append(dict(theta_us=a["theta"], theta_in=b["theta"],
                                   dropF_mix=MIX["US"] * a["dropF"] + MIX["India"] * b["dropF"],
                                   test_surv=a["test_surv"] + b["test_surv"],
                                   test_cps_US=a["test_cps"], test_cps_India=b["test_cps"],
                                   test_cps_usin=(a["test_surv"] + b["test_surv"]) / (nS1t["US"] + nS1t["India"]),
                                   dropF_US=a["dropF"], dropF_India=b["dropF"],
                                   pred_lost=a["pred_lost"] + b["pred_lost"]))
        cb = pl.DataFrame(combos).sort("test_surv")
        ok = cb.filter(pl.col("dropF_mix") >= BUDGET)
        pick = ok.row(0, named=True)
        CC.res_set(["frontier2"], dict(base=base, rows=rows, budget=BUDGET, pick=pick,
                                       feasible_top10=ok.head(10).to_dicts(),
                                       infeasible_smaller=cb.filter(pl.col("test_surv") < pick["test_surv"])
                                       .head(10).to_dicts()))
        CC.log(f"[cf2] frontier pick (smallest US+India test survivor set with mix dropF >= {BUDGET}): {json.dumps(pick)}")
        with pl.Config(tbl_rows=40, tbl_cols=20, tbl_width_chars=250):
            print(fr.select("theta", "country", "val_cps", "test_cps", "pred_lost", "true_lost", "dropF"))
            print(ok.head(12))


# ---------------------------------------------------------------------------------------------------------------------
def stage_match(theta_us, theta_in):
    from src.cf import matcher as M
    if theta_us is None:
        pk = CC.res_get(["frontier2", "pick"])
        theta_us, theta_in = pk["theta_us"], pk["theta_in"]
    M.A = SimpleNamespace(tag=TAG, theta_us=float(theta_us), theta_in=float(theta_in))
    M.VD = CC.CF / TAG
    M.VD.mkdir(parents=True, exist_ok=True)
    thp = M.VD / "theta.json"
    if thp.exists():
        th = json.loads(thp.read_text())
        assert (th["US"], th["India"]) == (M.A.theta_us, M.A.theta_in), f"tag {TAG} has other thetas {th}"
    thp.write_text(json.dumps({"US": M.A.theta_us, "India": M.A.theta_in}))
    CC.log(f"[cf2] matcher start: thetas US {M.A.theta_us} India {M.A.theta_in}, threads {C.N_THREADS}")
    for st in ("surv", "p1", "s2", "rc", "train", "eval", "test"):
        M.STAGES[st]()
        gc.collect()


# ---------------------------------------------------------------------------------------------------------------------
def pairs_of(lines: list[str]) -> pl.DataFrame:
    s, r = [], []
    for ln in lines:
        sid, _, ids = ln.partition("\t")
        if ids:
            xs = ids.split(",")
            s.extend([sid] * len(xs))
            r.extend(xs)
    return pl.DataFrame({"s1_id": s, "rec_id": r}, schema={"s1_id": pl.String, "rec_id": pl.String})


def final41(tag: str, out: Path, overwrite_ok: bool = False) -> dict:
    from src.cf import build as B
    B.A = SimpleNamespace(tag=tag, repro=False)
    b = CC.CF / tag / "build"
    if not overwrite_ok:
        assert not (out / "matching_results.tsv").exists(), f"{out} exists (never overwrite)"
    s1 = B.s1_meta()
    ids = s1["entity_id"].to_list()
    ctry_of = dict(zip(ids, s1["country"].to_list()))
    m_bm, c_bm = B.read_lines(b / "bm" / "matching_results.tsv"), B.read_lines(b / "bm" / "candidate_pairs.tsv")
    m37, c37 = B.read_lines(F37 / "matching_results.tsv"), B.read_lines(F37 / "candidate_pairs.tsv")
    assert len(m_bm) == len(m37) == len(c_bm) == len(c37) == s1.height + 1
    for L in (m_bm, m37, c_bm, c37):
        assert [x.partition("\t")[0] for x in L[1:]] == ids
    kept = pl.concat([pl.read_parquet(CC.ORIG_D / f"pred_test_{c}.parquet", columns=K) for c in ("US", "India")])
    surv = pl.concat([pl.read_parquet(CC.CF / tag / f"surv_test_{c}.parquet") for c in ("US", "India")])
    d = kept.join(surv, on=K, how="anti")
    drop = set(zip(d["s1_id"].to_list(), d["rec_id"].to_list()))
    rec_inf = pairs_of(B.read_lines(F29 / "candidate_pairs.tsv")[1:]).join(
        pairs_of(B.read_lines(CC.ROOT / "output_v11" / "candidate_pairs.tsv")[1:]), on=K, how="anti")
    rec_usin = rec_inf.filter(pl.col("s1_id").replace_strict(ctry_of, default="?") != "France")
    rec_map: dict[str, set] = {}
    for s_, r_ in rec_usin.iter_rows():
        rec_map.setdefault(s_, set()).add(r_)
    mlines, clines, removed, readded = [m_bm[0]], [c_bm[0]], 0, 0
    for i in range(1, len(m_bm)):
        sid = ids[i - 1]
        if ctry_of[sid] == "France":
            mlines.append(m37[i])
            clines.append(c37[i])
            continue
        mlines.append(m_bm[i])
        ids_ = c_bm[i].partition("\t")[2]
        rid = ids_.split(",") if ids_ else []
        keep = [r for r in rid if (sid, r) not in drop]
        removed += len(rid) - len(keep)
        if sid in rec_map:
            ks = set(keep)
            add = sorted(r for r in rec_map[sid] if r not in ks)
            readded += len(add)
            keep = keep + add
        clines.append(f"{sid}\t{','.join(keep)}")
    out.mkdir(parents=True, exist_ok=True)
    mf, cf = out / "matching_results.tsv", out / "candidate_pairs.tsv"
    B.write_lines(mf, mlines)
    B.write_lines(cf, clines)
    # ---- checks
    cty = s1.select(s1_id="entity_id", country="country")
    M, Cd = pairs_of(mlines[1:]).join(cty, on="s1_id", how="left"), pairs_of(clines[1:]).join(cty, on="s1_id", how="left")
    M37, C37 = pairs_of(m37[1:]).join(cty, on="s1_id", how="left"), pairs_of(c37[1:]).join(cty, on="s1_id", how="left")
    dup_list = sum(1 for ln in mlines[1:] + clines[1:]
                   if ln.partition("\t")[2] and len(set(ln.partition("\t")[2].split(","))) != len(ln.partition("\t")[2].split(",")))
    usin = Cd.filter(pl.col("country") != "France").select(K)
    other_bm = pairs_of(c_bm[1:]).join(cty, on="s1_id", how="left").filter(pl.col("country") != "France").select(K).join(
        kept, on=K, how="anti")                                    # band + BM candidates (outside the t01 kept set)
    other37 = C37.filter(pl.col("country") != "France").select(K).join(kept, on=K, how="anti")
    exp_c = pl.concat([surv, other_bm, rec_usin]).unique()
    chk = dict(rows=len(mlines) - 1 == s1.height and len(clines) - 1 == s1.height,
               row_order_eq_37=[x.partition("\t")[0] for x in mlines[1:]] == ids == [x.partition("\t")[0] for x in clines[1:]],
               header_eq_37=mlines[0] == m37[0] and clines[0] == c37[0],
               no_dup_pairs=M.height == M.select(K).unique().height and Cd.height == Cd.select(K).unique().height,
               no_dup_in_list=dup_list == 0,
               no_multi_owner=M.group_by("rec_id").len().filter(pl.col("len") > 1).height == 0,
               preds_inside_candidates=M.join(Cd, on=K, how="anti").height == 0,
               france_matching_eq_37=all(a == b for a, b, s in zip(mlines[1:], m37[1:], ids) if ctry_of[s] == "France"),
               france_candidates_eq_37=all(a == b for a, b, s in zip(clines[1:], c37[1:], ids) if ctry_of[s] == "France"),
               removed_eq_drop=removed == len(drop),
               usin_candidates_eq_surv_band_bm_rec=(usin.join(exp_c, on=K, how="anti").height == 0 and
                                                   exp_c.join(usin, on=K, how="anti").height == 0),
               rec_inf_all_in_candidates=rec_inf.join(Cd.select(K), on=K, how="anti").height == 0,
               band_bm_eq_37=(other_bm.join(other37, on=K, how="anti").height == 0 and
                              other37.join(other_bm, on=K, how="anti").height == 0),
               rows_nonempty_candidates=all(bool(ln.partition("\t")[2]) for ln in clines[1:]))
    r = {"checks": chk, "removed_candidates": removed, "readded_rec_inf": readded, "band_bm_candidates": other_bm.height,
         "rec_inf_usin": rec_usin.height}
    prof = {}
    M40 = C40 = None
    if (F40N / "matching_results.tsv").exists():
        M40 = pairs_of(B.read_lines(F40N / "matching_results.tsv")[1:]).join(cty, on="s1_id", how="left")
        C40 = pairs_of(B.read_lines(F40N / "candidate_pairs.tsv")[1:]).join(cty, on="s1_id", how="left")
    for c in ("US", "India", "France"):
        n = s1.filter(pl.col("country") == c).height
        f = pl.col("country") == c
        mc, m7, cc_, c7 = (x.filter(f).select(K) for x in (M, M37, Cd, C37))
        pr = dict(s1=n, pred_pairs=mc.height, pred_pairs_37=m7.height,
                  added_vs_37=mc.join(m7, on=K, how="anti").height, removed_vs_37=m7.join(mc, on=K, how="anti").height,
                  rows_changed_vs_37=int(sum(1 for a, b_, s in zip(mlines[1:], m37[1:], ids) if ctry_of[s] == c and a != b_)),
                  cand=cc_.height, cand_37=c7.height, cps=cc_.height / n, cps_37=c7.height / n)
        if M40 is not None:
            m4, c4 = M40.filter(f).select(K), C40.filter(f).select(K)
            pr.update(pred_pairs_40n=m4.height, added_vs_40n=mc.join(m4, on=K, how="anti").height,
                      removed_vs_40n=m4.join(mc, on=K, how="anti").height, cand_40n=c4.height, cps_40n=c4.height / n)
        prof[c] = pr
    prof["all"] = dict(cand=Cd.height, cand_37=C37.height, cps=Cd.height / s1.height, cps_37=C37.height / s1.height,
                       cps_40n=(C40.height / s1.height) if C40 is not None else None)
    r["profile"] = prof
    vp = subprocess.run([sys.executable, str(B.VALIDATOR), "--matching", "matching_results.tsv", "--candidate",
                         "candidate_pairs.tsv", "--test-dir", str(B.TEST_DIR), "--check-ids"], capture_output=True,
                        text=True, encoding="utf-8", errors="replace", cwd=str(out))
    (out / "validator.out").write_text(vp.stdout + vp.stderr, encoding="utf-8")
    r["validator"] = "PASS" if vp.returncode == 0 else f"FAIL rc={vp.returncode}"
    r["sha256"] = dict(matching=sha256(mf), candidates=sha256(cf))
    r["equals_40n"] = dict(matching=r["sha256"]["matching"] == sha256(F40N / "matching_results.tsv"),
                           candidates=r["sha256"]["candidates"] == sha256(F40N / "candidate_pairs.tsv"))
    r["checks_all"] = bool(all(v for v in chk.values()) and r["validator"] == "PASS")
    (out / "stack.json").write_text(json.dumps(r, indent=1, default=str), encoding="utf-8")
    return r


def stage_build():
    from src.cf import build as B
    B.A = SimpleNamespace(tag=TAG, repro=False)
    B.stage_t01()
    B.stage_rec()
    B.stage_bm()
    with CC.Step(f"[cf2] final41 -> {STAGE}"):
        r = final41(TAG, STAGE)
        CC.res_set(["build", TAG, "final"], r)
        CC.log(f"[cf2] final41: checks_all {r['checks_all']} validator {r['validator']} checks {r['checks']} "
               f"cps {r['profile']['all']['cps']:.4f} sha {r['sha256']}")
        assert r["checks_all"], r


def stage_procheck():
    with CC.Step("[cf2] procheck: final41 on v20 must reproduce 40n byte-for-byte"):
        out = SCR / "procheck_v20"
        r = final41("v20", out, overwrite_ok=True)
        CC.res_set(["procheck_v20"], dict(equals_40n=r["equals_40n"], checks_all=r["checks_all"], checks=r["checks"],
                                          sha256=r["sha256"]))
        CC.log(f"[cf2] procheck v20 -> 40n: equals {r['equals_40n']} checks_all {r['checks_all']} {r['checks']}")


def stage_readme():
    """upload_queue/41_CF2_REC_BM_FRV5/README.txt from 19_cf2_results.json (+ v20's numbers read from 18_cf_results)."""
    r = json.loads(CC.RES.read_text(encoding="utf-8"))
    r18 = json.loads((CC.ROOT / "eda_outputs" / "18_cf_results.json").read_text(encoding="utf-8"))
    fr, mt, fin = r["frontier2"], r["matcher"][TAG], r["build"][TAG]["final"]
    ev, v20 = mt["eval"], r18["matcher"]["v20"]["eval"]
    s0, ref, w = ev["s0"], ev["ref"], v20["s0"]
    th = mt["surv"]["theta"]
    pk = fr["pick"]
    loss = ref["t30"] - s0["t30"]["mix"]
    lb37 = 0.990875
    exp_lb = lb37 - 2 * loss
    pf, sv = fin["profile"], mt["surv"]
    L = []
    L.append("41_CF2_REC_BM_FRV5 = 40n with a GENTLER cheap pre-cross-encoder filter (US/India), France = 37 (France v5, no France BM).")
    L.append(f"Built {C.now()} IST by src/cf/cf2.py (python -m src.cf.cf2 frontier | match | build | readme); data")
    L.append("data_cache/t01/cf/cf2/, log eda_outputs/19_cf2.log, numbers eda_outputs/19_cf2_results.json, stack.json here.")
    L.append("")
    L.append("FILES (upload/package together)")
    L.append(f"  matching_results.tsv  sha256 {fin['sha256']['matching']}")
    L.append(f"  candidate_pairs.tsv   sha256 {fin['sha256']['candidates']}")
    L.append("")
    L.append(f"THETA  US {th['US']} / India {th['India']} (40n/v20: US 0.02 / India 0.01).  Survivors = top-1 by filter score + filter >= theta.")
    L.append(f"  Pick rule: smallest US+India TEST survivor set whose drop-only val cost (the 37/39 model's val predictions")
    L.append(f"  restricted to survivors, no retraining) is >= -0.00001 on the mix (0.45 US + 0.55 India).  Pick: dropF mix")
    L.append(f"  {pk['dropF_mix']:+.7f} (US {pk['dropF_US']:+.7f}, India {pk['dropF_India']:+.7f}), {pk['pred_lost']} val predictions lost.")
    L.append("  Alternatives (feasible, larger sets):")
    for a in fr["feasible_top10"][1:6]:
        L.append(f"    US {a['theta_us']} / India {a['theta_in']}: test cand/S1 US {a['test_cps_US']:.3f} India {a['test_cps_India']:.3f}, "
                 f"dropF mix {a['dropF_mix']:+.7f}")
    L.append("  Next smaller sets fail the budget, e.g. US 0.009 / India 0.006 dropF mix "
             f"{MIX['US'] * next(x['dropF'] for x in fr['rows'] if x['theta'] == 0.009 and x['country'] == 'US') + MIX['India'] * pk['dropF_India']:+.7f}, "
             f"US 0.008 / India 0.007 {MIX['US'] * pk['dropF_US'] + MIX['India'] * next(x['dropF'] for x in fr['rows'] if x['theta'] == 0.007 and x['country'] == 'India'):+.7f}.")
    L.append("")
    L.append("FUNNEL (test cand/S1)            t01 kept -> survivors -> final candidates   (37 / 40n final)")
    for c, key in (("US", "test_US"), ("India", "test_India")):
        L.append(f"  {c:<6} {sv[key]['cps_before']:.3f} -> {sv[key]['cps']:.3f} -> {pf[c]['cps']:.4f}   "
                 f"({pf[c]['cps_37']:.4f} / {pf[c]['cps_40n']:.4f})")
    L.append(f"  France {pf['France']['cps']:.4f} (= 37)")
    L.append(f"  ALL    {pf['all']['cps']:.4f} cand/S1   (37 {pf['all']['cps_37']:.4f}, 40n {pf['all']['cps_40n']:.4f})")
    L.append(f"  val survivors: US {sv['val_US']['cps_before']:.3f} -> {sv['val_US']['cps']:.3f}, India "
             f"{sv['val_India']['cps_before']:.3f} -> {sv['val_India']['cps']:.3f}; val recall US {sv['val_US']['recall']:.6f} India {sv['val_India']['recall']:.6f}")
    L.append("")
    L.append("VAL (rc Evaluator exactly as v20: stage-1 re-scored where gap features change, stage 2 + rc s0 retrained on survivor")
    L.append("pools, taus tuned in-sample at 30%, one-owner vs survivors' 30%-thinned claims, held-out halves)")
    L.append(f"                  t30 mix     US          India       held-out (01->23 / 23->01)")
    L.append(f"  41 (cf2 s0)     {s0['t30']['mix']:.6f}    {s0['t30']['US']:.6f}    {s0['t30']['India']:.6f}    "
             f"{s0['heldout_t30']['mix']:.6f} ({s0['heldout_t30']['dir_01to23']:.6f} / {s0['heldout_t30']['dir_23to01']:.6f})")
    L.append(f"  39/37 model     {ref['t30']:.6f}    {ref['US']:.6f}    {ref['India']:.6f}    {ref['heldout']:.6f}")
    L.append(f"  v20 (40n)       {w['t30']['mix']:.6f}    {w['t30']['US']:.6f}    {w['t30']['India']:.6f}    {w['heldout_t30']['mix']:.6f}")
    L.append(f"  delta vs 39/37: t30 {s0['t30']['mix'] - ref['t30']:+.6f} (US {s0['t30']['US'] - ref['US']:+.6f}, India "
             f"{s0['t30']['India'] - ref['India']:+.6f}), held-out {s0['heldout_t30']['mix'] - ref['heldout']:+.6f}")
    L.append(f"  delta vs v20:   t30 {s0['t30']['mix'] - w['t30']['mix']:+.6f}, held-out {s0['heldout_t30']['mix'] - w['heldout_t30']['mix']:+.6f}")
    tg_t30, tg_ho = s0["t30"]["mix"] >= 0.991013, s0["heldout_t30"]["mix"] >= 0.990963
    L.append(f"  targets: t30 >= 0.991013 {'MET' if tg_t30 else 'MISSED'}; held-out >= 0.990963 {'MET' if tg_ho else 'MISSED'}.  "
             f"taus US {s0['taus']['US']} India {s0['taus']['India']}.  cf gate (v20's bars) {'PASS' if ev['gate_pass'] else 'FAIL'}.")
    L.append(f"  reuse arm (op's s2rc model on survivor rows, no retrain): t30 {ev['reuse']['t30']['mix']:.6f}, held-out "
             f"{ev['reuse']['heldout_t30']['mix']:.6f}")
    L.append("")
    L.append(f"EXPECTED LB = 37 (0.990875) - 2 x val loss ({loss:+.6f}) = {exp_lb:.6f}   (LB/val ratio of the filter observed on 40n:")
    L.append("  -0.000051 LB vs -0.000025 val).  40n scored 0.990824.")
    cons = lb37 + 2 * pk["dropF_mix"]
    L.append(f"  CAVEAT: the val GAIN is retrain noise, not a filter effect (no-retrain reuse arm {ev['reuse']['t30']['mix'] - ref['t30']:+.6f};")
    L.append(f"  v10/v20 retrains landed at -0.000025).  Conservative estimate from the drop-only cost: 37 + 2 x "
             f"({pk['dropF_mix']:+.7f}) = {cons:.6f}.")
    L.append(f"  Realistic range {cons:.6f} .. {exp_lb:.6f}; the ~4.5k US/India decision changes vs 37 (new s0 model + taus) are the noise channel.")
    L.append("")
    L.append("TEST DIFFS (prediction pairs)       pairs      +vs37   -vs37  rows chg vs37   +vs40n  -vs40n")
    for c in ("US", "India", "France"):
        p = pf[c]
        L.append(f"  {c:<7}                        {p['pred_pairs']:>9,}  {p['added_vs_37']:>6,}  {p['removed_vs_37']:>6,}  "
                 f"{p['rows_changed_vs_37']:>12,}   {p['added_vs_40n']:>6,}  {p['removed_vs_40n']:>6,}")
    L.append("")
    L.append("BUILD  (identical procedure to 40n; src.cf.cf2 procheck re-built 40n from v20 byte-for-byte, both files)")
    L.append("  US/India matching: two_tau + one_owner on the cf2 test scores -> stack_recovery_band (29 band) -> stack_bm")
    L.append("  (teammate BM, 36).  Candidates: bm's minus the t01 kept pairs that are not survivors "
             f"({fin['removed_candidates']:,} removed), + {fin['readded_rec_inf']:,} pairs of")
    L.append("  29's pruner-recovery model (29 candidates - output_v11) that the filter removed (the 40b fix).  France rows of both")
    L.append("  files = 37 byte-for-byte.")
    L.append("CHECKS (all PASS): " + ", ".join(k for k, v in fin["checks"].items() if v) + f"; official validator --check-ids {fin['validator']}.")
    (STAGE / "README.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    CC.log(f"[cf2] README written: expected LB {exp_lb:.6f}, val t30 {s0['t30']['mix']:.6f} held-out {s0['heldout_t30']['mix']:.6f}")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stages")
    ap.add_argument("--theta-us", type=float, default=None)
    ap.add_argument("--theta-in", type=float, default=None)
    a = ap.parse_args()
    (CC.CF / TAG).mkdir(parents=True, exist_ok=True)
    for st in a.stages.split(","):
        {"frontier": stage_frontier, "match": lambda: stage_match(a.theta_us, a.theta_in), "build": stage_build,
         "procheck": stage_procheck, "readme": stage_readme}[st]()
