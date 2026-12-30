"""Driver: record-competition (rc) stage-2 features on a stage-1 op (robust version, 09_next_ideas.md item #3 / U2).

    python -m src.v1.rc_run --op t03full_ce --extra data_cache/ce/ce_extra_full.parquet --stages all
    python -m src.v1.rc_run --op t03full_ce2 --extra data_cache/ce2/ce_extra_full.parquet \
        --base-file upload_queue/18_FC2_B1/matching_results.tsv --stage-dir upload_queue/19_FC2RC_B1 --stages all

--op NAME     the stage-1/stage-2 op (models + val predictions in data_cache/v1/p/op_NAME/, read only); NAME must be
              t03full_<variant> (the baseline_v12full --variant used to build it; e.g. ce, ce2)
--extra P,..  the op's extra pair-feature parquet files (the baseline_v12full --extra of that op); test path only
--bag         the op's stage-1 is the 3-seed bag (valpred_bag / s2pred_val_bag / bag/pred_test_<c>); val stage-2
              rows are recomputed from valpred_bag (baseline_v12full.s2_features_for)
Everything written goes to data_cache/rc/op_NAME[_bag]/ (never into the op dir), eda_outputs/10_rc.log (one line per
run), eda_outputs/10_rc_results.json (key NAME[_bag]); the file to upload to --stage-dir, only if the gates pass.

Stages (each resumable: skipped when its outputs exist, --force redoes):
  feats      rc features (src/v1/rc_features.py) for the op's stage-2 TRAINING rows from a 30%-thinned claimant pool
             (training queries OOF p, hash seed per stage-2 seed; val queries full-model p) and for the VAL rows at
             0 / 30 / 50% thinning of the training claimants (eval hash seed 3); label-free density profile vs test.
  train      stage 2 = baseline_v12full.train_s2_lowmem (the op's stage-2 recipe: lr 0.04, early stop on 10% held-out
             training queries, refit 1.1x, max 8000 rounds) on ALL the op's s2_train rows with the op's stage-2
             features + RC_FEATS, seeds 0 and 1; val predicted at 0/30/50% thinning.
  eval       base = the op's own stage-2 predictions, production taus, one-owner vs all universe claimants (training
             claims = two-tau on OOF p with the same taus) at 0/30/50% thinning; rc arms seed 0, seed 1 and their
             mean ('bag'): taus tuned in-sample at 30%, then FIXED for 0/30/50%; held-out halves; gates.  The staged
             arm is --arm (default: the first seed's single model; the second seed is its replication, gate G4).
  testfeats  rc features of every test pair from ALL test S1 of the country (full-model stage-1 p1 of the op).
  test       per country (one subprocess each): the op's predict_test code path (cached blocking, pruner, features,
             stage 1) with the stage-2 rows extended by the rc features and the rc stage-2 model(s); checks: kept pairs
             and p1 identical to the op's saved test predictions, the op's own stage-2 model on the recomputed rows
             reproduces its saved p2, no stage-2 row without rc features.
  testcheck  re-runs the test checks from the saved files (no recomputation).
  build      US + India rows (rc taus + one-owner, src/france/make_variant.py) on top of --base-file (France rows
             byte-identical), official validator, all pairs in output_v11/candidate_pairs.tsv, test profile vs the
             base file; staged to --stage-dir with README.txt ONLY if every gate passed.
Threads: RC_THREADS (default 12).
"""
from __future__ import annotations

import os

N_THREADS = int(os.environ.get("RC_THREADS", "12"))
for _v in ("RC_THREADS", "V11_THREADS", "V1B_THREADS", "V1_THREADS", "S2_THREADS", "BV0_THREADS", "POLARS_MAX_THREADS",
           "OMP_NUM_THREADS", "BLOCKING_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = str(N_THREADS)

import argparse  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v1 import rc_features as RCF  # noqa: E402

K, RC_FEATS = RCF.K, RCF.RC_FEATS
CACHE, OUT = ROOT / "data_cache", ROOT / "eda_outputs"
P = CACHE / "v1" / "p"
LOG = OUT / "10_rc.log"
RES = OUT / "10_rc_results.json"
CAND_FILE = ROOT / "output_v11" / "candidate_pairs.tsv"
SR = ROOT / "6ab10eb3b23ba_student_resource" / "student_resource"
FRACS = (0.0, 0.3, 0.5)
P_FLOOR = 0.001
REF_OO_FULL = {"t03full_ce": 0.988497}     # 09_next_ideas.md: same stage 1 + full-universe one-owner (crit_gen/cg1)

# ---- run configuration (set in main) --------------------------------------------------------------------------------
OP, TAG, BAG = "t03full_ce", "t03full_ce", False
D = P / "op_t03full_ce"               # the op dir (read only)
RC = CACHE / "rc" / "op_t03full_ce"   # everything this module writes for the op
EXTRAS: list[str] = []
SEEDS = (0, 1)
ARM = "s0"
BASE_FILE = ROOT / "upload_queue" / "14_FC_B1" / "matching_results.tsv"
STAGE_DIR = ROOT / "upload_queue" / "18b_FC_RC_B1"
FORCE = False


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def say(*a):
    print(f"[{now()}]", *a, flush=True)


def rel(p) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(p)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------------
# log + results json (lock + atomic replace)
# ---------------------------------------------------------------------------------------------------------------------
class _Lock:
    def __init__(self, path: Path):
        self.lock = path.with_name(path.name + ".lock")

    def __enter__(self):
        t0 = time.time()
        while True:
            try:
                self.fd = os.open(str(self.lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                return self
            except (FileExistsError, PermissionError):
                if time.time() - t0 > 60:
                    try:
                        os.remove(str(self.lock))
                    except OSError:
                        pass
                    t0 = time.time()
                time.sleep(0.05)

    def __exit__(self, *a):
        os.close(self.fd)
        for _ in range(100):
            try:
                os.remove(str(self.lock))
                break
            except PermissionError:
                time.sleep(0.05)
        return False


def load_res() -> dict:
    with _Lock(RES):
        return json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {}


def res_set(path: list[str], value):
    with _Lock(RES):
        r = json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {}
        d = r.setdefault(TAG, {})
        for k in path[:-1]:
            d = d.setdefault(k, {})
        d[path[-1]] = value
        tmp = RES.with_name(RES.name + f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(r, indent=1, default=float), encoding="utf-8")
        os.replace(tmp, RES)


def res_get(path: list[str], default=None):
    d = load_res().get(TAG, {})
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def rss_gb() -> float:
    import psutil
    return psutil.Process().memory_info().rss / 1e9


class Run:
    """start | end | seconds | command :: what | OK/FAILED | numbers | out | peak RSS -> eda_outputs/10_rc.log.
    Same interface as baseline_v11's Run (nums, outs, t0), so it can stand in for it."""

    def __init__(self, what: str):
        self.what, self.nums, self.outs = what, {}, []

    def _sample(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, rss_gb())
            self._stop.wait(1.0)

    def __enter__(self):
        self.start, self.t0, self.peak = now(), time.time(), rss_gb()
        self._stop = threading.Event()
        threading.Thread(target=self._sample, daemon=True).start()
        if "src.baseline_v1" in sys.modules:
            V = sys.modules["src.baseline_v1"]
            V.MEM.start()
            V.MEM.reset()
        say("START", self.what)
        return self

    def __exit__(self, et, ev, tb):
        self._stop.set()
        self.peak = max(self.peak, rss_gb())
        status = "OK" if et is None else f"FAILED {et.__name__}: {str(ev)[:300]}"
        self.sec = time.time() - self.t0
        nums = "; ".join(f"{k}={v:.6f}" if isinstance(v, float) else f"{k}={v}" for k, v in self.nums.items())
        cmd = "python -m src.v1.rc_run " + " ".join(sys.argv[1:])
        line = (f"{self.start} | {now()} | {self.sec:.0f}s | {cmd} :: [{TAG}] {self.what} | {status} | {nums} | "
                f"out: {', '.join(self.outs) if self.outs else '-'} | peak_rss {self.peak:.1f}G\n")
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line)
        say("END", self.what, status, f"{self.sec:.0f}s", f"peak {self.peak:.1f}G")
        return False


# ---------------------------------------------------------------------------------------------------------------------
# op files
# ---------------------------------------------------------------------------------------------------------------------
def _v12f():
    """baseline_v12full with its log / json redirected into data_cache/rc (its own files untouched)."""
    import src.baseline_v12full as V12F
    V12F.LOG = LOG
    V12F.RES = RC / "v12full_results.json"
    V12F.V11RES = RC / "v12full_v11res.json"
    return V12F


def variant() -> str:
    assert OP.startswith("t03full_"), OP
    return OP[len("t03full_"):]


def base_features() -> list[str]:
    import lightgbm as lgb
    return lgb.Booster(model_file=str(D / "s2_model.txt")).feature_name()


def load_oof() -> pl.DataFrame:
    return pl.read_parquet(D / "oof.parquet", columns=[*K, "universe", "country", "p"])


def load_vp(cols=(*K, "y", "universe", "p")) -> pl.DataFrame:
    return pl.read_parquet(D / ("valpred_bag.parquet" if BAG else "valpred.parquet"), columns=list(cols))


def s2_val_path() -> Path:
    if not BAG:
        return D / "s2_val.parquet"
    path = RC / "s2_val_bag.parquet"
    if not path.exists():
        V12F = _v12f()
        V12F.configure(variant=variant())
        V12F.configure_extras(EXTRAS)
        with Run("stage-2 val rows from the bagged stage-1 p (baseline_v12full.s2_features_for(valpred_bag))") as r:
            f = V12F.s2_features_for(load_vp(tuple(pl.read_parquet_schema(D / "valpred_bag.parquet"))), "val")
            f.write_parquet(path)
            r.nums["rows"] = f.height
            r.outs.append(rel(path))
    return path


def base_s2pred() -> pl.DataFrame:
    return pl.read_parquet(D / ("s2pred_val_bag.parquet" if BAG else "s2pred_val.parquet"), columns=[*K, "y", "p2"])


def prod_taus() -> dict:
    if BAG:
        b = json.loads((OUT / "08_full_results.json").read_text())["ops"][OP]["bag"]
    else:
        b = json.loads((OUT / "08_full_v11res.json").read_text())["ops"][OP]["eval"]
    return {"US": tuple(b["tau_US"]), "India": tuple(b["tau_India"])}


def test_pred_dir() -> Path:
    return D / "bag" if BAG else D


def ftag(frac: float) -> str:
    return f"t{int(round(frac * 100)):02d}"


# ---------------------------------------------------------------------------------------------------------------------
# stage: feats
# ---------------------------------------------------------------------------------------------------------------------
def density(x: pl.DataFrame, by: str) -> pl.DataFrame:
    return x.group_by(by).agg(rows=pl.len(), n_oth=pl.col("rc_n_oth").cast(pl.Float64).mean(),
                              sh_noth0=(pl.col("rc_n_oth") == 0).mean(),
                              sh_mo05=(pl.col("rc_max_oth") >= 0.5).mean(),
                              n05_oth=pl.col("rc_n05_oth").cast(pl.Float64).mean()).sort(by)


def stage_feats():
    oof = load_oof()
    vp = load_vp()
    for seed in SEEDS:
        path = RC / f"rc_train_s{seed}.parquet"
        if path.exists() and not FORCE:
            say(f"rc train features seed {seed}: done already")
            continue
        with Run(f"rc features [train rows, seed {seed}]: claimant pool = training queries' OOF p thinned "
                 f"{RCF.TRAIN_THIN:.0%} (hash seed {RCF.TRAIN_SEEDS[seed]}) + val queries' full-model p") as r:
            pool = RCF.val_pool(oof.select(*K, "universe", "p"), vp, RCF.TRAIN_THIN, RCF.TRAIN_SEEDS[seed])
            rows = pl.read_parquet(D / "s2_train.parquet", columns=[*K, "universe", "p"])
            f = RCF.rc_features(rows, pool)
            assert f.height == rows.height and f["rc_max_oth"].null_count() == 0
            f.write_parquet(path)
            d = density(f.join(rows.select(*K, "universe"), on=K).with_columns(
                c=pl.when(pl.col("universe") == "IN").then(pl.lit("India")).otherwise(pl.lit("US"))), "c")
            for row in d.iter_rows(named=True):
                r.nums[f"{row['c']}_n_oth"] = row["n_oth"]
                r.nums[f"{row['c']}_sh_mo05"] = row["sh_mo05"]
            r.nums.update(rows=f.height, pool=pool.height)
            r.outs.append(rel(path))
            res_set(["feats", f"train_s{seed}"], dict(r.nums))
            del pool, rows, f
            gc.collect()
    rows = pl.read_parquet(s2_val_path(), columns=[*K, "universe", "country", "p"])
    for frac in FRACS:
        path = RC / f"rc_val_{ftag(frac)}.parquet"
        if path.exists() and not FORCE:
            say(f"rc val features {ftag(frac)}: done already")
            continue
        with Run(f"rc features [val rows, training claimants thinned {frac:.0%}, hash seed {RCF.EVAL_SEED}]") as r:
            pool = RCF.val_pool(oof.select(*K, "universe", "p"), vp, frac, RCF.EVAL_SEED)
            f = RCF.rc_features(rows, pool)
            assert f.height == rows.height and f["rc_max_oth"].null_count() == 0
            f.write_parquet(path)
            d = density(f.join(rows.select(*K, "country"), on=K), "country")
            for row in d.iter_rows(named=True):
                r.nums[f"{row['country']}_n_oth"] = row["n_oth"]
                r.nums[f"{row['country']}_sh_mo05"] = row["sh_mo05"]
            if frac == 0.0 and OP == "t03full_ce" and not BAG:
                ref = Path(os.environ.get("RC_REF_CDX", "")) / "rc_val.parquet"
                if ref.exists():      # proposer's features (cdx/d7a_rcfeat.py) at full density must be identical
                    j = f.join(pl.read_parquet(ref), on=K, how="full", coalesce=True, suffix="_ref")
                    r.nums["repro_rows_only_one"] = int(j["rc_gap"].is_null().sum() + j["rc_gap_ref"].is_null().sum())
                    r.nums["repro_cells_differ"] = sum(int((j[c].cast(pl.Float64) != j[f"{c}_ref"].cast(pl.Float64))
                                                           .fill_null(True).sum()) for c in RC_FEATS)
                    assert r.nums["repro_rows_only_one"] == 0 and r.nums["repro_cells_differ"] == 0, r.nums
            r.nums.update(rows=f.height, pool=pool.height)
            r.outs.append(rel(path))
            res_set(["feats", f"val_{ftag(frac)}"], dict(r.nums))
            del pool, f
            gc.collect()


def stage_testfeats():
    td = test_pred_dir()
    for ctry in ("US", "India"):
        path = RC / f"rc_test_{ctry}.parquet"
        if path.exists() and not FORCE:
            say(f"rc test features {ctry}: done already")
            continue
        with Run(f"rc features [test {ctry}]: claimant pool = ALL test S1 of {ctry} (full-model stage-1 p1 of "
                 f"{rel(td)})") as r:
            t = pl.read_parquet(td / f"pred_test_{ctry}.parquet", columns=[*K, "p1"]).select(
                *K, universe=pl.lit(ctry), p=pl.col("p1"))
            f = RCF.rc_features(t, t)
            assert f.height == t.height and f["rc_max_oth"].null_count() == 0 and int((f["rc_n_oth"] < 0).sum()) == 0
            f.write_parquet(path)
            s2rows = f.join(t.filter(pl.col("p") >= P_FLOOR).select(K), on=K, how="semi")
            d = density(s2rows.with_columns(c=pl.lit(ctry)), "c").row(0, named=True)
            r.nums.update(pairs=f.height, s1=t["s1_id"].n_unique(), s2_rows=s2rows.height, n_oth=d["n_oth"],
                          sh_mo05=d["sh_mo05"], sh_noth0=d["sh_noth0"])
            r.outs.append(rel(path))
            res_set(["feats", f"test_{ctry}"], dict(r.nums))


# ---------------------------------------------------------------------------------------------------------------------
# stage: train
# ---------------------------------------------------------------------------------------------------------------------
def s2pred_path(seed, frac) -> Path:
    return RC / f"s2rcpred_val_s{seed}_{ftag(frac)}.parquet"


def stage_train():
    import lightgbm as lgb
    import src.baseline_v1 as V
    V12F = _v12f()
    fb = base_features()
    feats = fb + RC_FEATS
    for seed in SEEDS:
        mpath = RC / f"s2rc_model_s{seed}.txt"
        if not mpath.exists() or FORCE:
            with Run(f"stage-2 train [seed {seed}]: baseline_v12full.train_s2_lowmem ({len(feats)} features = the op's "
                     f"{len(fb)} + {len(RC_FEATS)} rc; lr 0.04, early stop on 10% held-out training queries (seed "
                     f"{seed}), refit 1.1x, max 8000 rounds, {N_THREADS} threads) on ALL s2_train rows") as r:
                tr = pl.read_parquet(D / "s2_train.parquet", columns=list(dict.fromkeys([*K, "y"] + fb)))
                n0 = tr.height
                tr = tr.join(pl.read_parquet(RC / f"rc_train_s{seed}.parquet"), on=K, how="left",
                             maintain_order="left")
                assert tr.height == n0 and tr["rc_max_oth"].null_count() == 0
                t1 = time.time()
                m, best, hl = V12F.train_s2_lowmem(tr, feats, seed=seed, max_rounds=8000,
                                                   params={"learning_rate": 0.04, "num_threads": N_THREADS})
                tmp = mpath.with_name(mpath.name + ".tmp")
                m.save_model(str(tmp))
                os.replace(tmp, mpath)
                imp = pl.DataFrame({"feature": feats, "gain": m.feature_importance("gain")}).with_columns(
                    share=pl.col("gain") / pl.col("gain").sum()).sort("gain", descending=True)
                imp.write_csv(RC / f"importance_s{seed}.csv")
                rk = {f: i + 1 for i, f in enumerate(imp["feature"].to_list())}
                r.nums.update(rows=n0, best_iter=best, trees=m.num_trees(), holdout_logloss=hl,
                              train_s=round(time.time() - t1))
                for f in RC_FEATS:
                    r.nums[f"share_{f}"] = float(imp.filter(pl.col("feature") == f)["share"][0])
                    r.nums[f"rank_{f}"] = rk[f]
                r.outs += [rel(mpath), rel(RC / f"importance_s{seed}.csv")]
                res_set(["train", f"s{seed}"], dict(r.nums))
                del tr, m
                gc.collect()
        todo = [fr for fr in FRACS if FORCE or not s2pred_path(seed, fr).exists()]
        if not todo:
            continue
        with Run(f"stage-2 val predictions [seed {seed}] at claimant thinning {[f'{x:.0%}' for x in todo]}") as r:
            m = lgb.Booster(model_file=str(mpath))
            assert m.feature_name() == feats
            va = pl.read_parquet(s2_val_path(), columns=list(dict.fromkeys([*K, "y", "universe", "country", "sub",
                                                                             "p"] + fb)))
            for frac in todo:
                x = va.join(pl.read_parquet(RC / f"rc_val_{ftag(frac)}.parquet"), on=K, how="left",
                            maintain_order="left")
                assert x["rc_max_oth"].null_count() == 0
                p2 = V.predict_np(m, V.to_matrix(x, feats))
                x.select(*K, "y", "universe", "country", "sub", p1=pl.col("p")).with_columns(
                    p2=pl.Series(p2)).write_parquet(s2pred_path(seed, frac))
                r.outs.append(rel(s2pred_path(seed, frac)))
                del x
            del va


# ---------------------------------------------------------------------------------------------------------------------
# stage: eval + gates
# ---------------------------------------------------------------------------------------------------------------------
def arm_s2pred(arm: str, frac: float) -> pl.DataFrame:
    if arm.startswith("s"):
        return pl.read_parquet(s2pred_path(int(arm[1:]), frac), columns=[*K, "y", "p2"])
    xs = [pl.read_parquet(s2pred_path(s, frac), columns=[*K, "y", "p2"]) for s in SEEDS]
    out = xs[0].rename({"p2": "p2_0"})
    for i, x in enumerate(xs[1:], 1):
        out = out.join(x.select(*K, pl.col("p2").alias(f"p2_{i}")), on=K, how="inner", maintain_order="left")
    assert out.height == xs[0].height
    return out.select(*K, "y", p2=pl.mean_horizontal([f"p2_{i}" for i in range(len(xs))]))


def stage_eval():
    from src.split import truth_pairs
    import src.baseline_v0 as B0
    E = B0.eval_ents()
    truth = truth_pairs(E.select("s1_id")).select(K)
    pt = prod_taus()
    ev = RCF.Evaluator(E, truth, load_oof(), pt)
    vp = load_vp((*K, "y", "p"))
    out = {"prod_taus": {k: list(v) for k, v in pt.items()}, "fracs": list(FRACS), "eval_seed": RCF.EVAL_SEED,
           "train_thin": RCF.TRAIN_THIN, "train_seeds": {str(k): v for k, v in RCF.TRAIN_SEEDS.items()}}
    with Run("eval [base]: the op's own stage 2, production taus; no one-owner / one-owner vs all universe "
             "claimants at 0/30/50% thinning; held-out halves at 30%") as r:
        base = RCF.final_scores(vp, base_s2pred())
        b_no = ev.fixed(base, pt, None)
        tb = ev.tune(base)
        ref = json.loads((OUT / "08_full_v11res.json").read_text())["ops"].get(OP, {}).get("eval")
        if ref and not BAG:
            r.nums["repro_absdiff"] = abs(b_no["mix"] - ref["mix"])
            assert r.nums["repro_absdiff"] < 1e-9, (b_no["mix"], ref["mix"])
        r.nums["base_taus_retuned_equal_prod"] = {k: tuple(v) for k, v in tb.items()} == pt
        out["base_taus_retuned"] = {k: list(v) for k, v in tb.items()}
        b = {ftag(f): ev.fixed(base, pt, f) for f in FRACS}
        if OP in REF_OO_FULL and not BAG:
            r.nums["repro_oo_full_absdiff"] = abs(b["t00"]["mix"] - REF_OO_FULL[OP])
            assert r.nums["repro_oo_full_absdiff"] < 5e-7, b["t00"]
        bho = ev.heldout(base, 0.3)
        out["base"] = {"no_oo": b_no, **b, "heldout_t30": bho}
        r.nums.update(no_oo=b_no["mix"], **{f"oo_{k}": v["mix"] for k, v in b.items()}, heldout_t30=bho["mix"])
    arms = [f"s{s}" for s in SEEDS] + (["bag"] if len(SEEDS) > 1 else [])
    for arm in arms:
        with Run(f"eval [rc {arm}]: taus tuned in-sample at 30% thinning then fixed; one-owner at 0/30/50%; "
                 f"held-out halves at 30%") as r:
            X = {ftag(f): RCF.final_scores(vp, arm_s2pred(arm, f)) for f in FRACS}
            taus = ev.tune(X["t30"])
            a = {"taus": {k: list(v) for k, v in taus.items()}}
            for f in FRACS:
                t = ftag(f)
                a[t] = ev.fixed(X[t], taus, f)
                a[f"{t}_no_oo"] = ev.fixed(X[t], taus, None)
                a[f"d_{t}"] = RCF.delta(a[t], out["base"][t])
            a["heldout_t30"] = ev.heldout(X["t30"], 0.3)
            a["d_heldout_t30"] = RCF.delta(a["heldout_t30"], out["base"]["heldout_t30"])
            for k in ("dir_01to23", "dir_23to01"):
                a["d_heldout_t30"][k] = a["heldout_t30"][k] - out["base"]["heldout_t30"][k]
            ref_full = out["base"]["t00"]["mix"]
            a["d_t30_vs_base_oo_full"] = a["t30"]["mix"] - ref_full
            d30 = a["d_t30"]
            g = {
                "G1_t30_ge_0.0003": bool(min(d30["mix"], a["d_t30_vs_base_oo_full"]) >= 0.0003),
                "G2_t50_ge_0": bool(a["d_t50"]["mix"] >= 0.0),
                "G3_usa_usb_within_0.0001": bool(abs(d30["US_A"] - d30["US_B"]) <= 0.0001),
                "G5_heldout_ge_0.0002_both_dirs_pos": bool(a["d_heldout_t30"]["mix"] >= 0.0002 and
                                                          a["d_heldout_t30"]["dir_01to23"] > 0 and
                                                          a["d_heldout_t30"]["dir_23to01"] > 0),
            }
            a["gates"] = g
            out[arm] = a
            r.nums.update(tau_US=str(taus["US"]), tau_India=str(taus["India"]),
                          **{f"d_{ftag(f)}": a[f"d_{ftag(f)}"]["mix"] for f in FRACS},
                          d_t30_US=d30["US"], d_t30_India=d30["India"], d_t30_US_A=d30["US_A"],
                          d_t30_US_B=d30["US_B"], d_t30_vs_oo_full=a["d_t30_vs_base_oo_full"],
                          d_heldout=a["d_heldout_t30"]["mix"], d_ho_01to23=a["d_heldout_t30"]["dir_01to23"],
                          d_ho_23to01=a["d_heldout_t30"]["dir_23to01"], mix_t30=a["t30"]["mix"],
                          **{k.split("_")[0]: v for k, v in g.items()})
            del X
            gc.collect()
    seed_arms = [f"s{s}" for s in SEEDS]
    g4 = bool(all(all(out[s]["gates"].values()) for s in seed_arms) and
              (max(out[s]["d_t30"]["mix"] for s in seed_arms) - min(out[s]["d_t30"]["mix"] for s in seed_arms)) <= 0.0001)
    staged = ARM              # default: the first seed's single model (the plan's primary; the others replicate it)
    assert staged in out, (staged, list(out))
    passed = bool(g4 and all(out[staged]["gates"].values()))
    out["G4_seeds_agree"] = g4
    out["staged_arm"] = staged
    out["pass"] = passed
    res_set(["eval"], out)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{now()} | [{TAG}] gates: " + "; ".join(
            f"{arm}: " + ",".join(f"{k.split('_')[0]}={int(v)}" for k, v in out[arm]["gates"].items()) +
            f" d30={out[arm]['d_t30']['mix']:+.6f} d50={out[arm]['d_t50']['mix']:+.6f} "
            f"d0={out[arm]['d_t00']['mix']:+.6f} ho={out[arm]['d_heldout_t30']['mix']:+.6f}" for arm in arms) +
            f"; G4 seeds agree={int(g4)}; staged arm={staged}; PASS={int(passed)}\n")
    say("gates:", {arm: out[arm]["gates"] for arm in arms}, "G4", g4, "PASS", passed)


# ---------------------------------------------------------------------------------------------------------------------
# stage: test (one country per process)
# ---------------------------------------------------------------------------------------------------------------------
def test_dir() -> Path:
    return RC / "test"


def stage_test_one(ctry: str):
    import lightgbm as lgb
    import src.baseline_v1 as V
    import src.baseline_v11 as V11
    from src.v1 import stage2 as S2
    V12F = _v12f()
    V12F.USE_BAG = BAG
    V12F.configure(variant=variant())
    assert V12F.OP == OP and V12F.D == D, (V12F.OP, V12F.D)
    tdp = test_pred_dir()
    keys = pl.read_parquet(tdp / f"pred_test_{ctry}.parquet", columns=K)
    xps = []
    for i, ep in enumerate(EXTRAS):          # extras restricted to this country's test pairs (less RAM)
        xp = RC / f"extra{i}_test_{ctry}.parquet"
        if not xp.exists():
            ex = pl.read_parquet(ROOT / ep).join(keys, on=K, how="semi")
            assert ex.height == keys.height, (ep, ex.height, keys.height)
            ex.write_parquet(xp)
            del ex
        xps.append(str(xp))
    V12F.configure_extras(xps)
    V11.Run = Run
    fb = base_features()
    feats = fb + RC_FEATS
    m1s = [lgb.Booster(model_file=str(D / "s1_full.txt"))]
    if BAG:
        m1s += [lgb.Booster(model_file=str(D / f"s1_full_seed{s}.txt")) for s in V12F.bag_seeds() if s != 0]
    for m in m1s:
        assert m.feature_name() == list(V11.L2_FEATS), "stage-1 features differ"
    m1 = V12F._Bag(m1s) if BAG else m1s[0]
    assert list(V11.L3_FEATS) == fb, "stage-2 features differ"
    V11.L3_FEATS = feats
    m2_old = lgb.Booster(model_file=str(D / "s2_model.txt"))
    m2s = [lgb.Booster(model_file=str(RC / f"s2rc_model_s{s}.txt")) for s in SEEDS]
    for m in m2s:
        assert m.feature_name() == feats
    m2_new = V12F._Bag(m2s) if len(m2s) > 1 else m2s[0]
    rct = pl.read_parquet(RC / f"rc_test_{ctry}.parquet")
    stash, chk = [], {"rc_null": 0}
    orig = S2.s2_features

    def s2_features_rc(pairs, recs, *a, **kw):
        f = orig(pairs, recs, *a, **kw)
        f = f.join(rct, on=K, how="left", maintain_order="left")
        chk["rc_null"] += int(f["rc_max_oth"].null_count())
        Xo = V.to_matrix(f, fb)
        Xn = V.to_matrix(f, feats)
        stash.append(f.select(*K, p2_old=pl.Series(V.predict_np(m2_old, Xo)),
                              **{f"p2_s{s}": pl.Series(V.predict_np(m, Xn)) for s, m in zip(SEEDS, m2s)}))
        return f

    S2.s2_features = s2_features_rc
    pr = lgb.Booster(model_file=str(P / "pruner_full.txt"))
    V11._models = lambda op: (pr, m1, m2_new)
    op_rc = f"{TAG}_rc"
    V11.OPS[op_rc] = V12F.THR
    V12F._OPDIRS[op_rc] = test_dir()
    test_dir().mkdir(parents=True, exist_ok=True)
    out = test_dir() / f"pred_test_{ctry}.parquet"
    if out.exists():
        out.unlink()
    V11.stage_predict_test(op_rc, "cached", [ctry])
    S2.s2_features = orig
    pl.concat(stash).write_parquet(test_dir() / f"p2seeds_test_{ctry}.parquet")
    test_checks(ctry, chk["rc_null"])


def test_checks(ctry: str, rc_null_inpath: int | None = None):
    """Checks of a finished test run, recomputed from the saved files (stage `testcheck` re-runs them alone)."""
    out = test_dir() / f"pred_test_{ctry}.parquet"
    with Run(f"test [{ctry}] checks: kept pairs + p1 == the op's saved test predictions; the op's stage 2 on the "
             f"recomputed rows == its saved p2; every stage-2 row has rc features; written p2 == mean of seed p2") as r:
        new = pl.read_parquet(out, columns=[*K, "p1", "p2", "p"])
        old = pl.read_parquet(test_pred_dir() / f"pred_test_{ctry}.parquet", columns=[*K, "p1", "p2", "p"])
        j = new.join(old, on=K, how="full", coalesce=True, suffix="_old")
        st = pl.read_parquet(test_dir() / f"p2seeds_test_{ctry}.parquet")
        old2 = old.filter(pl.col("p2").is_not_null()).select(*K, "p2")         # the op's stage-2 rows
        js = st.join(old2, on=K, how="full", coalesce=True)
        jb = st.join(new.filter(pl.col("p2").is_not_null()).select(*K, "p2"), on=K, how="full",
                     coalesce=True).with_columns(
            m=pl.mean_horizontal([f"p2_s{s}" for s in SEEDS]))
        rcj = st.select(K).join(pl.read_parquet(RC / f"rc_test_{ctry}.parquet"), on=K, how="left")
        r.nums.update(pairs=new.height, pairs_old=old.height, only_new=int(j["p1_old"].is_null().sum()),
                      only_old=int(j["p1"].is_null().sum()), p1_maxabs=float((j["p1"] - j["p1_old"]).abs().max()),
                      s2_rows=st.height, s2_rows_old=old2.height, s2_rows_new=int(new["p2"].is_not_null().sum()),
                      p2_old_repro_maxabs=float((js["p2_old"] - js["p2"]).abs().max()),
                      p2_old_repro_nulls=int(js["p2_old"].null_count() + js["p2"].null_count()),
                      written_vs_seed_mean_maxabs=float((jb["p2"] - jb["m"]).abs().max()),
                      written_vs_seed_mean_nulls=int(jb["p2"].null_count() + jb["m"].null_count()),
                      rc_null=int(rcj["rc_max_oth"].null_count()), rc_null_inpath=rc_null_inpath,
                      corr_p_new_old=float(np.corrcoef(j["p"].to_numpy(), j["p_old"].to_numpy())[0, 1]))
        r.outs += [rel(out), rel(test_dir() / f"p2seeds_test_{ctry}.parquet")]
        ok = (r.nums["only_new"] == 0 and r.nums["only_old"] == 0 and r.nums["p1_maxabs"] == 0.0
              and r.nums["s2_rows"] == r.nums["s2_rows_old"] == r.nums["s2_rows_new"]
              and r.nums["p2_old_repro_nulls"] == 0 and r.nums["p2_old_repro_maxabs"] < 1e-9
              and r.nums["rc_null"] == 0 and (rc_null_inpath in (None, 0))
              and r.nums["written_vs_seed_mean_nulls"] == 0 and r.nums["written_vs_seed_mean_maxabs"] < 1e-12)
        res_set(["test", ctry], dict(r.nums, checks_ok=bool(ok)))
        assert ok, r.nums


def arm_test_scores(arm: str, ctry: str) -> Path:
    """Final test scores of an eval arm: the written p (= mean of the seed models' p2) for 'bag' / a single seed;
    else stage-2 p2 of that seed model where rescored, stage-1 p1 * 1e-3 elsewhere (= score_kept's rule)."""
    if arm == "bag" or len(SEEDS) == 1:
        return test_dir() / f"pred_test_{ctry}.parquet"
    path = test_dir() / f"scores_{arm}_{ctry}.parquet"
    pt = pl.read_parquet(test_dir() / f"pred_test_{ctry}.parquet", columns=[*K, "p1", "p2"])
    ps = pl.read_parquet(test_dir() / f"p2seeds_test_{ctry}.parquet", columns=[*K, f"p2_{arm}"])
    x = pt.join(ps, on=K, how="left", maintain_order="left")
    assert x.height == pt.height and bool((x["p2"].is_null() == x[f"p2_{arm}"].is_null()).all())
    x.select(*K, p=pl.when(pl.col(f"p2_{arm}").is_not_null()).then(pl.col(f"p2_{arm}"))
             .otherwise(pl.col("p1") * 1e-3)).write_parquet(path)
    return path


def stage_testcheck():
    for ctry in ("US", "India"):
        if (test_dir() / f"p2seeds_test_{ctry}.parquet").exists():
            test_checks(ctry)


def stage_test():
    for ctry in ("US", "India"):
        if (test_dir() / f"pred_test_{ctry}.parquet").exists() and res_get(["test", ctry, "checks_ok"]) and \
                not FORCE:
            say(f"test {ctry}: done already")
            continue
        cmd = [sys.executable, "-m", "src.v1.rc_run", *base_argv(), "--stages", "test_one", "--country", ctry]
        say("run", " ".join(cmd))
        p = subprocess.run(cmd, cwd=str(ROOT), env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        assert p.returncode == 0, f"test {ctry} failed"


# ---------------------------------------------------------------------------------------------------------------------
# stage: build
# ---------------------------------------------------------------------------------------------------------------------
def read_tsv_pairs(path: Path, col: str) -> pl.DataFrame:
    df = pl.read_csv(path, separator="\t", quote_char=None, infer_schema=False)
    assert df.columns == ["source1_entity_id", col], df.columns
    return (df.with_columns(pl.col(col).fill_null("").str.split(",")).explode(col).filter(pl.col(col) != "")
            .select(s1_id="source1_entity_id", rec_id=col))


def _read_lines(path: Path) -> list[str]:
    with open(path, encoding="utf-8", newline="") as f:
        data = f.read()
    assert "\r" not in data and data.endswith("\n")
    return data.split("\n")[:-1]


def profile(lines: list[str], ctry_of: dict, ctry: str) -> dict:
    rows = [x for x in lines if ctry_of[x.partition("\t")[0]] == ctry]
    n = len(rows)
    npair = sum(len(x.partition("\t")[2].split(",")) for x in rows if x.partition("\t")[2])
    return dict(s1=n, pairs=npair, preds_per_s1=npair / n, share_empty=sum(1 for x in rows if not x.partition("\t")[2]) / n)


def stage_build():
    import src.france.make_variant as MV
    ev = res_get(["eval"])
    assert ev is not None, "run --stages eval first"
    arm = ev["staged_arm"]
    pol = {c: tuple(ev[arm]["taus"][c]) for c in ("US", "India")}
    bdir = RC / "build"
    base = BASE_FILE
    for ctry, sub in (("US", "US"), ("India", "IN")):
        od = bdir / f"step_{sub}"
        t = pol[ctry]
        with Run(f"build: make_variant --country {ctry} tau {t} --one-owner on top of {rel(base)} -> {rel(od)}") as r:
            cmd = [sys.executable, "-m", "src.france.make_variant", "--base", str(base), "--out-dir", str(od),
                   "--country", ctry, "--scores", str(arm_test_scores(arm, ctry)), "--score-col", "p",
                   "--tau1", str(t[0]), "--tau2", str(t[1]), "--one-owner", "--candidates", str(CAND_FILE),
                   "--label", f"{STAGE_DIR.name} = {BASE_FILE.parent.name} with {ctry} rescored by {TAG} + "
                              f"record-competition stage-2 features ({arm})"]
            p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(ROOT),
                               env=dict(os.environ, PYTHONIOENCODING="utf-8"))
            say(p.stdout[-2000:], p.stderr[-2000:])
            assert p.returncode == 0, f"make_variant failed for {ctry}"
            m = json.loads((od / "manifest.json").read_text(encoding="utf-8"))
            r.nums.update(rows_changed=m["diff_vs_base"]["country_rows_changed"],
                          pairs_removed=m["diff_vs_base"]["pairs_removed"], pairs_added=m["diff_vs_base"]["pairs_added"],
                          removed_by_one_owner=m.get("removed_by_one_owner"),
                          preds_per_s1=m["country_profile"]["preds_per_s1"],
                          share_empty=m["country_profile"]["share_empty"], validator=m["validator"])
            res_set(["build", "make_variant", ctry], dict(r.nums))
            base = od / "matching_results.tsv"
            r.outs.append(rel(base))
    final = base
    with Run(f"build: final checks (rows/order, France rows byte-identical to {rel(BASE_FILE)}, US/India rows = "
             f"recomputed two-tau + one-owner, subset of candidate_pairs.tsv, official validator, test profile vs the "
             f"base file) + stage {rel(STAGE_DIR)} iff every gate passed") as r:
        s1 = pl.read_parquet(CACHE / "test_s1.parquet", columns=["entity_id", "country", "row_idx"]).sort("row_idx")
        ctry_of = dict(zip(s1["entity_id"].to_list(), s1["country"].to_list()))
        exp = {}
        for ctry in ("US", "India"):
            sc = pl.read_parquet(arm_test_scores(arm, ctry), columns=[*K, "p"]).rename({"p": "score"})
            pred = MV.one_owner(MV.two_tau(sc, *pol[ctry]), sc)
            g = pred.group_by("s1_id").agg(pl.col("rec_id").sort().str.join(","))
            exp.update(dict(zip(g["s1_id"].to_list(), g["rec_id"].to_list())))
        new, bl = _read_lines(final), _read_lines(BASE_FILE)
        assert len(new) == len(bl) and new[0] == bl[0]
        ids = [x.partition("\t")[0] for x in new[1:]]
        assert ids == [x.partition("\t")[0] for x in bl[1:]] == s1["entity_id"].to_list()
        fr_same = all(n == b for n, b in zip(new[1:], bl[1:]) if ctry_of[n.partition("\t")[0]] == "France")
        usin_ok = all(n == f"{sid}\t{exp.get(sid, '')}" for n in new[1:] for sid in (n.partition("\t")[0],)
                      if ctry_of[sid] in ("US", "India"))
        other = [n for n in new[1:] if ctry_of[n.partition("\t")[0]] not in ("US", "India", "France")]
        pairs = [(sid, rid) for n in new[1:] for sid, _, rest in (n.partition("\t"),) if rest for rid in rest.split(",")]
        pdf = pl.DataFrame(pairs, schema=["s1_id", "rec_id"], orient="row")
        bpairs = [(sid, rid) for n in bl[1:] for sid, _, rest in (n.partition("\t"),) if rest for rid in rest.split(",")]
        bdf = pl.DataFrame(bpairs, schema=["s1_id", "rec_id"], orient="row")
        cand = read_tsv_pairs(CAND_FILE, "candidate_entity_ids")
        outside = pdf.join(cand, on=K, how="anti").height
        vcmd = [sys.executable, str(SR / "utils" / "validate_submission.py"), "--matching", str(final), "--candidate",
                str(CAND_FILE), "--test-dir", str(SR / "dataset" / "test"), "--check-ids"]
        vp = subprocess.run(vcmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                            cwd=str(final.parent), env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        vtxt = (vp.stdout + "\n" + vp.stderr).strip()
        verdict = "PASS" if (vp.returncode == 0 and "PASS" in vtxt) else "FAIL"
        (final.parent / "validator_full.out").write_text(vtxt, encoding="utf-8")
        prof = {}
        for c in ("US", "India"):
            a, b = profile(new[1:], ctry_of, c), profile(bl[1:], ctry_of, c)
            pa = pdf.filter(pl.col("s1_id").is_in([k for k, v in ctry_of.items() if v == c]))
            pb = bdf.filter(pl.col("s1_id").is_in([k for k, v in ctry_of.items() if v == c]))
            inter = pa.join(pb, on=K, how="semi").height
            prof[c] = dict(new=a, base=b, d_preds_per_s1=a["preds_per_s1"] - b["preds_per_s1"],
                           d_share_empty=a["share_empty"] - b["share_empty"], pairs_common=inter,
                           pairs_only_new=pa.height - inter, pairs_only_base=pb.height - inter,
                           jaccard=inter / (pa.height + pb.height - inter),
                           rows_changed=sum(n != o for n, o in zip(new[1:], bl[1:]) if ctry_of[n.partition("\t")[0]] == c))
            r.nums.update({f"{c}_preds_per_s1": a["preds_per_s1"], f"{c}_d_preds_per_s1": prof[c]["d_preds_per_s1"],
                           f"{c}_share_empty": a["share_empty"], f"{c}_d_share_empty": prof[c]["d_share_empty"],
                           f"{c}_jaccard": prof[c]["jaccard"], f"{c}_rows_changed": prof[c]["rows_changed"]})
        # val profile deltas of the same arm vs the base at 30% (predictions per S1 / empty share) for comparison
        prof_ok = all(abs(prof[c]["d_preds_per_s1"]) <= 0.02 * prof[c]["base"]["preds_per_s1"] and
                      abs(prof[c]["d_share_empty"]) <= 0.02 for c in ("US", "India"))
        sha = sha256(final)
        r.nums.update(france_rows_byte_identical=fr_same, usin_rows_as_recomputed=usin_ok, rows_other=len(other),
                      pred_pairs=pdf.height, pred_pairs_base=bdf.height, dup_pairs=pdf.height - pdf.unique().height,
                      pairs_outside_candidates=outside, validator=verdict, profile_ok=prof_ok, sha256=sha)
        checks_ok = bool(fr_same and usin_ok and not other and outside == 0 and r.nums["dup_pairs"] == 0 and
                         verdict == "PASS")
        assert checks_ok, r.nums
        staged = bool(ev["pass"] and prof_ok)
        r.nums["staged"] = staged
        info = dict(r.nums, policy={k: list(v) for k, v in pol.items()}, arm=arm, path=rel(final),
                    base=rel(BASE_FILE), base_sha256=sha256(BASE_FILE), profile=prof, validator_tail=vtxt[-600:])
        if staged:
            if STAGE_DIR.exists() and (STAGE_DIR / "matching_results.tsv").exists() and \
                    sha256(STAGE_DIR / "matching_results.tsv") != sha and not FORCE:
                raise FileExistsError(f"{STAGE_DIR} holds a different file; not overwritten (--force)")
            STAGE_DIR.mkdir(parents=True, exist_ok=True)
            dst = STAGE_DIR / "matching_results.tsv"
            shutil.copyfile(final, dst)
            assert sha256(dst) == sha
            (STAGE_DIR / "README.txt").write_text(readme(ev, info), encoding="utf-8")
            r.outs += [rel(dst), rel(STAGE_DIR / "README.txt")]
            info["staged_path"] = rel(dst)
        res_set(["build", "final"], info)


def readme(ev: dict, info: dict) -> str:
    arm = ev["staged_arm"]
    a, b = ev[arm], ev["base"]
    L = [f"{STAGE_DIR.name}: {BASE_FILE.parent.name} with US + India re-decided by op {TAG} + record-competition (rc) "
         f"stage-2 features (robust version, eda_outputs/09_next_ideas.md item #3 / U2).",
         f"France rows byte-identical to {rel(BASE_FILE)} (sha256 {info['base_sha256']}).",
         f"matching_results.tsv sha256 {info['sha256']}; official validator {info['validator']}; every match inside "
         f"output_v11/candidate_pairs.tsv ({info['pairs_outside_candidates']} outside).",
         "",
         f"Model: stage 2 = the op's stage-2 recipe (baseline_v12full.train_s2_lowmem) on all s2_train rows with the "
         f"op's features + {', '.join(RC_FEATS)}; training-row rc features from a 30%-thinned claimant pool; staged "
         f"arm = {arm} ({'mean of the seed models' if arm == 'bag' else 'single stage-2 model, seed ' + arm[1:]}; "
         f"the other seed replicates it).",
         f"Thresholds (tuned on val at 30% thinning, in-sample): US {a['taus']['US']}, India {a['taus']['India']}; "
         f"then one-owner over all test S1 of the country (make_variant --one-owner).",
         "",
         "Val (fold 0, mix = 0.45 US + 0.55 India, exact scorer; base = same stage 1 + the op's stage 2 + production "
         "taus; both arms with one-owner vs all universe claimants at the same thinning):"]
    for t in ("t00", "t30", "t50"):
        L.append(f"  thinning {int(t[1:])}%: base {b[t]['mix']:.6f}  rc {a[t]['mix']:.6f}  delta {a['d_' + t]['mix']:+.6f}"
                 f"  (US {a['d_' + t]['US']:+.6f}, India {a['d_' + t]['India']:+.6f}, US_A {a['d_' + t]['US_A']:+.6f},"
                 f" US_B {a['d_' + t]['US_B']:+.6f})")
    L.append(f"  held-out halves at 30%: base {b['heldout_t30']['mix']:.6f}  rc {a['heldout_t30']['mix']:.6f}  delta "
             f"{a['d_heldout_t30']['mix']:+.6f} (01->23 {a['d_heldout_t30']['dir_01to23']:+.6f}, 23->01 "
             f"{a['d_heldout_t30']['dir_23to01']:+.6f})")
    L.append(f"  rc at 30% vs base + full-universe one-owner at 0%: {a['d_t30_vs_base_oo_full']:+.6f}")
    for s in [x for x in ev if (x.startswith("s") and x[1:].isdigit()) or x == "bag"]:
        L.append(f"  arm {s}: d30 {ev[s]['d_t30']['mix']:+.6f} (US_A {ev[s]['d_t30']['US_A']:+.6f}, US_B "
                 f"{ev[s]['d_t30']['US_B']:+.6f}), d50 {ev[s]['d_t50']['mix']:+.6f}, held-out "
                 f"{ev[s]['d_heldout_t30']['mix']:+.6f}; gates " +
                 ", ".join(f"{k.split('_')[0]} {'PASS' if v else 'FAIL'}" for k, v in ev[s]["gates"].items()))
    L += ["", "Gates (all must pass to stage this file):"]
    for k, v in a["gates"].items():
        L.append(f"  {k}: {'PASS' if v else 'FAIL'}")
    L.append(f"  G4_seeds_agree (both seeds pass G1-G3,G5; |d30 seed0 - d30 seed1| <= 0.0001): "
             f"{'PASS' if ev['G4_seeds_agree'] else 'FAIL'}")
    L += ["", "Test profile vs the base file:"]
    for c in ("US", "India"):
        p = info["profile"][c]
        L.append(f"  {c}: preds/S1 {p['new']['preds_per_s1']:.4f} (base {p['base']['preds_per_s1']:.4f}), empty share "
                 f"{p['new']['share_empty']:.4f} (base {p['base']['share_empty']:.4f}), rows changed {p['rows_changed']},"
                 f" pairs +{p['pairs_only_new']} / -{p['pairs_only_base']}, Jaccard {p['jaccard']:.5f}")
    L += ["", "Rebuild: python -m src.v1.rc_run " + " ".join(base_argv()) + " --stages all",
          "Report: eda_outputs/10_rc.md; log eda_outputs/10_rc.log; numbers eda_outputs/10_rc_results.json.", ""]
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------------------------------
STAGES = {"feats": stage_feats, "train": stage_train, "eval": stage_eval, "testfeats": stage_testfeats,
          "test": stage_test, "build": stage_build}
EXTRA_STAGES = {"testcheck": stage_testcheck}
ARGS = None


def base_argv() -> list[str]:
    a = ["--op", OP]
    if EXTRAS:
        a += ["--extra", ",".join(EXTRAS)]
    if BAG:
        a.append("--bag")
    a += ["--seeds", ",".join(str(s) for s in SEEDS), "--arm", ARM, "--base-file", rel(BASE_FILE),
          "--stage-dir", rel(STAGE_DIR)]
    return a


def main():
    global OP, TAG, BAG, D, RC, EXTRAS, SEEDS, BASE_FILE, STAGE_DIR, FORCE, ARM
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", default="t03full_ce")
    ap.add_argument("--extra", default="")
    ap.add_argument("--bag", action="store_true")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--arm", default="", help="eval arm to stage: s<seed> (default: the first seed) or bag")
    ap.add_argument("--base-file", default="upload_queue/14_FC_B1/matching_results.tsv")
    ap.add_argument("--stage-dir", default="upload_queue/18b_FC_RC_B1")
    ap.add_argument("--stages", default="all")
    ap.add_argument("--country", default="US")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    OP, BAG, FORCE = a.op, a.bag, a.force
    TAG = OP + ("_bag" if BAG else "")
    D = P / f"op_{OP}"
    RC = CACHE / "rc" / f"op_{TAG}"
    RC.mkdir(parents=True, exist_ok=True)
    EXTRAS = [x for x in a.extra.split(",") if x]
    SEEDS = tuple(int(s) for s in a.seeds.split(","))
    ARM = a.arm or f"s{SEEDS[0]}"
    BASE_FILE, STAGE_DIR = ROOT / a.base_file, ROOT / a.stage_dir
    assert D.exists(), D
    stages = list(STAGES) if a.stages == "all" else a.stages.split(",")
    for st in stages:
        if st == "test_one":
            stage_test_one(a.country)
        else:
            {**STAGES, **EXTRA_STAGES}[st]()


if __name__ == "__main__":
    main()
