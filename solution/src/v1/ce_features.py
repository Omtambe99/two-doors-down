"""v1.2 cross-encoder feature (`ce`): a fine-tuned multilingual MiniLM cross-encoder over the RAW strings of every kept
v1.1 (op t03) candidate pair, cross-fitted, then used as a matcher feature (src/baseline_v12.py).

Input of a pair = (S1 text, record text), text = business_name + " | " + business_address (raw, address may be "").
Model = sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (cached in HF_HOME, offline) as
AutoModelForSequenceClassification(num_labels=1), BCE on the logit, bf16 autocast, max_length 128 (pair p99 = 104
tokens), smart batching (length-bucketed), AdamW lr 2e-5, linear warmup 5% / decay, 1 epoch.  Output = logit `ce`.

Protocol: train rows = data_cache/v1/p/op_t03/oof.parquet (folds 1-4, kept by the OOF pruner).  Model k (k = 1..4) is
trained on the rows with fold != k and scores fold k (out-of-fold `ce`); the FULL model (all of folds 1-4) scores val
fold 0 (valpred.parquet) and test (pred_test_*.parquet).  Early stop = best checkpoint on a 3% held-out slice of the
TRAINING queries (never fold 0).  No country, id or identity input.

  python -m src.v1.ce_features --stage smoke              # 100K train / 100K val pairs: throughput + AUC/log-loss
  python -m src.v1.ce_features --stage folds [--frac 1.0]  # 4 fold models -> data_cache/ce/ce_oof.parquet
  python -m src.v1.ce_features --stage full  [--epochs 1]  # full model -> ce_val.parquet, ce_test_{US,India,France}.parquet
  python -m src.v1.ce_features --stage blend               # evaluation step 1: logistic blend on val halves
Log: eda_outputs/08_ce.log.  Numbers: eda_outputs/08_ce_results.json.  Models + scores: data_cache/ce/.
Threads: CE_THREADS (default 8; the GPU is used freely).
"""
from __future__ import annotations

import os

N_THREADS = int(os.environ.get("CE_THREADS", "8"))
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "POLARS_MAX_THREADS", "RAYON_NUM_THREADS", "V11_THREADS",
           "V1B_THREADS", "V1_THREADS", "S2_THREADS", "BV0_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = str(N_THREADS)
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(
    __file__)))), "work", "hf_cache"))   # package: <root>/work/hf_cache (was C:\hf_cache); see docs/TRAINING.md
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "true"
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import queue  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CACHE = ROOT / "data_cache"
OUT = ROOT / "eda_outputs"
OP = CACHE / "v1" / "p" / "op_t03"
CE = CACHE / "ce"
CE.mkdir(parents=True, exist_ok=True)
LOG = OUT / "08_ce.log"
RES = OUT / "08_ce_results.json"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MAX_LEN = 128
BATCH_TRAIN = 128
BATCH_INFER = 512
LR = 2e-5
WARMUP = 0.05
WEIGHT_DECAY = 0.01
HOLDOUT = 0.03          # held-out slice of the TRAINING queries for the early-stop / best-checkpoint choice
EVAL_EVERY = 0.1        # fraction of an epoch between held-out evaluations
PATIENCE = 3            # evaluations without improvement before stopping
SEED = 0
CHUNK_INFER = 400_000   # pairs tokenized per inference chunk (background thread)
TEST_COUNTRIES = ("US", "India", "France")


# ---------------------------------------------------------------------------------------------------------------------
# logging (one line per run) + results json
# ---------------------------------------------------------------------------------------------------------------------
def now() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def rss_gb() -> float:
    import psutil
    return psutil.Process().memory_info().rss / 1e9


def say(*a):
    print(f"[{now()} rss={rss_gb():.1f}G]", *a, flush=True)


def load_res() -> dict:
    return json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {}


def res_set(path: list[str], value):
    r = load_res()
    d = r
    for k in path[:-1]:
        d = d.setdefault(k, {})
    d[path[-1]] = value
    RES.write_text(json.dumps(r, indent=1, default=float), encoding="utf-8")


def rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(p)


class Run:
    """with Run('command / what') as r: ...; r.nums[k] = v; r.outs.append(path) -> one line in eda_outputs/08_ce.log."""

    def __init__(self, what: str):
        self.what, self.nums, self.outs = what, {}, []

    def __enter__(self):
        self.start, self.t0 = now(), time.time()
        say("START", self.what)
        return self

    def __exit__(self, et, ev, tb):
        status = "OK" if et is None else f"FAILED {et.__name__}: {str(ev)[:300]}"
        self.sec = time.time() - self.t0
        nums = "; ".join(f"{k}={v:.5f}" if isinstance(v, float) else f"{k}={v}" for k, v in self.nums.items())
        line = (f"{self.start} | {now()} | {self.sec:.0f}s | {self.what} | {status} | {nums} | "
                f"out: {', '.join(self.outs) if self.outs else '-'}\n")
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line)
        say("END", self.what, status, f"{self.sec:.0f}s")
        r = load_res()
        r.setdefault("timings", {})[self.what[:120]] = dict(sec=round(self.sec, 1), status=status)
        RES.write_text(json.dumps(r, indent=1, default=float), encoding="utf-8")
        return False


# ---------------------------------------------------------------------------------------------------------------------
# text
# ---------------------------------------------------------------------------------------------------------------------
def _txt() -> pl.Expr:
    return (pl.col("business_name").fill_null("") + pl.lit(" | ") + pl.col("business_address").fill_null("")).alias("t")


def text_frames(split: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(s1_id, a) and (rec_id, b): raw name | address of every S1 and every S2/S3 record of the split."""
    cols = ["entity_id", "business_name", "business_address"]
    s1 = pl.read_parquet(CACHE / f"{split}_s1.parquet", columns=cols).select(pl.col("entity_id").alias("s1_id"),
                                                                            _txt().alias("a"))
    pool = pl.concat([pl.read_parquet(CACHE / f"{split}_s{s}.parquet", columns=cols) for s in (2, 3)]).select(
        pl.col("entity_id").alias("rec_id"), _txt().alias("b"))
    return s1, pool


def attach_text(pairs: pl.DataFrame, split: str, frames=None) -> pl.DataFrame:
    s1, pool = frames or text_frames(split)
    out = (pairs.join(s1, on="s1_id", how="left", maintain_order="left")
           .join(pool, on="rec_id", how="left", maintain_order="left"))
    assert out["a"].null_count() == 0 and out["b"].null_count() == 0, "pair without text"
    assert out.height == pairs.height
    return out


# ---------------------------------------------------------------------------------------------------------------------
# tokenization: flat int32 ids + offsets (no Python lists kept)
# ---------------------------------------------------------------------------------------------------------------------
def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_NAME)


def tokenize(tok, a: list[str], b: list[str], chunk: int = 50_000) -> tuple[np.ndarray, np.ndarray]:
    flats, lens = [], []
    for i in range(0, len(a), chunk):
        enc = tok(a[i:i + chunk], b[i:i + chunk], truncation=True, max_length=MAX_LEN, padding=False,
                  return_attention_mask=False, return_token_type_ids=False)["input_ids"]
        lens.append(np.fromiter((len(x) for x in enc), np.int32, len(enc)))
        flats.append(np.fromiter((t for x in enc for t in x), np.int32, int(lens[-1].sum())))
        del enc
    lens = np.concatenate(lens) if lens else np.zeros(0, np.int32)
    flat = np.concatenate(flats) if flats else np.zeros(0, np.int32)
    offs = np.zeros(len(lens) + 1, np.int64)
    np.cumsum(lens, out=offs[1:])
    return flat, offs


def pad_batch(flat: np.ndarray, offs: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lens = offs[idx + 1] - offs[idx]
    L = int(lens.max())
    ids = np.zeros((len(idx), L), np.int64)   # pad id = 0 for this tokenizer
    for i, (j, n) in enumerate(zip(idx, lens)):
        ids[i, :n] = flat[offs[j]:offs[j] + n]
    mask = (np.arange(L)[None, :] < lens[:, None]).astype(np.int64)
    return ids, mask


def smart_batches(lens: np.ndarray, batch: int, rng: np.random.Generator, mega: int = 50) -> list[np.ndarray]:
    """Random order, then inside mega-batches of `mega` batches sort by length; batch order shuffled again."""
    perm = rng.permutation(len(lens))
    out = []
    m = batch * mega
    for i in range(0, len(perm), m):
        blk = perm[i:i + m]
        blk = blk[np.argsort(lens[blk], kind="stable")]
        out += [blk[j:j + batch] for j in range(0, len(blk), batch)]
    order = rng.permutation(len(out))
    return [out[k] for k in order]


# ---------------------------------------------------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------------------------------------------------
def load_model(path: str | Path | None = None):
    from transformers import AutoModelForSequenceClassification
    src = str(path) if path is not None else MODEL_NAME
    m = AutoModelForSequenceClassification.from_pretrained(src, num_labels=1)
    return m.to("cuda")


def gpu_mem() -> dict:
    import torch
    return dict(gpu_alloc_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                gpu_reserved_peak_gb=round(torch.cuda.max_memory_reserved() / 1e9, 2))


def _prefetch(gen, n=6):
    """Run a generator in a background thread; yields its items in order."""
    q: queue.Queue = queue.Queue(maxsize=n)
    END = object()

    def work():
        try:
            for x in gen:
                q.put(x)
        except BaseException as e:  # noqa: BLE001
            q.put(e)
        q.put(END)

    th = threading.Thread(target=work, daemon=True)
    th.start()
    while True:
        x = q.get()
        if x is END:
            break
        if isinstance(x, BaseException):
            raise x
        yield x


def predict_packed(model, flat: np.ndarray, offs: np.ndarray, batch: int = BATCH_INFER) -> np.ndarray:
    """Logits (float32) for every packed sequence, sorted-by-length batches, original order restored."""
    import torch
    n = len(offs) - 1
    if n == 0:
        return np.zeros(0, np.float32)
    lens = offs[1:] - offs[:-1]
    order = np.argsort(lens, kind="stable")
    out = np.empty(n, np.float32)

    def gen():
        for i in range(0, n, batch):
            idx = order[i:i + batch]
            ids, mask = pad_batch(flat, offs, idx)
            yield idx, torch.from_numpy(ids).pin_memory(), torch.from_numpy(mask).pin_memory()

    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for idx, ids, mask in _prefetch(gen()):
            lg = model(input_ids=ids.to("cuda", non_blocking=True),
                       attention_mask=mask.to("cuda", non_blocking=True)).logits.squeeze(-1)
            out[idx] = lg.float().cpu().numpy()
    return out


def score_pairs(model, tok, a: list[str], b: list[str], batch: int = BATCH_INFER, chunk: int = CHUNK_INFER,
                tag: str = "") -> tuple[np.ndarray, dict]:
    """ce logits for the pairs (a[i], b[i]) in input order; tokenization of the next chunk overlaps the GPU."""
    n = len(a)
    out = np.empty(n, np.float32)
    t0 = time.time()

    def gen():
        for i in range(0, n, chunk):
            yield i, tokenize(tok, a[i:i + chunk], b[i:i + chunk])

    for i, (flat, offs) in _prefetch(gen(), n=2):
        out[i:i + len(offs) - 1] = predict_packed(model, flat, offs, batch)
        say(f"  {tag} scored {min(i + chunk, n):,}/{n:,} ({(min(i + chunk, n)) / (time.time() - t0):.0f} pairs/s)")
    sec = time.time() - t0
    return out, dict(pairs=n, sec=round(sec, 1), pairs_per_s=round(n / max(sec, 1e-9)))


def evaluate(model, flat, offs, y: np.ndarray, batch: int = BATCH_INFER) -> dict:
    from sklearn.metrics import log_loss, roc_auc_score
    lg = predict_packed(model, flat, offs, batch)
    p = 1 / (1 + np.exp(-lg.astype(np.float64)))
    return dict(logloss=float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7))), auc=float(roc_auc_score(y, lg)))


def _subset(flat, offs, idx):
    lens = offs[idx + 1] - offs[idx]
    o = np.zeros(len(idx) + 1, np.int64)
    np.cumsum(lens, out=o[1:])
    f = np.empty(int(o[-1]), np.int32)
    for i, (j, n) in enumerate(zip(idx, lens)):
        f[o[i]:o[i + 1]] = flat[offs[j]:offs[j] + n]
    return f, o


def train_model(pairs: pl.DataFrame, tag: str, epochs: float = 1.0, lr: float = LR, batch: int = BATCH_TRAIN,
                seed: int = SEED, save_dir: Path | None = None):
    """pairs: s1_id, rec_id, y, a, b.  Held-out = HOLDOUT of the training QUERIES (by s1_id).  Best checkpoint on
    held-out log-loss, evaluated every EVAL_EVERY epoch; stops after PATIENCE evaluations without improvement."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tok = load_tokenizer()
    t0 = time.time()
    flat, offs = tokenize(tok, pairs["a"].to_list(), pairs["b"].to_list())
    lens = (offs[1:] - offs[:-1]).astype(np.int32)
    tok_s = time.time() - t0
    y = pairs["y"].to_numpy().astype(np.float32)
    hold_q = pairs.select("s1_id").unique().sort("s1_id").sample(fraction=HOLDOUT, seed=seed)
    ho = pairs["s1_id"].is_in(hold_q["s1_id"].implode()).to_numpy()
    tr_idx, ho_idx = np.flatnonzero(~ho), np.flatnonzero(ho)
    h_flat, h_offs = _subset(flat, offs, ho_idx)
    say(f"[{tag}] {len(tr_idx):,} train pairs ({y[tr_idx].mean():.3f} pos), {len(ho_idx):,} held-out pairs "
        f"({hold_q.height:,} queries), mean len {lens.mean():.1f}, tokenized in {tok_s:.0f}s")
    torch.cuda.reset_peak_memory_stats()
    model = load_model()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = math.ceil(len(tr_idx) / batch)
    total = max(1, int(round(steps_per_epoch * epochs)))
    warm = max(1, int(total * WARMUP))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    eval_every = max(1, int(steps_per_epoch * EVAL_EVERY))
    bce = torch.nn.BCEWithLogitsLoss()
    best = dict(logloss=float("inf"), auc=None, step=0)
    best_state = None
    hist, bad, step, done = [], 0, 0, False
    t_train, n_seen, loss_acc, loss_n = time.time(), 0, 0.0, 0
    for ep in range(math.ceil(epochs)):
        batches = smart_batches(lens[tr_idx], batch, rng)

        def gen(batches=batches):
            for bi in batches:
                idx = tr_idx[bi]
                ids, mask = pad_batch(flat, offs, idx)
                yield (torch.from_numpy(ids).pin_memory(), torch.from_numpy(mask).pin_memory(),
                       torch.from_numpy(y[idx]).pin_memory())

        model.train()
        for ids, mask, yb in _prefetch(gen()):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=ids.to("cuda", non_blocking=True),
                           attention_mask=mask.to("cuda", non_blocking=True)).logits.squeeze(-1)
            loss = bce(lg.float(), yb.to("cuda", non_blocking=True))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            n_seen += ids.shape[0]
            loss_acc += float(loss.detach()) * ids.shape[0]
            loss_n += ids.shape[0]
            if step % eval_every == 0 or step == total:
                ev = evaluate(model, h_flat, h_offs, y[ho_idx])
                model.train()
                ev.update(step=step, epoch=round(step / steps_per_epoch, 3), train_loss=loss_acc / max(loss_n, 1),
                          lr=sched.get_last_lr()[0], pairs_per_s=round(n_seen / (time.time() - t_train)))
                hist.append(ev)
                loss_acc, loss_n = 0.0, 0
                say(f"[{tag}] step {step}/{total} ep {ev['epoch']:.2f}: train_loss {ev['train_loss']:.4f} "
                    f"held-out logloss {ev['logloss']:.5f} auc {ev['auc']:.5f} ({ev['pairs_per_s']} pairs/s)")
                if ev["logloss"] < best["logloss"] - 1e-5:
                    best = dict(logloss=ev["logloss"], auc=ev["auc"], step=step)
                    best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
                    bad = 0
                else:
                    bad += 1
                    if bad >= PATIENCE:
                        say(f"[{tag}] early stop at step {step} (best step {best['step']})")
                        done = True
            if step >= total or done:
                break
        if step >= total or done:
            break
    train_s = time.time() - t_train
    if best_state is not None:
        model.load_state_dict(best_state)
    stats = dict(train_pairs=int(len(tr_idx)), holdout_pairs=int(len(ho_idx)), holdout_queries=hold_q.height,
                 steps=step, steps_total_planned=total, epochs_run=round(step / steps_per_epoch, 3),
                 best=best, train_s=round(train_s, 1), train_pairs_per_s=round(n_seen / train_s),
                 tokenize_s=round(tok_s, 1), mean_len=float(lens.mean()), history=hist, lr=lr, batch=batch,
                 max_len=MAX_LEN, **gpu_mem())
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(save_dir))
        tok.save_pretrained(str(save_dir))
        (save_dir / "train_stats.json").write_text(json.dumps(stats, indent=1, default=float), encoding="utf-8")
    del opt, best_state, flat, offs, h_flat, h_offs
    gc.collect()
    torch.cuda.empty_cache()
    return model, tok, stats


def free_model(model):
    import torch
    del model
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------------------------------
# blend metrics (smoke + evaluation step 1)
# ---------------------------------------------------------------------------------------------------------------------
def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def pair_metrics(y: np.ndarray, score: np.ndarray, prob: np.ndarray | None = None) -> dict:
    from sklearn.metrics import log_loss, roc_auc_score
    out = dict(auc=float(roc_auc_score(y, score)))
    if prob is not None:
        out["logloss"] = float(log_loss(y, np.clip(prob, 1e-7, 1 - 1e-7)))
    return out


def fit_blend(X: np.ndarray, y: np.ndarray):
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=1e6, max_iter=1000)
    m.fit(X, y)
    return m


# ---------------------------------------------------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------------------------------------------------
def stage_smoke(n_train: int = 100_000, n_val: int = 100_000):
    import torch
    with Run(f"python -m src.v1.ce_features --stage smoke: {n_train:,} train pairs (oof rows, folds 1-4), 1 epoch, "
             f"score {n_val:,} val pairs; throughput, GPU memory, AUC/log-loss ce vs p vs blend") as r:
        fr_tr = text_frames("train")
        tr = pl.read_parquet(OP / "oof.parquet").sample(n=n_train, seed=SEED)
        tr = attach_text(tr, "train", fr_tr)
        model, tok, st = train_model(tr, "smoke", epochs=1.0, save_dir=CE / "model_smoke")
        va = pl.read_parquet(OP / "valpred.parquet").sample(n=n_val, seed=SEED)
        va = attach_text(va, "train", fr_tr)
        torch.cuda.reset_peak_memory_stats()
        ce, inf = score_pairs(model, tok, va["a"].to_list(), va["b"].to_list(), tag="smoke val")
        inf.update(gpu_mem())
        y = va["y"].to_numpy()
        p = va["p"].to_numpy().astype(np.float64)
        met = {"ce": pair_metrics(y, ce, 1 / (1 + np.exp(-ce.astype(np.float64)))),
               "p_stage1": pair_metrics(y, p, p)}
        # honest blend on the val rows: 2-fold by query
        q = va["s1_id"].hash(seed=1).to_numpy() % 2
        X = np.c_[logit(p), ce]
        pb = np.empty(len(y))
        for h in (0, 1):
            m = fit_blend(X[q != h], y[q != h])
            pb[q == h] = m.predict_proba(X[q == h])[:, 1]
        met["blend_logit_p_ce_2fold"] = pair_metrics(y, pb, pb)
        for c in ("US", "India"):
            mc = va["country"].to_numpy() == c
            met[f"ce_{c}"] = pair_metrics(y[mc], ce[mc], 1 / (1 + np.exp(-ce[mc].astype(np.float64))))
            met[f"p_stage1_{c}"] = pair_metrics(y[mc], p[mc], p[mc])
            met[f"blend_{c}"] = pair_metrics(y[mc], pb[mc], pb[mc])
        res = dict(train=st, inference=inf, metrics=met, n_train=n_train, n_val=n_val)
        res_set(["smoke"], res)
        r.nums.update(train_pairs_per_s=st["train_pairs_per_s"], infer_pairs_per_s=inf["pairs_per_s"],
                      gpu_train_peak_gb=st["gpu_alloc_peak_gb"], gpu_infer_peak_gb=inf["gpu_alloc_peak_gb"],
                      holdout_logloss=st["best"]["logloss"], val_auc_ce=met["ce"]["auc"],
                      val_logloss_ce=met["ce"]["logloss"], val_auc_p=met["p_stage1"]["auc"],
                      val_logloss_p=met["p_stage1"]["logloss"], val_auc_blend=met["blend_logit_p_ce_2fold"]["auc"],
                      val_logloss_blend=met["blend_logit_p_ce_2fold"]["logloss"])
        r.outs.append("eda_outputs/08_ce_results.json[smoke]")
        print("\nSMOKE SUMMARY")
        print(f"  train: {st['train_pairs_per_s']} pairs/s ({st['train_pairs']:,} pairs, {st['train_s']:.0f}s), "
              f"GPU peak {st['gpu_alloc_peak_gb']} GB alloc / {st['gpu_reserved_peak_gb']} GB reserved")
        print(f"  infer: {inf['pairs_per_s']} pairs/s ({inf['pairs']:,} pairs), GPU peak {inf['gpu_alloc_peak_gb']} GB")
        for k, v in met.items():
            print(f"  {k:28s} auc {v['auc']:.5f}  logloss {v.get('logloss', float('nan')):.5f}")
        full_train = 4 * 0.75 * 1_831_345 + 1_831_345
        est = full_train / st["train_pairs_per_s"] + 13_300_000 / inf["pairs_per_s"]
        print(f"  full-plan estimate: {full_train / 1e6:.1f}M training pairs + 13.3M inferences = {est / 60:.0f} min")
        r.nums["full_plan_est_min"] = round(est / 60)
        free_model(model)


def stage_folds(frac: float = 1.0, epochs: float = 1.0):
    from sklearn.metrics import roc_auc_score
    with Run(f"python -m src.v1.ce_features --stage folds --frac {frac}: 4 fold models (model k on oof rows with "
             f"fold != k{', ' + str(int(frac * 100)) + '% of their queries' if frac < 1 else ''}, {epochs} epoch) -> "
             f"out-of-fold ce for fold k -> data_cache/ce/ce_oof.parquet") as r:
        src = pl.read_parquet(OP / "oof.parquet", columns=["s1_id", "rec_id", "y", "fold"])
        df = attach_text(src, "train")
        ce = np.full(df.height, np.nan, np.float32)
        fold = df["fold"].to_numpy()
        for k in (1, 2, 3, 4):
            tr = df.filter(pl.col("fold") != k)
            if frac < 1:
                qs = tr.select("s1_id").unique().sort("s1_id").sample(fraction=frac, seed=SEED + k)
                tr = tr.join(qs, on="s1_id", how="semi")
            done = CE / f"model_fold{k}" / "train_stats.json"  # resume: train_stats.json is written after the model
            if done.exists():
                model, tok = load_model(CE / f"model_fold{k}"), load_tokenizer()
                st = json.loads(done.read_text(encoding="utf-8"))
                say(f"fold {k}: reusing saved model_fold{k} (trained {st['train_pairs']:,} pairs)")
            else:
                model, tok, st = train_model(tr, f"fold{k}", epochs=epochs, save_dir=CE / f"model_fold{k}")
            te = np.flatnonzero(fold == k)
            sub = df.filter(pl.col("fold") == k)
            sc, inf = score_pairs(model, tok, sub["a"].to_list(), sub["b"].to_list(), tag=f"fold{k} oof")
            ce[te] = sc
            auc = float(roc_auc_score(sub["y"].to_numpy(), sc))
            r.nums[f"f{k}_train_pairs"] = st["train_pairs"]
            r.nums[f"f{k}_pairs_per_s"] = st["train_pairs_per_s"]
            r.nums[f"f{k}_holdout_logloss"] = st["best"]["logloss"]
            r.nums[f"f{k}_oof_auc"] = auc
            res_set(["folds", f"fold{k}"], dict(train=st, oof=dict(inf, auc=auc, rows=int(len(te)))))
            say(f"fold {k}: OOF auc {auc:.5f}")
            free_model(model)
            del tr, sub
            gc.collect()
        assert not np.isnan(ce).any()
        out = src.select("s1_id", "rec_id", "fold").with_columns(ce=pl.Series(ce))
        assert out.height == src.height
        out.write_parquet(CE / "ce_oof.parquet")
        r.nums["rows"] = out.height
        r.outs += ["data_cache/ce/ce_oof.parquet", "data_cache/ce/model_fold{1-4}/"]


def stage_full(epochs: float = 1.0):
    with Run(f"python -m src.v1.ce_features --stage full --epochs {epochs}: full model on all oof rows (folds 1-4) -> "
             f"data_cache/ce/model_full; score val fold 0 + test -> ce_val.parquet, ce_test_*.parquet") as r:
        src = pl.read_parquet(OP / "oof.parquet", columns=["s1_id", "rec_id", "y", "fold"])
        df = attach_text(src, "train")
        done = CE / "model_full" / "train_stats.json"  # resume: skip training when the full model is complete
        if done.exists():
            model, tok = load_model(CE / "model_full"), load_tokenizer()
            st = json.loads(done.read_text(encoding="utf-8"))
        else:
            model, tok, st = train_model(df, "full", epochs=epochs, save_dir=CE / "model_full")
        r.nums.update(train_pairs=st["train_pairs"], pairs_per_s=st["train_pairs_per_s"],
                      holdout_logloss=st["best"]["logloss"], best_step=st["best"]["step"], steps=st["steps"])
        res_set(["full", "train"], st)
        del df
        gc.collect()
        _score_all(model, tok, r)
        free_model(model)


def stage_score():
    """Re-score val + test with the saved full model (recovery path)."""
    with Run("python -m src.v1.ce_features --stage score: saved full model -> ce_val.parquet, ce_test_*.parquet") as r:
        model = load_model(CE / "model_full")
        tok = load_tokenizer()
        _score_all(model, tok, r)
        free_model(model)


def _score_all(model, tok, r):
    from sklearn.metrics import roc_auc_score
    va = pl.read_parquet(OP / "valpred.parquet", columns=["s1_id", "rec_id", "y"])
    x = attach_text(va, "train")
    sc, inf = score_pairs(model, tok, x["a"].to_list(), x["b"].to_list(), tag="val")
    auc = float(roc_auc_score(x["y"].to_numpy(), sc))
    va.select("s1_id", "rec_id").with_columns(ce=pl.Series(sc)).write_parquet(CE / "ce_val.parquet")
    r.nums.update(val_rows=va.height, val_auc=auc, val_pairs_per_s=inf["pairs_per_s"])
    res_set(["full", "val"], dict(inf, auc=auc, rows=va.height))
    r.outs.append("data_cache/ce/ce_val.parquet")
    del x, va
    gc.collect()
    fr = text_frames("test")
    for c in TEST_COUNTRIES:
        te = pl.read_parquet(OP / f"pred_test_{c}.parquet", columns=["s1_id", "rec_id"])
        x = attach_text(te, "test", fr)
        sc, inf = score_pairs(model, tok, x["a"].to_list(), x["b"].to_list(), tag=f"test {c}")
        te.with_columns(ce=pl.Series(sc)).write_parquet(CE / f"ce_test_{c}.parquet")
        r.nums[f"test_{c}_rows"] = te.height
        r.nums[f"test_{c}_pairs_per_s"] = inf["pairs_per_s"]
        res_set(["full", f"test_{c}"], dict(inf, rows=te.height))
        r.outs.append(f"data_cache/ce/ce_test_{c}.parquet")
        del x, te
        gc.collect()


# ---------------------------------------------------------------------------------------------------------------------
# evaluation step 1: logistic blend of [logit(p_final), ce] on val halves, thresholds re-tuned on the fitted half
# ---------------------------------------------------------------------------------------------------------------------
def val_final_scores() -> pl.DataFrame:
    """v1.1 t03 final val score per kept pair (l3_scores) + ce + country/sub."""
    import src.baseline_v1 as V
    vp = pl.read_parquet(OP / "valpred.parquet")
    fin = V.l3_scores(vp.select("s1_id", "rec_id", "y", "p"), pl.read_parquet(OP / "s2pred_val.parquet"))
    ce = pl.read_parquet(CE / "ce_val.parquet")
    out = (fin.join(ce, on=["s1_id", "rec_id"], how="left")
           .join(vp.select("s1_id", "rec_id", "country", "sub", "universe"), on=["s1_id", "rec_id"], how="left"))
    assert out["ce"].null_count() == 0 and out.height == vp.height
    return out


def tune_apply(pairs_fit: pl.DataFrame, pairs_apply: pl.DataFrame, e_fit: pl.DataFrame, e_apply: pl.DataFrame,
               truth: pl.DataFrame, col: str) -> dict:
    """Two-tau per country tuned (grid + exact scorer) on the fit half with score `col`, applied to the other half."""
    import src.baseline_v0 as B0
    MIX = B0.MIX
    out = {"tau": {}, "fit": {}, "apply": {}}
    for c in MIX:
        ef, ea = e_fit.filter(pl.col("country") == c), e_apply.filter(pl.col("country") == c)
        pf = pairs_fit.join(ef.select("s1_id"), on="s1_id", how="semi").select("s1_id", "rec_id", "y", p=pl.col(col))
        pa = pairs_apply.join(ea.select("s1_id"), on="s1_id", how="semi").select("s1_id", "rec_id", "y", p=pl.col(col))
        bp = B0.best_policies(B0.grid_f(B0.entity_arrays(pf, ef)))
        out["tau"][c] = (bp["tau1"], bp["tau2"])
        out["fit"][c] = B0.exact_score(pf, ef, truth, bp["tau1"], bp["tau2"])[0]
        out["apply"][c] = B0.exact_score(pa, ea, truth, bp["tau1"], bp["tau2"])[0]
    out["fit"]["mix"] = sum(MIX[c] * out["fit"][c] for c in MIX)
    out["apply"]["mix"] = sum(MIX[c] * out["apply"][c] for c in MIX)
    return out


def stage_blend():
    import src.baseline_v0 as B0
    from src.split import truth_pairs
    MIX = B0.MIX
    with Run("python -m src.v1.ce_features --stage blend: evaluation step 1, logistic blend of [logit(p_final), ce] "
             "fit on val sub{0,1} -> applied to sub{2,3} and the reverse; thresholds re-tuned on the fitted half; "
             "vs the two-tau baseline on the same half") as r:
        pairs = val_final_scores()
        e = B0.eval_ents()
        truth = truth_pairs(e.select("s1_id"))
        res = {}
        # 1. reproduce the full-fold-0 baseline at the stored thresholds (US 0.58/0.75, India 0.49/0.73)
        base_tau = {"US": (0.58, 0.75), "India": (0.49, 0.73)}
        rep = {}
        for c in MIX:
            ec = e.filter(pl.col("country") == c)
            pc = pairs.join(ec.select("s1_id"), on="s1_id", how="semi").select("s1_id", "rec_id", "y", "p")
            rep[c] = B0.exact_score(pc, ec, truth, *base_tau[c])[0]
        rep["mix"] = sum(MIX[c] * rep[c] for c in MIX)
        res["baseline_full_fold0_fixed_tau"] = dict(rep, tau=base_tau)
        say(f"baseline t03 full fold 0 at stored thresholds: mix {rep['mix']:.5f} US {rep['US']:.5f} "
            f"India {rep['India']:.5f} (report: 0.98407 / 0.98697 / 0.98170)")
        # pair-level metrics on full fold 0
        y = pairs["y"].to_numpy()
        res["pair_metrics_fold0"] = {"p_final": pair_metrics(y, pairs["p"].to_numpy()),
                                     "ce": pair_metrics(y, pairs["ce"].to_numpy())}
        for c in MIX:
            m = pairs["country"].to_numpy() == c
            res["pair_metrics_fold0"][f"p_final_{c}"] = pair_metrics(y[m], pairs["p"].to_numpy()[m])
            res["pair_metrics_fold0"][f"ce_{c}"] = pair_metrics(y[m], pairs["ce"].to_numpy()[m])
        # 2. halves
        halves = {"01": [0, 1], "23": [2, 3]}
        X = np.c_[logit(pairs["p"].to_numpy()), pairs["ce"].to_numpy().astype(np.float64)]
        X3 = np.c_[X, X[:, 0] * X[:, 1]]
        sub = pairs["sub"].to_numpy()
        res["halves"] = {}
        gains = []
        for fit_h, app_h in (("01", "23"), ("23", "01")):
            mf, ma = np.isin(sub, halves[fit_h]), np.isin(sub, halves[app_h])
            ef, ea = B0.eval_ents(halves[fit_h]), B0.eval_ents(halves[app_h])
            out = {}
            for name, Xm in (("blend2", X), ("blend3_interaction", X3)):
                m = fit_blend(Xm[mf], y[mf])
                pb = m.predict_proba(Xm)[:, 1]
                pp = pairs.with_columns(pb=pl.Series(pb))
                out[name] = tune_apply(pp.filter(pl.Series(mf)), pp.filter(pl.Series(ma)), ef, ea, truth, "pb")
                out[name]["coef"] = m.coef_[0].tolist() + [float(m.intercept_[0])]
            out["baseline_p_final"] = tune_apply(pairs.filter(pl.Series(mf)), pairs.filter(pl.Series(ma)), ef, ea,
                                                 truth, "p")
            pc_ = pairs.with_columns(pc=1 / (1 + (-pl.col("ce")).exp()))
            out["ce_alone"] = tune_apply(pc_.filter(pl.Series(mf)), pc_.filter(pl.Series(ma)), ef, ea, truth, "pc")
            # baseline at the stored full-fold-0 thresholds on the applied half
            fixed = {}
            for c in MIX:
                ec = ea.filter(pl.col("country") == c)
                pc = pairs.filter(pl.Series(ma)).join(ec.select("s1_id"), on="s1_id", how="semi").select(
                    "s1_id", "rec_id", "y", "p")
                fixed[c] = B0.exact_score(pc, ec, truth, *base_tau[c])[0]
            fixed["mix"] = sum(MIX[c] * fixed[c] for c in MIX)
            out["baseline_fixed_tau_on_applied"] = fixed
            g = {k: out["blend2"]["apply"][k] - out["baseline_p_final"]["apply"][k] for k in ("mix", "US", "India")}
            out["gain_blend2_vs_baseline_applied"] = g
            gains.append(g["mix"])
            res["halves"][f"fit{fit_h}_apply{app_h}"] = out
            say(f"fit sub{fit_h} -> apply sub{app_h}: baseline {out['baseline_p_final']['apply']['mix']:.5f} "
                f"(US {out['baseline_p_final']['apply']['US']:.5f}, India {out['baseline_p_final']['apply']['India']:.5f})"
                f" | blend {out['blend2']['apply']['mix']:.5f} (US {out['blend2']['apply']['US']:.5f}, India "
                f"{out['blend2']['apply']['India']:.5f}) | gain mix {g['mix']:+.5f} US {g['US']:+.5f} India "
                f"{g['India']:+.5f} | blend3 {out['blend3_interaction']['apply']['mix']:.5f} | ce alone "
                f"{out['ce_alone']['apply']['mix']:.5f} | tau blend {out['blend2']['tau']}")
            r.nums[f"gain_fit{fit_h}"] = g["mix"]
        res["gain_mix_mean_heldout"] = float(np.mean(gains))
        res["step2_go"] = bool(np.mean(gains) >= 0.0005)
        r.nums.update(baseline_fold0_mix=rep["mix"], gain_mean=res["gain_mix_mean_heldout"], step2_go=res["step2_go"])
        res_set(["blend"], res)
        r.outs.append("eda_outputs/08_ce_results.json[blend]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["smoke", "folds", "full", "score", "blend"])
    ap.add_argument("--frac", type=float, default=1.0, help="folds: query fraction per fold model")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--n-train", type=int, default=100_000)
    ap.add_argument("--n-val", type=int, default=100_000)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(N_THREADS)
    if a.stage == "smoke":
        stage_smoke(a.n_train, a.n_val)
    elif a.stage == "folds":
        stage_folds(a.frac, a.epochs)
    elif a.stage == "full":
        stage_full(a.epochs)
    elif a.stage == "score":
        stage_score()
    else:
        stage_blend()


if __name__ == "__main__":
    main()
