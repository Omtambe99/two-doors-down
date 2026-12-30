#!/usr/bin/env python3
"""Cross-encoders (xlm-roberta-large, multilingual-e5-large) for the Amazon ML Challenge 2026 entity-resolution
pipeline, team HPC!!  Self-contained: needs only torch, transformers, polars, numpy, scikit-learn and ./data.

PACKAGE v2 (cloud_ce_xl_v2): the same code and the same training recipe as v1 (cloud_ce_xl); ./data = v1's pairs,
unchanged, + 3,944,684 extra candidate pairs (column extra = True, train_ok = False) that are SCORED ONLY:
  train extras (folds 1-4)   -> in the `oof` split of the other group's model (fold 1-2 rows by model B, 3-4 by A)
  val extras (fold 0)        -> in `val` (both models)
  test extras (US/India/FR)  -> in `test` (both models; France rows carry the France S1 group as in v1)
Nothing else changes: train_frame() = train_ok & group, which excludes every extra row (asserted), the pair_id / qid
of the v1 rows are unchanged, so the held-out slice and the batches are those of v1.  Per job the scored set grows
from 17.2M to about 20.3M pairs (data/manifest.json "work_per_group").

Recipe (= src/v1/ce_features.py of the local project, scaled up):
  input   (S1 text, record text), text = raw business_name + " | " + business_address, tokenizer PAIR encoding,
          max_len 128, longest-first truncation (identical ids to tokenizer(a, b, truncation=True, max_length=128))
  model   AutoModelForSequenceClassification(num_labels=1), BCE on the single logit
  optim   AdamW (weight decay 0.01), linear warmup 5% then linear decay, grad clip 1.0, 1 epoch, effective batch 128
  speed   bf16 autocast (fp16 + GradScaler on GPUs without bf16), smart length-bucketed batches, optional
          gradient accumulation (the batches are built per optimizer step and split into micro-batches, so
          --batch 64 --grad-accum 2 trains on exactly the same steps as --batch 128), length-sorted inference with
          torch.cuda.empty_cache() every 16 batches, next score chunk tokenized while the GPU scores the current one
  select  best checkpoint on held-out log-loss over a 3% slice of the TRAINING QUERIES (qid), evaluated every 0.1
          epoch, early stop after 3 evaluations without improvement
  resume  checkpoint (model + optimizer + scheduler + position in the epoch) every --ckpt-minutes (10) minutes;
          `train` resumes automatically (also on another GPU type, with any --batch x --grad-accum = same product);
          `score` writes 1M-pair parts and skips parts that exist
  budget  `train --deadline <unix time>` ends training early (best checkpoint kept) so that scoring still fits in
          the rented time; run_account.sh sets it from HOURS_LEFT

Models: --model xlmr (= FacebookAI/xlm-roberta-large), e5 (= intfloat/multilingual-e5-large), xlmr-base, or any HF
name / local dir.  Every output path carries the model tag (runs/<tag>/..., results_<tag>_<group>.zip).

2-way cross-fitting (nothing is ever trained on val fold 0, the synthetic-France fold 0, or test US/India):
  model A trains on the group-A rows (training queries of folds 1-2 + France rows of synthetic folds 1-2), model B on
  group B (folds 3-4).  Each model scores
     oof     the OTHER group's training + synthetic-France rows    (-> out-of-fold score of every training row)
     val     all val fold-0 pairs                                   (-> mean of A and B)
     test    all test pairs (US, India, France)                     (-> mean of A and B; France: see README)
     synval  synthetic-France fold-0 pairs (syn_FR_v2, syn_FR_b1)   (-> mean of A and B; French quality check)

Commands (run from this folder; run_account.sh chains them; see README.md):
  python ce_train.py check  --model xlmr [--bench 20]          data + tokenizer + train/score benchmark + ETA
  python ce_train.py train  --model xlmr --group A|B ...        fine-tune (resumes if interrupted)
  python ce_train.py score  --model xlmr --group A|B [--splits oof,val,test,synval] [--shard k/n]
  python ce_train.py pack   --model xlmr --group A|B            -> results_<tag>_<group>.zip (no model weights)
  python ce_train.py plan   --model xlmr --group A|B            ETA / time-budget decision (used by run_account.sh)
"""
from __future__ import annotations

import os

_T = os.environ.get("CE_THREADS")
if _T:
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "POLARS_MAX_THREADS", "RAYON_NUM_THREADS",
               "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_v, _T)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import argparse  # noqa: E402
import contextlib  # noqa: E402
import datetime as _dt  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import queue  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = "xlmr"
MODEL_ALIASES = {  # tag -> Hugging Face model
    "xlmr": "FacebookAI/xlm-roberta-large",        # MIT
    "e5": "intfloat/multilingual-e5-large",        # MIT; XLM-R-large architecture + tokenizer, e5 weights
    "xlmr-base": "FacebookAI/xlm-roberta-base",    # fallback for small GPUs
}
SPLITS = ("oof", "val", "test", "synval")
PAIR_FILES = ("train", "val", "test", "syn")
PREP_TRAIN_SEC = 300      # ETA allowances: data load + tokenization before training / between score chunks
PREP_SCORE_SEC = 180


# =====================================================================================================================
# small utilities
# =====================================================================================================================
def now() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def say(*a):
    print(f"[{now()}]", *a, flush=True)


def other(g: str) -> str:
    return "B" if g == "A" else "A"


def model_tag(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(name.rstrip("/\\")).name or name)


def resolve_model(args) -> None:
    """--model xlmr|e5|xlmr-base -> HF name + tag = the alias; other names -> tag = sanitized basename."""
    if args.model in MODEL_ALIASES:
        args.tag = args.tag or args.model
        args.model = MODEL_ALIASES[args.model]
    args.tag = args.tag or model_tag(args.model)


def fmt_min(sec: float) -> str:
    return f"{sec / 60:.0f} min"


def clock(ts: float) -> str:
    d = _dt.datetime.fromtimestamp(ts)
    return d.strftime("%H:%M" if d.date() == _dt.date.today() else "%a %H:%M")


def mix_hash(x: np.ndarray, seed: int = 0) -> np.ndarray:
    """Deterministic 64-bit mix of integer ids (same result on every machine / library version)."""
    z = x.astype(np.uint64) + np.uint64((0x9E3779B97F4A7C15 * (seed + 1)) & 0xFFFFFFFFFFFFFFFF)
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return z


def tmp_path(path: Path) -> Path:
    """Per-process temporary name next to `path` (two shard processes may finish a split at the same moment)."""
    return path.with_name(f"{path.name}.{os.getpid()}.tmp")


def write_json(path: Path, obj) -> None:
    tmp = tmp_path(path)
    tmp.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
    os.replace(tmp, path)


def set_seed(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(arg: str) -> str:
    import torch
    if arg != "auto":
        return arg
    return "cuda" if torch.cuda.is_available() else "cpu"


def pick_precision(arg: str, device: str) -> str:
    import torch
    if arg != "auto":
        return arg
    if device == "cuda":
        return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    return "fp32"


def amp_ctx(device: str, precision: str):
    import torch
    if precision == "bf16":
        return torch.autocast(device_type=device, dtype=torch.bfloat16)
    if precision == "fp16":
        return torch.autocast(device_type=device, dtype=torch.float16)
    return contextlib.nullcontext()


def gpu_mem() -> dict:
    import torch
    if not torch.cuda.is_available():
        return {}
    return dict(gpu_alloc_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                gpu_reserved_peak_gb=round(torch.cuda.max_memory_reserved() / 1e9, 2))


def empty_cache(device: str) -> None:
    if device == "cuda":
        import torch
        torch.cuda.empty_cache()


def auc_safe(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    if len(y) == 0 or y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, s))


def logloss_safe(y: np.ndarray, logit: np.ndarray) -> float:
    if len(y) == 0:
        return float("nan")
    z = logit.astype(np.float64)
    # numerically stable BCE on logits
    return float(np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))))


# =====================================================================================================================
# data
# =====================================================================================================================
def pairs_scan(data: Path) -> pl.LazyFrame:
    return pl.scan_parquet([str(data / f"pairs_{s}.parquet") for s in PAIR_FILES])


def split_filter(split: str, group: str) -> pl.Expr:
    if split == "oof":
        return pl.col("split").is_in(["train", "syn"]) & (pl.col("group") == other(group))
    if split == "val":
        return pl.col("split") == "val"
    if split == "test":
        return pl.col("split") == "test"
    if split == "synval":
        return (pl.col("split") == "syn") & (pl.col("fold") == 0)
    raise ValueError(f"unknown split {split}")


def subset_by_hash(df: pl.DataFrame, n: int, seed: int = 7) -> pl.DataFrame:
    """The n rows with the smallest hash(pair_id): deterministic, identical for model A and model B."""
    if n <= 0 or df.height <= n:
        return df
    h = mix_hash(df["pair_id"].to_numpy(), seed)
    keep = np.sort(np.argpartition(h, n - 1)[:n])
    return df[keep]


class TextTokens:
    """Token ids (no special tokens) of a set of texts, packed flat: ids of text i = flat[offs[i]:offs[i+1]]."""

    def __init__(self, tok, data: Path, text_ids: np.ndarray, cap: int, chunk: int = 200_000):
        self.ids = np.unique(text_ids.astype(np.int32))
        t = (pl.scan_parquet(str(data / "texts.parquet"))
             .filter(pl.col("text_id").is_in(pl.Series(self.ids).implode())).sort("text_id").collect())
        assert t.height == len(self.ids) and np.array_equal(t["text_id"].to_numpy(), self.ids), "missing texts"
        texts = t["text"].to_list()
        del t
        flats, lens = [], []
        for i in range(0, len(texts), chunk):
            enc = tok(texts[i:i + chunk], add_special_tokens=False, truncation=True, max_length=cap,
                      return_attention_mask=False, return_token_type_ids=False)["input_ids"]
            ln = np.fromiter((len(x) for x in enc), np.int32, len(enc))
            lens.append(ln)
            flats.append(np.fromiter((v for x in enc for v in x), np.int32, int(ln.sum())))
            del enc
        self.lens = np.concatenate(lens) if lens else np.zeros(0, np.int32)
        self.flat = np.concatenate(flats) if flats else np.zeros(0, np.int32)
        self.offs = np.zeros(len(self.lens) + 1, np.int64)
        np.cumsum(self.lens, out=self.offs[1:])

    def index(self, text_ids: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(self.ids, text_ids)
        assert np.all(self.ids[np.minimum(idx, len(self.ids) - 1)] == text_ids), "text id not in store"
        return idx


class PairEncoder:
    """Builds tokenizer(a, b, truncation='longest_first', max_length) inputs from separately tokenized texts
    (identical ids; verified by `check` against the tokenizer itself)."""

    def __init__(self, tok, max_len: int, use_token_types: bool):
        pa, pb = "hello", "world"
        ea = tok(pa, add_special_tokens=False)["input_ids"]
        eb = tok(pb, add_special_tokens=False)["input_ids"]
        enc = tok(pa, pb, return_token_type_ids=True)
        full = list(enc["input_ids"])
        tt = enc.get("token_type_ids")
        i = next(k for k in range(len(full)) if full[k:k + len(ea)] == ea)
        j = next(k for k in range(i + len(ea), len(full)) if full[k:k + len(eb)] == eb)
        self.prefix = np.array(full[:i], np.int64)
        self.middle = np.array(full[i + len(ea):j], np.int64)
        self.suffix = np.array(full[j + len(eb):], np.int64)
        n_special = len(self.prefix) + len(self.middle) + len(self.suffix)
        self.budget = max_len - n_special
        assert self.budget > 4, "max_len too small"
        self.max_len = max_len
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        self.use_tt = bool(use_token_types and tt is not None)
        if self.use_tt:
            tt = list(tt)
            self.tt_prefix = np.array(tt[:i], np.int64)
            self.tt_a = int(tt[i])
            self.tt_middle = np.array(tt[i + len(ea):j], np.int64)
            self.tt_b = int(tt[j])
            self.tt_suffix = np.array(tt[j + len(eb):], np.int64)

    def trunc(self, la: np.ndarray, lb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """HF tokenizers LongestFirst: n1 <= n2; n2 = max(n1, M - n1); if n1 + n2 > M: n1 = M//2, n2 = M//2 + M%2."""
        M = self.budget
        la = la.astype(np.int64)
        lb = lb.astype(np.int64)
        over = la + lb > M
        swap = la > lb
        n1 = np.minimum(la, lb)
        n2 = np.maximum(la, lb)
        n2p = np.where(n1 > M, n1, np.maximum(n1, M - n1))
        both = n1 + n2p > M
        n1f = np.where(both, M // 2, n1)
        n2f = np.where(both, M // 2 + M % 2, n2p)
        ta = np.where(swap, n2f, n1f)
        tb = np.where(swap, n1f, n2f)
        ta = np.where(over, np.minimum(ta, la), la)
        tb = np.where(over, np.minimum(tb, lb), lb)
        return ta.astype(np.int32), tb.astype(np.int32)

    def total(self, ta: np.ndarray, tb: np.ndarray) -> np.ndarray:
        return (len(self.prefix) + len(self.middle) + len(self.suffix) + ta + tb).astype(np.int32)

    @staticmethod
    def _scatter(out, src, starts, lens, col0):
        n = int(lens.sum())
        if n == 0:
            return
        r = np.repeat(np.arange(len(lens)), lens)
        within = np.arange(n) - np.repeat(np.cumsum(lens) - lens, lens)
        out[r, np.repeat(col0, lens) + within] = src[np.repeat(starts, lens) + within]

    @staticmethod
    def _fill(out, rows, col0, vals):
        if len(vals):
            out[rows[:, None], col0[:, None] + np.arange(len(vals))[None, :]] = vals[None, :]

    def assemble(self, store: TextTokens, ia, ib, ta, tb):
        B = len(ia)
        p, m = len(self.prefix), len(self.middle)
        ta = ta.astype(np.int64)
        tb = tb.astype(np.int64)
        tot = self.total(ta, tb).astype(np.int64)
        L = int(tot.max())
        rows = np.arange(B)
        ids = np.full((B, L), self.pad, np.int64)
        c_a = np.full(B, p, np.int64)
        c_m = c_a + ta
        c_b = c_m + m
        c_s = c_b + tb
        self._fill(ids, rows, np.zeros(B, np.int64), self.prefix)
        self._scatter(ids, store.flat, store.offs[ia], ta, c_a)
        self._fill(ids, rows, c_m, self.middle)
        self._scatter(ids, store.flat, store.offs[ib], tb, c_b)
        self._fill(ids, rows, c_s, self.suffix)
        mask = (np.arange(L)[None, :] < tot[:, None]).astype(np.int64)
        tt = None
        if self.use_tt:
            tt = np.zeros((B, L), np.int64)
            self._fill(tt, rows, np.zeros(B, np.int64), self.tt_prefix)
            col = np.arange(L)[None, :]
            tt[(col >= c_a[:, None]) & (col < c_m[:, None])] = self.tt_a
            self._fill(tt, rows, c_m, self.tt_middle)
            tt[(col >= c_b[:, None]) & (col < c_s[:, None])] = self.tt_b
            self._fill(tt, rows, c_s, self.tt_suffix)
            tt *= mask
        return ids, mask, tt


class PairSet:
    """Tokenized pairs: store + per-pair (ia, ib, ta, tb, tot)."""

    def __init__(self, enc: PairEncoder, tok, data: Path, a_text: np.ndarray, b_text: np.ndarray):
        self.enc = enc
        self.store = TextTokens(tok, data, np.concatenate([a_text, b_text]), cap=2 * enc.max_len)
        self.ia = self.store.index(a_text)
        self.ib = self.store.index(b_text)
        self.ta, self.tb = enc.trunc(self.store.lens[self.ia], self.store.lens[self.ib])
        self.tot = enc.total(self.ta, self.tb)

    def batch(self, idx: np.ndarray):
        return self.enc.assemble(self.store, self.ia[idx], self.ib[idx], self.ta[idx], self.tb[idx])


def _prefetch(gen, n: int = 8):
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

    threading.Thread(target=work, daemon=True).start()
    while True:
        x = q.get()
        if x is END:
            break
        if isinstance(x, BaseException):
            raise x
        yield x


def to_torch(arrs, device: str):
    import torch
    out = []
    for a in arrs:
        if a is None:
            out.append(None)
            continue
        t = torch.from_numpy(a)
        if device == "cuda":
            t = t.pin_memory()
        out.append(t)
    return out


def model_inputs(ids, mask, tt, device: str) -> dict:
    nb = device == "cuda"
    d = dict(input_ids=ids.to(device, non_blocking=nb), attention_mask=mask.to(device, non_blocking=nb))
    if tt is not None:
        d["token_type_ids"] = tt.to(device, non_blocking=nb)
    return d


def predict(model, ps: PairSet, idx: np.ndarray, device: str, precision: str, batch: int,
            every: int = 16) -> np.ndarray:
    """Logits for the pairs idx of `ps`, length-sorted batches, empty_cache() every `every` batches."""
    import torch
    n = len(idx)
    out = np.empty(n, np.float32)
    if n == 0:
        return out
    order = np.argsort(ps.tot[idx], kind="stable")

    def gen():
        for i in range(0, n, batch):
            o = order[i:i + batch]
            ids, mask, tt = ps.batch(idx[o])
            yield (o, *to_torch((ids, mask, tt), device))

    model.eval()
    with torch.no_grad(), amp_ctx(device, precision):
        for bi, (o, ids, mask, tt) in enumerate(_prefetch(gen())):
            lg = model(**model_inputs(ids, mask, tt, device)).logits.squeeze(-1)
            out[o] = lg.float().cpu().numpy()
            if bi % every == every - 1:
                empty_cache(device)
    empty_cache(device)
    return out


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


# =====================================================================================================================
# model
# =====================================================================================================================
def load_tok(name: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name)


def load_model(name: str, device: str):
    from transformers import AutoConfig, AutoModelForSequenceClassification
    cfg = AutoConfig.from_pretrained(name)
    import torch
    # fp32 master weights regardless of the checkpoint's stored dtype (bf16 autocast still runs the matmuls)
    m = AutoModelForSequenceClassification.from_pretrained(name, num_labels=1, dtype=torch.float32)
    say(f"  loaded {name}: {type(m).__name__}, {sum(p.numel() for p in m.parameters()) / 1e6:.0f}M params, "
        f"attention {getattr(m.config, '_attn_implementation', '?')}")
    return m.to(device), cfg


def uses_token_types(tok, cfg) -> bool:
    return "token_type_ids" in getattr(tok, "model_input_names", []) and getattr(cfg, "type_vocab_size", 1) > 1


def default_lr(name: str) -> float:
    return 1e-5 if "large" in name.lower() else 2e-5


# =====================================================================================================================
# train
# =====================================================================================================================
def run_root(args) -> Path:
    return Path(args.out) / args.tag


def run_dirs(args) -> tuple[Path, Path]:
    root = run_root(args)
    return root / f"model_{args.group}", root / "scores"


def train_frame(args) -> pl.DataFrame:
    f = pl.col("train_ok") & (pl.col("group") == args.group)
    if args.no_pseudo:
        f = f & (pl.col("source") != "test_France")
    if args.no_syn:
        f = f & (pl.col("split") != "syn")
    cols = pairs_scan(Path(args.data)).collect_schema().names()
    if "extra" in cols:   # v2 data: score-only rows must never be trained on (train_ok is False for them anyway)
        f = f & ~pl.col("extra")
    df = (pairs_scan(Path(args.data)).filter(f)
          .select("pair_id", "qid", "a_text_id", "b_text_id", "source",
                  label=pl.coalesce("y", "y_pseudo").cast(pl.Float32))
          .collect().sort("pair_id"))
    assert df["label"].null_count() == 0
    if "extra" in cols:
        n_x = (pairs_scan(Path(args.data)).filter(pl.col("train_ok") & (pl.col("group") == args.group) & pl.col("extra"))
               .select(pl.len()).collect().item())
        assert n_x == 0, f"{n_x} extra (score-only) rows are marked train_ok: data is inconsistent"
    if args.max_train:
        df = subset_by_hash(df, args.max_train, seed=args.seed + 11)
    return df


def evaluate(model, ps: PairSet, idx, y, src, device, precision, batch) -> dict:
    lg = predict(model, ps, idx, device, precision, batch)
    out = dict(logloss=logloss_safe(y, lg), auc=auc_safe(y, lg), n=int(len(idx)))
    for s in np.unique(src):
        m = src == s
        out[f"auc_{s}"] = auc_safe(y[m], lg[m])
        out[f"n_{s}"] = int(m.sum())
    return out


def cmd_train(args) -> int:
    import torch
    mdir, _ = run_dirs(args)
    mdir.mkdir(parents=True, exist_ok=True)
    if (mdir / "DONE").exists() and not args.force:
        say(f"{mdir}/DONE exists: training finished already (use --force to retrain)")
        return 0
    device = pick_device(args.device)
    precision = pick_precision(args.precision, device)
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    set_seed(args.seed)
    lr = args.lr or default_lr(args.model)
    t0 = time.time()
    df = train_frame(args)
    uq = np.unique(df["qid"].to_numpy())
    rng_h = np.random.default_rng(args.seed)
    hold_q = uq[rng_h.random(len(uq)) < args.holdout]
    ho = np.isin(df["qid"].to_numpy(), hold_q)
    tr_idx, ho_idx = np.flatnonzero(~ho), np.flatnonzero(ho)
    y = df["label"].to_numpy()
    src = df["source"].to_numpy()
    tok = load_tok(args.model)
    model, cfg = load_model(args.model, device)
    enc = PairEncoder(tok, args.max_len, uses_token_types(tok, cfg))
    ps = PairSet(enc, tok, Path(args.data), df["a_text_id"].to_numpy(), df["b_text_id"].to_numpy())
    prep_s = time.time() - t0
    srcs = {s: int((src[tr_idx] == s).sum()) for s in np.unique(src)}
    say(f"[{args.tag}/{args.group}] model {args.model} on {device}/{precision}: {len(tr_idx):,} train pairs "
        f"(pos {y[tr_idx].mean():.3f}; by source {srcs}), {len(ho_idx):,} held-out pairs ({len(hold_q):,} of "
        f"{len(uq):,} queries), mean len {ps.tot.mean():.1f}, {len(ps.store.ids):,} texts, prep {prep_s:.0f}s")
    # ---- optimizer / schedule: one optimizer step = one smart batch of eff = batch x grad_accum pairs
    eff = args.batch * args.grad_accum
    steps_per_epoch = math.ceil(len(tr_idx) / eff)
    total = max(1, int(round(steps_per_epoch * args.epochs)))
    if args.max_steps:
        total = min(total, args.max_steps)
    warm = max(1, int(total * args.warmup))
    fused = device == "cuda"
    try:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay, fused=fused)
    except (TypeError, RuntimeError):
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    scaler = torch.amp.GradScaler("cuda") if precision == "fp16" else None
    eval_every = args.eval_every_steps or max(1, int(steps_per_epoch * args.eval_every))
    bce_sum = torch.nn.BCEWithLogitsLoss(reduction="sum")
    st = dict(step=0, epoch=0, bpos=0, eff_batch=eff, total=total, best_logloss=float("inf"), best_auc=None,
              best_step=0, bad=0, n_seen=0, train_sec=0.0, stopped_early=False, stopped_deadline=False,
              last_eval_step=-1)
    ck = mdir / "ckpt" / "last.pt"
    if ck.exists() and not args.fresh:
        blob = torch.load(ck, map_location="cpu", weights_only=False)
        ck_eff = blob["state"].get("eff_batch", eff)
        if ck_eff != eff:
            say(f"[{args.tag}/{args.group}] ERROR: checkpoint {ck} was trained with effective batch {ck_eff}; resume "
                f"with --batch x --grad-accum = {ck_eff} (e.g. --batch {ck_eff // 2} --grad-accum 2), or --fresh")
            return 2
        ck_total = blob["state"].get("total")
        if ck_total and ck_total != total:   # keep the schedule the checkpoint was trained with
            say(f"[{args.tag}/{args.group}] keeping the checkpoint's schedule of {ck_total} steps (this call: {total})")
            total = ck_total
            warm = max(1, int(total * args.warmup))
        model.load_state_dict(blob["model"])
        opt.load_state_dict(blob["opt"])
        sched.load_state_dict(blob["sched"])
        if scaler is not None and blob.get("scaler"):
            scaler.load_state_dict(blob["scaler"])
        st.update(blob["state"])
        st["total"] = total
        torch.set_rng_state(blob["rng_cpu"])
        if device == "cuda" and blob.get("rng_cuda") is not None:
            try:
                torch.cuda.set_rng_state(blob["rng_cuda"])
            except RuntimeError as e:  # different GPU / torch build: dropout masks differ, training is still valid
                say(f"  (cuda rng state not restored: {e})")
        say(f"[{args.tag}/{args.group}] resumed from {ck}: step {st['step']}/{total}, epoch {st['epoch']}, "
            f"batch {st['bpos']} of the epoch, best step {st['best_step']}")
        del blob
        gc.collect()
    hist_f = mdir / "train_log.jsonl"
    meta = dict(model=args.model, tag=args.tag, group=args.group, device=device, precision=precision, lr=lr,
                batch=args.batch, grad_accum=args.grad_accum, eff_batch=eff, max_len=args.max_len,
                epochs=args.epochs, total_steps=total, warmup_steps=warm, eval_every_steps=eval_every,
                holdout=args.holdout, seed=args.seed, no_pseudo=args.no_pseudo, no_syn=args.no_syn,
                max_train=args.max_train, deadline=args.deadline or None,
                train_pairs=int(len(tr_idx)), holdout_pairs=int(len(ho_idx)), holdout_queries=int(len(hold_q)),
                train_pairs_by_source=srcs, mean_len=float(ps.tot.mean()), texts=int(len(ps.store.ids)))
    write_json(mdir / "run_meta.json", meta)
    if args.deadline:
        say(f"[{args.tag}/{args.group}] time guard: training ends by {clock(args.deadline)} at the latest "
            f"({fmt_min(args.deadline - time.time())} from now; best checkpoint kept)")

    def save_ckpt():
        (mdir / "ckpt").mkdir(exist_ok=True)
        tmp = ck.with_suffix(".pt.tmp")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict() if scaler is not None else None, state=dict(st),
                        rng_cpu=torch.get_rng_state(),
                        rng_cuda=torch.cuda.get_rng_state() if device == "cuda" else None), tmp)
        os.replace(tmp, ck)
        write_json(mdir / "ckpt" / "last.json", dict(st, time=now()))

    def save_best():
        tmp = mdir / "best.tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        model.save_pretrained(str(tmp))
        tok.save_pretrained(str(tmp))
        write_json(tmp / "best.json", dict(step=st["step"], logloss=st["best_logloss"], auc=st["best_auc"]))
        best = mdir / "best"
        if best.exists():
            shutil.rmtree(best)
        os.replace(tmp, best)

    loss_acc = torch.zeros((), dtype=torch.float64, device=device)   # summed on the GPU: no sync per step
    run_n = [0]

    def do_eval() -> bool:
        ev = evaluate(model, ps, ho_idx, y[ho_idx], src[ho_idx], device, precision, args.infer_batch)
        model.train()
        ev.update(step=st["step"], epoch=round(st["step"] / steps_per_epoch, 4), lr=sched.get_last_lr()[0],
                  train_loss=float(loss_acc) / max(run_n[0], 1), pairs_per_s=round(st["n_seen"] / max(
                      st["train_sec"], 1e-9), 1), time=now(), **gpu_mem())
        loss_acc.zero_()
        run_n[0] = 0
        st["last_eval_step"] = st["step"]
        with open(hist_f, "a", encoding="utf-8") as f:
            f.write(json.dumps(ev, default=float) + "\n")
        per_src = " ".join(f"{k[4:]}={v:.5f}" for k, v in ev.items() if k.startswith("auc_"))
        say(f"[{args.tag}/{args.group}] eval step {st['step']}/{total} ep {ev['epoch']:.3f}: held-out logloss "
            f"{ev['logloss']:.5f} auc {ev['auc']:.5f} ({per_src}) train_loss {ev['train_loss']:.4f} "
            f"{ev['pairs_per_s']} pairs/s")
        if ev["logloss"] < st["best_logloss"] - 1e-5:
            st.update(best_logloss=ev["logloss"], best_auc=ev["auc"], best_step=st["step"], bad=0)
            save_best()
            return False
        st["bad"] += 1
        return st["bad"] >= args.patience

    model.train()
    done = st["step"] >= total or st.get("stopped_early", False) or st.get("stopped_deadline", False)
    t_log, n_log, tok_log, s_log = time.time(), 0, 0, st["step"]
    t_ckpt = time.time()
    while not done:
        ep = st["epoch"]
        rng = np.random.default_rng(args.seed * 1000 + ep + 1)
        batches = smart_batches(ps.tot[tr_idx], eff, rng)
        start_b = st["bpos"]

        def gen(batches=batches, start=start_b):
            for bi in range(start, len(batches)):
                sb = tr_idx[batches[bi]]
                nm = math.ceil(len(sb) / args.batch)
                for k in range(nm):
                    idx = sb[k * args.batch:(k + 1) * args.batch]
                    ids, mask, tt = ps.batch(idx)
                    yield (bi, k == nm - 1, len(sb), *to_torch((ids, mask, tt, y[idx].astype(np.float32)), device))

        t_step = time.time()
        for bi, last, n_step, ids, mask, tt, yb in _prefetch(gen()):
            with amp_ctx(device, precision):
                lg = model(**model_inputs(ids, mask, tt, device)).logits.squeeze(-1)
            loss_sum = bce_sum(lg.float(), yb.to(device, non_blocking=device == "cuda"))
            loss = loss_sum / n_step          # mean over the whole optimizer-step batch
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            loss_acc += loss_sum.detach().double()
            run_n[0] += ids.shape[0]
            st["n_seen"] += ids.shape[0]
            n_log += ids.shape[0]
            tok_log += int(mask.sum())
            if not last:
                continue
            if scaler is not None:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if scaler is not None:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            st["bpos"] = bi + 1
            st["step"] += 1
            st["train_sec"] += time.time() - t_step
            t_step = time.time()
            if st["step"] % args.log_every == 0:
                dt_ = time.time() - t_log
                rate = n_log / max(dt_, 1e-9)
                step_rate = (st["step"] - s_log) / max(dt_, 1e-9)
                eta = (total - st["step"]) / max(step_rate, 1e-9)
                say(f"[{args.tag}/{args.group}] step {st['step']}/{total} loss {float(loss_acc) / max(run_n[0], 1):.4f} "
                    f"lr {sched.get_last_lr()[0]:.2e} {rate:.0f} pairs/s {tok_log / max(dt_, 1e-9):.0f} tok/s "
                    f"eta {eta / 60:.0f} min {gpu_mem()}")
                t_log, n_log, tok_log, s_log = time.time(), 0, 0, st["step"]
            stop = False
            if st["step"] % eval_every == 0 or st["step"] >= total:
                stop = do_eval()
                t_step = time.time()
                if stop:
                    say(f"[{args.tag}/{args.group}] early stop at step {st['step']} (best step {st['best_step']})")
                    st["stopped_early"] = True
            if (not stop and st["step"] < total and args.deadline and time.time() >= args.deadline
                    and st["best_step"] > 0):
                if st["last_eval_step"] != st["step"]:
                    do_eval()
                st["stopped_deadline"] = True
                stop = True
                say(f"[{args.tag}/{args.group}] time guard: deadline {clock(args.deadline)} reached, training stopped "
                    f"at step {st['step']}/{total} ({st['step'] / total:.0%} of the schedule); best step "
                    f"{st['best_step']}")
            if st["step"] >= total or stop:
                done = True
            if not done and ((args.ckpt_every and st["step"] % args.ckpt_every == 0) or (
                    args.ckpt_minutes and time.time() - t_ckpt >= args.ckpt_minutes * 60)):
                save_ckpt()
                t_ckpt = time.time()
                t_step = time.time()
            if args.stop_after and st["step"] >= args.stop_after and not done:
                save_ckpt()
                say(f"[{args.tag}/{args.group}] --stop-after {args.stop_after}: checkpoint saved, exiting "
                    f"(rerun to resume)")
                return 3
            if done:
                break
        if not done:
            st["epoch"] += 1
            st["bpos"] = 0
            if st["epoch"] >= math.ceil(args.epochs):
                done = True
                if st["last_eval_step"] != st["step"]:
                    do_eval()
                save_ckpt()
    if not (mdir / "best").exists():
        save_best()
    stats = dict(meta, steps=st["step"], best_step=st["best_step"], best_holdout_logloss=st["best_logloss"],
                 best_holdout_auc=st["best_auc"], stopped_early=st["stopped_early"],
                 stopped_deadline=st["stopped_deadline"], train_sec=round(st["train_sec"], 1),
                 train_pairs_per_s=round(st["n_seen"] / max(st["train_sec"], 1e-9), 1),
                 wall_sec=round(time.time() - t0, 1), finished=now(), **gpu_mem())
    write_json(mdir / "train_stats.json", stats)
    (mdir / "DONE").write_text(now(), encoding="utf-8")
    if not args.keep_ckpt and ck.exists():
        ck.unlink()
    say(f"[{args.tag}/{args.group}] training done: best step {st['best_step']} held-out logloss "
        f"{st['best_logloss']:.5f} auc {st['best_auc']}; {stats['train_pairs_per_s']} pairs/s; model -> {mdir / 'best'}")
    return 0


# =====================================================================================================================
# score
# =====================================================================================================================
def parse_shard(s: str) -> tuple[int, int]:
    k, n = (int(v) for v in s.split("/"))
    assert 0 <= k < n
    return k, n


def split_frame(args, split: str) -> pl.DataFrame:
    df = (pairs_scan(Path(args.data)).filter(split_filter(split, args.group))
          .select("pair_id", "a_text_id", "b_text_id", "source", "y", "y_pseudo")
          .collect().sort("pair_id"))
    if args.max_per_split:
        df = subset_by_hash(df, args.max_per_split)
    return df


def cmd_score(args) -> int:
    import torch
    mdir, sdir = run_dirs(args)
    model_dir = Path(args.model_dir) if args.model_dir else mdir / "best"
    if not (model_dir / "config.json").exists():
        say(f"ERROR: no model at {model_dir} (train first)")
        return 2
    device = pick_device(args.device)
    precision = pick_precision(args.precision, device)
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = True
    sdir.mkdir(parents=True, exist_ok=True)
    kshard, nshard = parse_shard(args.shard)
    splits = SPLITS if args.splits == "all" else tuple(s.strip() for s in args.splits.split(",") if s.strip())
    G = args.group
    # ---- plan: pairs still to score over all requested splits (for the ETA)
    todo = {}
    for split in splits:
        if (sdir / f"scores_{G}_{split}.parquet").exists() and not args.force:
            continue
        n = pairs_scan(Path(args.data)).filter(split_filter(split, G)).select(pl.len()).collect().item()
        n = min(n, args.max_per_split) if args.max_per_split else n
        nchunk = max(1, math.ceil(n / args.chunk))
        pdir = sdir / "parts" / f"{G}_{split}"
        todo[split] = sum(min(args.chunk, n - c * args.chunk) for c in range(nchunk)
                          if c % nshard == kshard and not (pdir / f"part_{c:05d}.parquet").exists())
    remaining = sum(todo.values())
    say(f"[{args.tag}/{G}] score: {remaining:,} pairs to score in {list(todo) or 'nothing'} "
        f"(infer batch {args.infer_batch}, shard {args.shard})")
    if not todo:
        return 0
    tok = load_tok(str(model_dir))
    model, cfg = load_model(str(model_dir), device)
    enc = PairEncoder(tok, args.max_len, uses_token_types(tok, cfg))
    t_all, n_all = time.time(), 0
    for split in splits:
        final = sdir / f"scores_{G}_{split}.parquet"
        if final.exists() and not args.force:
            say(f"{final} exists: kept")
            continue
        df = split_frame(args, split)
        pdir = sdir / "parts" / f"{G}_{split}"
        pdir.mkdir(parents=True, exist_ok=True)
        nchunk = max(1, math.ceil(df.height / args.chunk))
        t0 = time.time()
        n_done = 0

        def prep(df=df, pdir=pdir, nchunk=nchunk):
            """Tokenize the next chunk in a background thread while the GPU scores the current one."""
            for c in range(nchunk):
                part = pdir / f"part_{c:05d}.parquet"
                if part.exists() or c % nshard != kshard:
                    continue
                sub = df.slice(c * args.chunk, args.chunk)
                a = sub["a_text_id"].to_numpy().astype(np.int64)
                b = sub["b_text_id"].to_numpy().astype(np.int64)
                ukey, inv = np.unique((a << 32) | b, return_inverse=True)
                ps = PairSet(enc, tok, Path(args.data), (ukey >> 32).astype(np.int32),
                             (ukey & 0xFFFFFFFF).astype(np.int32))
                yield c, part, sub.select("pair_id"), ps, inv.ravel(), len(ukey)

        for c, part, sub, ps, inv, nu in _prefetch(prep(), n=1):
            lg = predict(model, ps, np.arange(nu), device, precision, args.infer_batch)[inv]
            tmp = tmp_path(part)
            pl.DataFrame({"pair_id": sub["pair_id"], "logit": pl.Series(lg, dtype=pl.Float32)}).write_parquet(tmp)
            os.replace(tmp, part)
            n_done += sub.height
            n_all += sub.height
            rate = n_all / max(time.time() - t_all, 1e-9)
            say(f"[{args.tag}/{G}] {split} part {c + 1}/{nchunk}: {sub.height:,} pairs ({nu:,} unique), "
                f"{rate:.0f} pairs/s, score {n_all:,}/{remaining:,} eta {max(0, remaining - n_all) / rate / 60:.0f} min")
            del ps
            gc.collect()
        parts = [pdir / f"part_{c:05d}.parquet" for c in range(nchunk)]
        if not all(p.exists() for p in parts):
            say(f"[{args.tag}/{G}] {split}: {sum(p.exists() for p in parts)}/{nchunk} parts present "
                f"(other shards pending)")
            continue
        sc = pl.concat([pl.read_parquet(p) for p in parts])
        out = df.select("pair_id").join(sc, on="pair_id", how="left", maintain_order="left")
        assert out.height == df.height and out["logit"].null_count() == 0
        tmp = tmp_path(final)
        out.write_parquet(tmp)
        os.replace(tmp, final)
        met = dict(split=split, group=G, tag=args.tag, model_dir=str(model_dir), pairs=df.height, time=now(),
                   pairs_per_s=round(n_done / max(time.time() - t0, 1e-9), 1) if n_done else None)
        lg = out["logit"].to_numpy()
        srcv = df["source"].to_numpy()
        for lab in ("y", "y_pseudo"):
            yv = df[lab].to_numpy()
            has = ~df[lab].is_null().to_numpy()
            if has.any():
                met[f"auc_{lab}"] = auc_safe(yv[has].astype(np.int8), lg[has])
                for s in np.unique(srcv[has]):
                    m = has & (srcv == s)
                    met[f"auc_{lab}_{s}"] = auc_safe(yv[m].astype(np.int8), lg[m])
                    met[f"n_{lab}_{s}"] = int(m.sum())
        write_json(sdir / f"metrics_{G}_{split}.json", met)
        say(f"[{args.tag}/{G}] {split}: {df.height:,} pairs -> {final} "
            f"{json.dumps({k: round(v, 5) for k, v in met.items() if 'auc' in k and v == v})}")
    return 0


# =====================================================================================================================
# check / plan / pack
# =====================================================================================================================
def work_counts(data: Path, holdout: float = 0.03, n_evals: int = 11) -> dict:
    """Pairs each (model, group) job trains / evaluates / scores (full data)."""
    rows = dict(pairs_scan(data).filter(pl.col("train_ok")).group_by("group").len().collect().iter_rows())
    fixed = sum(pairs_scan(data).filter(split_filter(s, "A")).select(pl.len()).collect().item()
                for s in ("val", "test", "synval"))
    out = {}
    for g in ("A", "B"):
        oof = pairs_scan(data).filter(split_filter("oof", g)).select(pl.len()).collect().item()
        out[g] = dict(train=int(rows[g] * (1 - holdout)), evals=int(rows[g] * holdout * n_evals), score=oof + fixed)
    return out


def cmd_check(args) -> int:
    import torch
    import transformers
    ok = True
    device = pick_device(args.device)
    precision = pick_precision(args.precision, device)
    say(f"python {sys.version.split()[0]}, torch {torch.__version__} (cuda {torch.version.cuda}), transformers "
        f"{transformers.__version__}, polars {pl.__version__}, numpy {np.__version__}")
    gpu = "cpu"
    gpu_gb = 0.0
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            say(f"  GPU {i}: {p.name}, {p.total_memory / 1e9:.1f} GB, bf16={torch.cuda.is_bf16_supported()}")
        p = torch.cuda.get_device_properties(0)
        gpu, gpu_gb = p.name, p.total_memory / 1e9
    else:
        say("  no CUDA GPU visible (CPU only)")
    say(f"  model {args.model} (tag {args.tag}), device {device}, precision {precision}")
    cj = run_root(args) / "check.json"
    if args.reuse and cj.exists():
        c = json.loads(cj.read_text(encoding="utf-8"))
        if (c.get("ok") and c.get("model") == args.model and c.get("gpu") == gpu and c.get("batch") == args.batch
                and c.get("infer_batch") == args.infer_batch):
            say(f"  check passed earlier on this GPU type ({c['time']}): {c['train_pairs_per_s']:.0f} train / "
                f"{c['score_pairs_per_s']:.0f} score pairs/s; reused (delete {cj} to redo it)")
            say("CHECK OK")
            return 0
    data = Path(args.data)
    man = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    for name, info in man["files"].items():
        f = data / name
        if not f.exists():
            say(f"  MISSING {f}")
            ok = False
            continue
        n = pl.scan_parquet(str(f)).select(pl.len()).collect().item()
        good = info.get("rows") in (None, n) and info.get("bytes") in (None, f.stat().st_size)
        ok &= good
        say(f"  {name}: {n:,} rows {'OK' if good else 'MISMATCH (manifest ' + str(info.get('rows')) + ' rows)'}")
    work = work_counts(data)
    say(f"  work per job (pairs): {work}")
    if "extra" in pairs_scan(data).collect_schema().names():   # v2: score-only extras
        xs = (pairs_scan(data).filter(pl.col("extra")).group_by("split").agg(rows=pl.len(), train_ok=pl.col("train_ok").sum())
              .sort("split").collect())
        n_bad = int(xs["train_ok"].sum())
        ok &= n_bad == 0
        say(f"  v2 extras (score-only rows): {dict(zip(xs['split'].to_list(), xs['rows'].to_list()))}, "
            f"{n_bad} marked train_ok {'OK' if n_bad == 0 else 'FAIL'}; train rows per group "
            f"{dict(pairs_scan(data).filter(pl.col('train_ok')).group_by('group').len().collect().iter_rows())} "
            f"(manifest: {man.get('train_rows_per_group')}; v1 had {man.get('v1', {}).get('pairs', '?')} pairs)")
    tok = load_tok(args.model)
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(args.model)
    for L in (args.max_len, 24):
        enc = PairEncoder(tok, L, uses_token_types(tok, cfg))
        sm = subset_by_hash(pairs_scan(data).filter(pl.col("split") == "val").select(
            "pair_id", "a_text_id", "b_text_id").collect(), args.check_pairs)
        ps = PairSet(enc, tok, data, sm["a_text_id"].to_numpy(), sm["b_text_id"].to_numpy())
        t = (pl.scan_parquet(str(data / "texts.parquet"))
             .filter(pl.col("text_id").is_in(pl.Series(np.unique(np.r_[sm["a_text_id"].to_numpy(),
                                                                         sm["b_text_id"].to_numpy()])).implode()))
             .collect())
        tx = dict(zip(t["text_id"].to_list(), t["text"].to_list()))
        a = [tx[i] for i in sm["a_text_id"].to_list()]
        b = [tx[i] for i in sm["b_text_id"].to_list()]
        ref = tok(a, b, truncation=True, max_length=L, return_token_type_ids=enc.use_tt)
        bad = 0
        for s in range(0, sm.height, 256):
            idx = np.arange(s, min(s + 256, sm.height))
            ids, mask, tt = ps.batch(idx)
            for r, i in enumerate(idx):
                n = int(mask[r].sum())
                if list(ids[r, :n]) != list(ref["input_ids"][i]):
                    bad += 1
                elif enc.use_tt and list(tt[r, :n]) != list(ref["token_type_ids"][i]):
                    bad += 1
        trunc_share = float((ps.tot >= L).mean())
        ok &= bad == 0
        say(f"  pair encoding vs tokenizer(a, b, truncation=True, max_length={L}) on {sm.height:,} val pairs: "
            f"{bad} mismatches ({trunc_share:.1%} truncated) {'OK' if bad == 0 else 'FAIL'}")
    # one forward/backward per step at the real micro-batch size (+ benchmark), then a scoring benchmark
    model, cfg = load_model(args.model, device)
    enc = PairEncoder(tok, args.max_len, uses_token_types(tok, cfg))
    npairs = max(4096, args.bench_pairs)
    sm = subset_by_hash(pairs_scan(data).filter(pl.col("train_ok")).select(
        "pair_id", "a_text_id", "b_text_id", lab=pl.coalesce("y", "y_pseudo")).collect(), npairs)
    ps = PairSet(enc, tok, data, sm["a_text_id"].to_numpy(), sm["b_text_id"].to_numpy())
    yv = sm["lab"].to_numpy().astype(np.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-6)
    bce = torch.nn.BCEWithLogitsLoss()
    model.train()
    nsteps = max(1, args.bench)
    rng = np.random.default_rng(0)
    batches = smart_batches(ps.tot[:4096], args.batch, rng)
    t0, n = None, 0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    loss = None
    for k in range(nsteps + 2):
        idx = batches[k % len(batches)]
        ids, mask, tt = to_torch(ps.batch(idx), device)
        with amp_ctx(device, precision):
            lg = model(**model_inputs(ids, mask, tt, device)).logits.squeeze(-1)
        loss = bce(lg.float(), torch.from_numpy(yv[idx]).to(device))
        loss.backward()
        if (k + 1) % args.grad_accum == 0:
            opt.step()
            opt.zero_grad(set_to_none=True)
        if k == 1:
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
        elif k > 1:
            n += len(idx)
    if device == "cuda":
        torch.cuda.synchronize()
    tr_rate = n / max(time.time() - t0, 1e-9)
    train_mem = gpu_mem()
    opt.zero_grad(set_to_none=True)
    del opt
    empty_cache(device)
    nb = min(len(yv), args.bench_pairs)
    predict(model, ps, np.arange(min(nb, 2 * args.infer_batch)), device, precision, args.infer_batch)   # warm-up
    t1 = time.time()
    ev = predict(model, ps, np.arange(nb), device, precision, args.infer_batch)
    inf_rate = nb / max(time.time() - t1, 1e-9)
    ok &= bool(np.isfinite(ev).all()) and bool(np.isfinite(loss.item()))
    say(f"  train step OK (loss {loss.item():.4f}); benchmark: {tr_rate:.0f} train pairs/s (micro-batch {args.batch}, "
        f"{nsteps} steps), {inf_rate:.0f} scoring pairs/s (batch {args.infer_batch}, {nb:,} pairs), {train_mem}")
    est = {}
    for g in ("A", "B"):
        w = work[g]
        est[g] = dict(train_sec=round(w["train"] / tr_rate + w["evals"] / inf_rate + PREP_TRAIN_SEC),
                      score_sec=round(w["score"] / inf_rate + PREP_SCORE_SEC))
    say(f"  ETA per job on this machine: train {fmt_min(est['A']['train_sec'])} (A) / "
        f"{fmt_min(est['B']['train_sec'])} (B), score {fmt_min(est['A']['score_sec'])} / "
        f"{fmt_min(est['B']['score_sec'])} (benchmark rates; steady-state GPU runs are usually a bit faster)")
    say("CHECK OK" if ok else "CHECK FAILED")
    root = run_root(args)
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "check.json", dict(
        ok=bool(ok), model=args.model, tag=args.tag, device=device, precision=precision, gpu=gpu,
        gpu_gb=round(gpu_gb, 1), batch=args.batch, grad_accum=args.grad_accum, infer_batch=args.infer_batch,
        train_pairs_per_s=round(tr_rate, 1), score_pairs_per_s=round(inf_rate, 1), work=work, est=est,
        mem=train_mem, time=now(), unix=time.time()))
    return 0 if ok else 1


def cmd_plan(args) -> int:
    """ETA + time-budget decision for one (model, group) job.
    Last line: `PLAN <run|skip> <train_deadline unix or 0> <max_steps or 0>`.  Each remaining model gets an equal
    share of the time left; if training would not fit, a fresh run gets a compressed schedule (--max-steps, full LR
    decay) and every run gets --deadline as a hard backstop."""
    root = run_root(args)
    G = args.group
    cj = root / "check.json"
    if not cj.exists():
        say(f"ETA [{args.tag}/{G}] unknown: no {cj} (run check first)")
        print("PLAN run 0 0", flush=True)
        return 0
    chk = json.loads(cj.read_text(encoding="utf-8"))
    est = chk["est"][G]
    mdir, sdir = run_dirs(args)
    train_left = 0.0
    if not (mdir / "DONE").exists():
        frac = 0.0
        lj = mdir / "ckpt" / "last.json"
        if lj.exists():
            s = json.loads(lj.read_text(encoding="utf-8"))
            frac = s["step"] / max(s.get("total") or 1, 1)
        train_left = est["train_sec"] * (1 - frac)
    left = [s for s in SPLITS if not (sdir / f"scores_{G}_{s}.parquet").exists()]
    score_left = 0.0
    if left:
        sizes = {s: pairs_scan(Path(args.data)).filter(split_filter(s, G)).select(pl.len()).collect().item()
                 for s in SPLITS}
        score_left = PREP_SCORE_SEC + (est["score_sec"] - PREP_SCORE_SEC) * sum(sizes[s] for s in left) / max(
            sum(sizes.values()), 1)
    t = time.time()
    job = train_left + score_left
    k = max(1, args.models_left)
    say(f"ETA [{args.tag}/{G}] on {chk['gpu']}: train {fmt_min(train_left)} + score {fmt_min(score_left)} = "
        f"{fmt_min(job)} -> done ~{clock(t + job)}; all {k} remaining model(s) done ~{clock(t + job * k)} "
        f"(check rates {chk['train_pairs_per_s']:.0f} train / {chk['score_pairs_per_s']:.0f} score pairs/s)")
    action, td, max_steps = "run", 0, 0
    if args.deadline:
        need_score = score_left * 1.15 + 300
        # equal share of the time left per remaining model; if this model does not fit in its share, give it the
        # share of fewer models (the earlier model wins; later ones are skipped when their turn comes)
        kk = k
        while kk > 1 and t + (args.deadline - t) / kk - need_score - t < 20 * 60:
            kk -= 1
        if kk < k:
            say(f"ETA [{args.tag}/{G}] time guard: only {kk} of the {k} remaining models fit; this one gets "
                f"1/{kk} of the time left, the last one(s) may be skipped")
        share_end = t + (args.deadline - t) / kk
        if train_left > 0:
            td = int(share_end - need_score)
            avail = td - t
            fresh = not (mdir / "ckpt" / "last.json").exists()
            if avail < 20 * 60:
                action = "skip"
                say(f"ETA [{args.tag}/{G}] SKIP: only {fmt_min(share_end - t)} of this model's time share left "
                    f"(account deadline {clock(args.deadline)}); scoring alone needs ~{fmt_min(need_score)}")
            elif train_left <= avail:
                say(f"ETA [{args.tag}/{G}] time guard: account deadline {clock(args.deadline)}, this model's share ends "
                    f"{clock(share_end)}; training must end by {clock(td)}: not expected to bind")
            elif fresh:   # compress the schedule (full LR decay) instead of cutting it
                frac = max(0.05, (avail - PREP_TRAIN_SEC) / max(est["train_sec"] - PREP_TRAIN_SEC, 1))
                max_steps = max(1, int(frac * math.ceil(chk["work"][G]["train"] / 128)))
                say(f"ETA [{args.tag}/{G}] time guard: account deadline {clock(args.deadline)}, this model's share ends "
                    f"{clock(share_end)}; training COMPRESSED to {max_steps:,} steps ({frac:.0%} of an epoch, full LR "
                    f"decay) to end by {clock(td)}")
            else:
                say(f"ETA [{args.tag}/{G}] time guard: resumed run; training stops by {clock(td)} at the latest "
                    f"(best checkpoint kept)")
        elif t + need_score > args.deadline:
            say(f"ETA [{args.tag}/{G}] WARNING: scoring may not finish before the deadline {clock(args.deadline)}")
    print(f"PLAN {action} {td} {max_steps}", flush=True)
    return 0


def zip_info(root: Path, groups: list[str], args) -> dict:
    data = Path(args.data)
    man = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    info = dict(tag=root.name, groups=groups, created=now(), data_built=man.get("built"), data_pairs=man.get("pairs"),
                data_version=man.get("version", 1), data_package=man.get("package", "cloud_ce_xl"),
                data_extra_rows=man.get("extra", {}).get("rows", 0))
    for g in groups:
        rm = root / f"model_{g}" / "run_meta.json"
        if rm.exists():
            info[f"model_{g}"] = json.loads(rm.read_text(encoding="utf-8")).get("model")
        ts = root / f"model_{g}" / "train_stats.json"
        if ts.exists():
            s = json.loads(ts.read_text(encoding="utf-8"))
            info[f"train_{g}"] = {k: s.get(k) for k in ("steps", "total_steps", "best_step", "best_holdout_logloss",
                                                          "best_holdout_auc", "stopped_early", "stopped_deadline",
                                                          "train_pairs_per_s", "wall_sec")}
    return info


def cmd_pack(args) -> int:
    root = run_root(args)
    groups = [args.group] if args.group else ["A", "B"]
    gname = args.group or "AB"
    dst = Path(args.pack_to) if args.pack_to else HERE / f"results_{args.tag}_{gname}.zip"
    files, rows = [], {}
    for g in groups:
        for s in SPLITS:
            f = root / "scores" / f"scores_{g}_{s}.parquet"
            if f.exists():
                files.append(f)
                rows[f"scores_{g}_{s}"] = pl.scan_parquet(str(f)).select(pl.len()).collect().item()
        files += sorted((root / "scores").glob(f"metrics_{g}_*.json"))
        for n in ("train_stats.json", "train_log.jsonl", "run_meta.json", "best/best.json", "DONE"):
            f = root / f"model_{g}" / n
            if f.exists():
                files.append(f)
        if args.with_weights and (root / f"model_{g}" / "best").exists():
            files += sorted(p for p in (root / f"model_{g}" / "best").rglob("*") if p.is_file() and p.name != "best.json")
    if (root / "check.json").exists():
        files.append(root / "check.json")
    logs = []
    if (HERE / "logs").exists():
        for g in groups:
            logs += sorted((HERE / "logs").glob(f"{args.tag}_{g}_*.log")) + sorted((HERE / "logs").glob(f"run_{g}.log"))
    miss = [f"scores_{g}_{s}" for g in groups for s in SPLITS if f"scores_{g}_{s}" not in rows]
    # a score file only counts when it has every row of its split (a --max-per-split smoke run is NOT complete)
    expected = {f"scores_{g}_{s}": pairs_scan(Path(args.data)).filter(split_filter(s, g)).select(pl.len()).collect().item()
                for g in groups for s in SPLITS}
    short = [k for k, n in rows.items() if n != expected[k]]
    miss += [f"{k}(rows {rows[k]:,} of {expected[k]:,})" for k in short]
    info = zip_info(root, groups, args)
    info.update(complete=not miss, missing=miss, score_rows=rows, expected_rows=expected,
                with_weights=bool(args.with_weights))
    tmp = dst.with_name(dst.name + ".tmp")
    # archive layout <tag>/scores/..., <tag>/model_<G>/..., <tag>/logs/..., <tag>/results_<G>.json
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as z:
        for f in files:
            z.write(f, f.relative_to(root.parent).as_posix())
        for f in logs:
            z.write(f, f"{root.name}/logs/{f.name}")
        z.writestr(f"{root.name}/results_{gname}.json", json.dumps(info, indent=1, default=str))
    os.replace(tmp, dst)
    import hashlib
    h = hashlib.sha256()
    with open(dst, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 24), b""):
            h.update(blk)
    say(f"packed {len(files) + len(logs) + 1} files -> {dst} ({dst.stat().st_size / 1e6:.1f} MB, sha256 "
        f"{h.hexdigest()[:16]}...): " + ("COMPLETE (4 score files per group)" if not miss else f"INCOMPLETE, missing {miss}"))
    return 0 if not miss else 1


# =====================================================================================================================
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--model", default=os.environ.get("CE_MODEL", DEFAULT_MODEL),
                       help="xlmr | e5 | xlmr-base | any HF name or local dir (default xlmr)")
        p.add_argument("--data", default=str(HERE / "data"))
        p.add_argument("--out", default=str(HERE / "runs"))
        p.add_argument("--tag", default="", help="run name used in all output paths (default: the alias, or the "
                                                 "model basename)")
        p.add_argument("--device", default="auto", help="auto | cuda | cpu")
        p.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
        p.add_argument("--max-len", type=int, default=128)
        p.add_argument("--infer-batch", type=int, default=512)
        p.add_argument("--threads", type=int, default=int(os.environ.get("CE_THREADS", "0")))
        p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("train")
    common(p)
    p.add_argument("--group", required=True, choices=["A", "B"])
    p.add_argument("--batch", type=int, default=128, help="micro-batch size (pairs)")
    p.add_argument("--grad-accum", type=int, default=1, help="micro-batches per optimizer step")
    p.add_argument("--lr", type=float, default=0.0, help="default 1e-5 for *large* models, else 2e-5")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup", type=float, default=0.05)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=0, help="cap on optimizer steps (0 = 1 full epoch)")
    p.add_argument("--holdout", type=float, default=0.03, help="share of training queries held out")
    p.add_argument("--eval-every", type=float, default=0.1, help="held-out evaluation every this share of an epoch")
    p.add_argument("--eval-every-steps", type=int, default=0)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--ckpt-minutes", type=float, default=10.0, help="minutes between resume checkpoints")
    p.add_argument("--ckpt-every", type=int, default=0, help="also checkpoint every N optimizer steps (0 = off)")
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--deadline", type=float, default=0.0, help="unix time: stop training by then (best kept)")
    p.add_argument("--no-pseudo", action="store_true", help="exclude pseudo-labelled real test-France pairs")
    p.add_argument("--no-syn", action="store_true", help="exclude synthetic-France pairs")
    p.add_argument("--max-train", type=int, default=0, help="smoke: use only this many training pairs")
    p.add_argument("--fresh", action="store_true", help="ignore an existing resume checkpoint")
    p.add_argument("--force", action="store_true", help="retrain even if DONE exists")
    p.add_argument("--keep-ckpt", action="store_true", help="keep ckpt/last.pt after training")
    p.add_argument("--stop-after", type=int, default=0, help="debug: checkpoint and exit after this many steps")

    p = sub.add_parser("score")
    common(p)
    p.add_argument("--group", required=True, choices=["A", "B"])
    p.add_argument("--splits", default="all", help="comma list of oof,val,test,synval or 'all'")
    p.add_argument("--model-dir", default="", help="default <out>/<tag>/model_<group>/best")
    p.add_argument("--chunk", type=int, default=1_000_000, help="pairs per resumable part file")
    p.add_argument("--shard", default="0/1", help="k/n: score only parts c with c %% n == k (multi-GPU)")
    p.add_argument("--max-per-split", type=int, default=0, help="smoke: score only this many pairs per split")
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("check")
    common(p)
    p.add_argument("--batch", type=int, default=128, help="training micro-batch to benchmark")
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--bench", type=int, default=20, help="timed training micro-batches")
    p.add_argument("--bench-pairs", type=int, default=16384, help="pairs in the scoring benchmark")
    p.add_argument("--check-pairs", type=int, default=2000)
    p.add_argument("--reuse", action="store_true", help="skip if runs/<tag>/check.json passed for this model, GPU "
                                                        "type and batch sizes")

    p = sub.add_parser("plan")
    common(p)
    p.add_argument("--group", required=True, choices=["A", "B"])
    p.add_argument("--deadline", type=float, default=0.0)
    p.add_argument("--models-left", type=int, default=1, help="models still to run on this account incl. this one")

    p = sub.add_parser("pack")
    common(p)
    p.add_argument("--group", default="", choices=["", "A", "B"], help="pack one group (default both)")
    p.add_argument("--pack-to", default="")
    p.add_argument("--with-weights", action="store_true", help="also pack model_<G>/best (2.24 GB per model)")

    args = ap.parse_args(argv)
    resolve_model(args)
    return {"train": cmd_train, "score": cmd_score, "check": cmd_check, "plan": cmd_plan,
            "pack": cmd_pack}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
