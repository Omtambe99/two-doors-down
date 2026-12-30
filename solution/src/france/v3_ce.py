"""France v3, step 1: cross-encoder scores `ce` for the kept pairs of the synthetic France universes.

  python -m src.france.v3_ce check          # re-score 50K real test France pairs, compare with ce_test_France.parquet
  python -m src.france.v3_ce score FR_v2 FR_b1

Model: the FULL cross-encoder data_cache/ce/model_full (fine-tuned on real training folds 1-4 only; it never saw a
synthetic record, so these scores are honest for training AND val rows of the synthetic universes).
Text: exactly src/v1/ce_features.text_frames (raw business_name + " | " + business_address, via _txt()), pointed at the
universe's own test_s1 / test_s2 / test_s3.parquet by setting ce_features.CACHE to the synthetic dir for the call.
Pairs: every kept pair of data_cache/fr/ovh/syn_<tag>/rows.parquet (all folds: training folds 1-4 + val fold 0).
Scoring: ce_features.tokenize + predict_packed with the default batch (512), 100K-pair chunks tokenized in the main
thread (score_main_thread; score_pairs' background tokenization stalled on this shared GPU, see its docstring).
Output: data_cache/fr/v3/ce_syn_<tag>.parquet (s1_id, rec_id, ce, ce_gap_q), ce_gap_q = max ce among the query's kept
pairs minus the pair's ce (as src/v1/ce_oof_full.py).  Resumable per tag (an existing file is kept).
Log: eda_outputs/08_france_v3.log; numbers: data_cache/fr/v3/ce_results.json (a separate file so this GPU job never
races the training process on eda_outputs/08_france_v3_results.json).
"""
from __future__ import annotations

from src.v1 import ce_features as CEF  # noqa: I001  (thread / HF env first)

import gc  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

ROOT = CEF.ROOT
V3 = ROOT / "data_cache" / "fr" / "v3"
V3.mkdir(parents=True, exist_ok=True)
OVH = ROOT / "data_cache" / "fr" / "ovh"
CEF.LOG = ROOT / "eda_outputs" / "08_france_v3.log"
CEF.RES = V3 / "ce_results.json"
K = ["s1_id", "rec_id"]
_CACHE0 = CEF.CACHE


def syn_text_frames(tag: str):
    CEF.CACHE = OVH / f"syn_{tag}"
    try:
        return CEF.text_frames("test")
    finally:
        CEF.CACHE = _CACHE0


def predict_packed_lowmem(model, flat: np.ndarray, offs: np.ndarray, batch: int, every: int = 16) -> np.ndarray:
    """= ce_features.predict_packed (same length-sorted batches, pad_batch, bf16 autocast, logits) run synchronously,
    with torch.cuda.empty_cache() every `every` batches.  Measured here: the caching allocator's reserved memory grows
    by ~0.2 GB per new padded length (0.8 GB at L 31 -> 4.8 GB at L 65 on 100K pairs), which on the shared 12 GB GPU
    (CE training job ~5.5 GB) pushes the process into WDDM system-memory spill and stalls it."""
    import torch
    n = len(offs) - 1
    lens = offs[1:] - offs[:-1]
    order = np.argsort(lens, kind="stable")
    out = np.empty(n, np.float32)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for bi, i in enumerate(range(0, n, batch)):
            idx = order[i:i + batch]
            ids, mask = CEF.pad_batch(flat, offs, idx)
            lg = model(input_ids=torch.from_numpy(ids).to("cuda"),
                       attention_mask=torch.from_numpy(mask).to("cuda")).logits.squeeze(-1)
            out[idx] = lg.float().cpu().numpy()
            if bi % every == every - 1:
                torch.cuda.empty_cache()
    torch.cuda.empty_cache()
    return out


def score_main_thread(model, tok, a: list[str], b: list[str], chunk: int = 100_000, tag: str = ""):
    """= ce_features.score_pairs (same tokenize / predict_packed / BATCH_INFER) with the tokenization in the MAIN
    thread: score_pairs' background-thread tokenization stalled twice here (>10 min on 50K-400K pairs, ~1 core busy,
    no progress) while the GPU was shared with the CE training job; a 20K-pair call went through (3.8K pairs/s)."""
    import time
    n = len(a)
    out = np.empty(n, np.float32)
    t0 = time.time()
    for i in range(0, n, chunk):
        flat, offs = CEF.tokenize(tok, a[i:i + chunk], b[i:i + chunk])
        out[i:i + len(offs) - 1] = predict_packed_lowmem(model, flat, offs, CEF.BATCH_INFER)
        CEF.say(f"  {tag} scored {min(i + chunk, n):,}/{n:,} ({min(i + chunk, n) / (time.time() - t0):.0f} pairs/s)")
    sec = time.time() - t0
    return out, dict(pairs=n, sec=round(sec, 1), pairs_per_s=round(n / max(sec, 1e-9)))


def check(n: int = 50_000):
    with CEF.Run(f"python -m src.france.v3_ce check: full CE model re-scores {n:,} real test France pairs; compare "
                 f"with data_cache/ce/ce_test_France.parquet") as r:
        te = pl.read_parquet(CEF.CE / "ce_test_France.parquet").sample(n, seed=0)
        x = CEF.attach_text(te.select(K), "test")
        model = CEF.load_model(CEF.CE / "model_full")
        tok = CEF.load_tokenizer()
        sc, inf = CEF.score_pairs(model, tok, x["a"].to_list(), x["b"].to_list(), tag="check")
        d = np.abs(sc - te["ce"].to_numpy())
        r.nums.update(pairs=n, max_abs_diff=float(d.max()), mean_abs_diff=float(d.mean()),
                      share_diff_gt_0p1=float((d > 0.1).mean()), corr=float(np.corrcoef(sc, te["ce"].to_numpy())[0, 1]),
                      pairs_per_s=inf["pairs_per_s"])
        CEF.res_set(["check"], dict(r.nums))
        CEF.free_model(model)


def score(tags: list[str]):
    from sklearn.metrics import roc_auc_score
    model = tok = None
    for tag in tags:
        out = V3 / f"ce_syn_{tag}.parquet"
        if out.exists():
            CEF.say(f"{out} exists: kept")
            continue
        with CEF.Run(f"python -m src.france.v3_ce score {tag}: full CE model on every kept pair of syn_{tag} "
                     f"(folds 0-4) -> data_cache/fr/v3/ce_syn_{tag}.parquet (ce, ce_gap_q)") as r:
            if model is None:
                model = CEF.load_model(CEF.CE / "model_full")
                tok = CEF.load_tokenizer()
            rows = pl.read_parquet(OVH / f"syn_{tag}" / "rows.parquet", columns=K + ["y", "fold"])
            assert rows.select(K).unique().height == rows.height
            x = CEF.attach_text(rows.select(K), "test", syn_text_frames(tag))
            sc, inf = score_main_thread(model, tok, x["a"].to_list(), x["b"].to_list(), tag=tag)
            del x
            gc.collect()
            o = rows.with_columns(ce=pl.Series(sc, dtype=pl.Float32)).with_columns(
                ce_gap_q=(pl.col("ce").max().over("s1_id") - pl.col("ce")).cast(pl.Float32))
            assert o["ce"].null_count() == 0 and int(o["ce"].is_nan().sum()) == 0
            o.select(K + ["ce", "ce_gap_q"]).write_parquet(out)
            y = o["y"].to_numpy()
            v = (o["fold"] == 0).to_numpy()
            r.nums.update(pairs=o.height, queries=o["s1_id"].n_unique(), pairs_per_s=inf["pairs_per_s"],
                          auc_all=float(roc_auc_score(y, o["ce"].to_numpy())),
                          auc_val_fold0=float(roc_auc_score(y[v], o["ce"].to_numpy()[v])),
                          mean_ce_pos=float(o.filter(pl.col("y") == 1)["ce"].mean()),
                          mean_ce_neg=float(o.filter(pl.col("y") == 0)["ce"].mean()))
            r.outs.append(f"data_cache/fr/v3/ce_syn_{tag}.parquet")
            CEF.res_set(["syn", tag], dict(r.nums))
    if model is not None:
        CEF.free_model(model)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    elif sys.argv[1] == "score":
        score(sys.argv[2:])
    else:
        raise SystemExit(f"unknown stage {sys.argv[1]}")
