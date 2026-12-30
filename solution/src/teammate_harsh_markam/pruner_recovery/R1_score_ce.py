"""R1 step 2a (GPU): MiniLM cross-encoder logits for the extra pairs, out-of-fold only.

val extras (fold 0): model_fold1 AND model_fold2 (both out-of-fold for fold 0) -> ce1, ce2
train extras      : fold-1 rows with model_fold1 (trained on folds 2-4), fold-2 rows with model_fold2 (folds 1,3,4) -> ce
text = raw "business_name | business_address" (S1 first), exactly as the models were trained.
  run from ce_run:  python <this file> [--split val|tr]   -> ce_val.parquet (s1_id, rec_id, ce1, ce2), ce_tr.parquet (s1_id, rec_id, ce)
"""
import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import os
import sys
sys.path.insert(0, _TM_ROOT + "/ce_run")
os.environ.setdefault("HF_HOME", _TM_ROOT + "/ce_run/hf_cache")
from src.v1 import ce_features as CEF  # noqa: E402

import gc  # noqa: E402
import polars as pl  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

R1 = _TM_ROOT + "/recovery/R1/"
M = _TM_ROOT + "/ce_run/ce2_models/"
K = ["s1_id", "rec_id"]


def texts(pairs, split):
    x = CEF.attach_text(pairs.select(K), split)
    return x["a"].to_list(), x["b"].to_list()


def main(which):
    frames = CEF.text_frames("train")
    if "val" in which:
        v = pl.read_parquet(R1 + "extras_val.parquet", columns=K)
        x = CEF.attach_text(v, "train", frames)
        a, b = x["a"].to_list(), x["b"].to_list()
        del x
        out = v
        for k in (1, 2):
            model = CEF.load_model(M + f"model_fold{k}")
            tok = AutoTokenizer.from_pretrained(M + f"model_fold{k}")
            sc, inf = CEF.score_pairs(model, tok, a, b, tag=f"val f{k}")
            print(inf, flush=True)
            out = out.with_columns(pl.Series(f"ce{k}", sc))
            CEF.free_model(model)
            gc.collect()
        out.write_parquet(R1 + "ce_val.parquet")
        del a, b
    if "tr" in which:
        t = pl.read_parquet(R1 + "extras_tr.parquet", columns=K + ["fold"]).filter(pl.col("fold").is_in([1, 2]))
        parts = []
        for k in (1, 2):
            tk = t.filter(pl.col("fold") == k).select(K)
            x = CEF.attach_text(tk, "train", frames)
            model = CEF.load_model(M + f"model_fold{k}")
            tok = AutoTokenizer.from_pretrained(M + f"model_fold{k}")
            sc, inf = CEF.score_pairs(model, tok, x["a"].to_list(), x["b"].to_list(), tag=f"tr fold{k}")
            print(inf, flush=True)
            parts.append(tk.with_columns(pl.Series("ce", sc)))
            CEF.free_model(model)
            gc.collect()
        pl.concat(parts).write_parquet(R1 + "ce_tr.parquet")


if __name__ == "__main__":
    main(sys.argv[1:] or ["tr", "val"])
