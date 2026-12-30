"""R1 test step 4a (GPU): MiniLM model_fold1 + model_fold2 logits (ce1, ce2) for the filtered test extras xt_test_<c>.parquet.
  run: python score_ce_test.py   -> ce_test_<c>.parquet (s1_id, rec_id, ce1, ce2)"""
import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import os
import sys
sys.path.insert(0, _TM_ROOT + "/ce_run")
os.environ.setdefault("HF_HOME", _TM_ROOT + "/ce_run/hf_cache")
from src.v1 import ce_features as CEF  # noqa: E402
import polars as pl  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

R1 = _TM_ROOT + "/recovery/B1/"  # B1: copy of R1 score_ce_test.py, only this path changed
M = _TM_ROOT + "/ce_run/ce2_models/"
K = ["s1_id", "rec_id"]
frames = CEF.text_frames("test")
for c in ("US", "India"):
    v = pl.read_parquet(R1 + f"xt_test_{c}.parquet", columns=K)
    x = CEF.attach_text(v, "test", frames)
    for k in (1, 2):
        model = CEF.load_model(M + f"model_fold{k}")
        tok = AutoTokenizer.from_pretrained(M + f"model_fold{k}")
        sc, inf = CEF.score_pairs(model, tok, x["a"].to_list(), x["b"].to_list(), tag=f"test {c} f{k}")
        v = v.with_columns(pl.Series(f"ce{k}", sc))
        CEF.free_model(model)
    v.write_parquet(R1 + f"ce_test_{c}.parquet")
    print(c, v.height, flush=True)
