"""BM_A step 2c (GPU): MiniLM cross-encoder logits for the proposals, out-of-fold only.
val/train (split 'train'): fold-0 proposals -> ce1 (model_fold1) and ce2 (model_fold2); fold-1 proposals -> ce1 only;
fold-2 proposals -> ce2 only (the other column null).  test: ce1 and ce2 for every proposal with no-CE score rn >= 0.001 (rbp_test_noce_<c>).
text = raw "business_name | business_address" via ce_run/src/v1/ce_features (exactly as the models were trained).
  run from ce_run:  python rb_ce.py val|test_US|test_India  -> ce_props.parquet / ce_<u>.parquet (s1_id, rec_id, ce1, ce2)
"""
import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import os, sys, gc
sys.path.insert(0, _TM_ROOT + "/ce_run")
os.environ.setdefault("HF_HOME", _TM_ROOT + "/ce_run/hf_cache")
from src.v1 import ce_features as CEF  # noqa: E402
import polars as pl  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

O = os.environ.get("RB_OUT", _TM_ROOT + "/bmiss/BM_A/")
D = _TM_ROOT + "/ber_stage3/data/"
M = _TM_ROOT + "/ce_run/ce2_models/"
K = ["s1_id", "rec_id"]


def score(pairs, split, k, frames):
    x = CEF.attach_text(pairs.select(K), split, frames)
    model = CEF.load_model(M + f"model_fold{k}")
    tok = AutoTokenizer.from_pretrained(M + f"model_fold{k}")
    sc, inf = CEF.score_pairs(model, tok, x["a"].to_list(), x["b"].to_list(), tag=f"{split} f{k}")
    CEF.free_model(model)
    gc.collect()
    return pairs.select(K).with_columns(pl.Series(f"ce{k}", sc))


def main(which):
    if which == "val":
        frames = CEF.text_frames("train")
        spl = pl.read_parquet(D + "val_split_s1_ids.parquet", columns=["s1_id", "fold"])
        p = pl.concat([pl.read_parquet(O + f"pf_{u}.parquet", columns=K) for u in ("IN", "US_A", "US_B")]).join(spl, on="s1_id")
        prev = None
        if os.environ.get("RB_CE_REUSE"):  # reuse logits already computed for the same pairs (pair-independent)
            prev = pl.read_parquet(os.environ["RB_CE_REUSE"])
            p_all = p
            p = p.join(prev.select(K), on=K, how="anti")
            print(f"reuse {p_all.height - p.height:,} pairs, score {p.height:,}", flush=True)
        out = []
        for k in (1, 2):
            sub = p.filter(pl.col("fold").is_in([0, k]))
            out.append(score(sub, "train", k, frames))
        o = p.select(K).join(out[0], on=K, how="left").join(out[1], on=K, how="left")
        if prev is not None:
            o = pl.concat([prev.join(p_all.select(K), on=K, how="semi"), o])
            assert o.height == p_all.height
        o.write_parquet(O + "ce_props.parquet")
    else:
        frames = CEF.text_frames("test")
        p = pl.read_parquet(O + f"pf_{which}.parquet", columns=K)
        # prefilter: only proposals with no-CE score rn >= 0.001 (rbp_test_noce_<c>, from rb_test.py noce) are CE-scored
        rn = pl.read_parquet(O + f"rbp_test_noce_{which[5:]}.parquet").filter(pl.col("rbp") >= 0.001).select(K)
        p = p.join(rn, on=K, how="semi")
        a, b = score(p, "test", 1, frames), score(p, "test", 2, frames)
        o = p.join(a, on=K, how="left").join(b, on=K, how="left")
        o.write_parquet(O + f"ce_{which}.parquet")
    print(which, o.height, o.null_count(), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
