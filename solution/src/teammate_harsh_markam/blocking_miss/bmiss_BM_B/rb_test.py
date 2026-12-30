"""BM_A test step: score test proposals pf_test_<c>.parquet (+ ce_test_<c>.parquet when the model uses CE) with the
5 bagged models rbm_<tag>_<i>.txt (feature list rbm_<tag>_feats.json); CE models: mean of the predictions with
ce := ce1 and ce := ce2 (exactly as on val).  -> rbp_test_<tag>_<c>.parquet (s1_id, rec_id, rbp)
  python rb_test.py <tag>
"""
import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import json
import os
import sys
os.environ.setdefault("POLARS_MAX_THREADS", "8")
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

O = os.environ.get("RB_OUT", _TM_ROOT + "/bmiss/BM_A/")
K = ["s1_id", "rec_id"]


def main(tag):
    feats = json.load(open(O + f"rbm_{tag}_feats.json"))
    models = [lgb.Booster(model_file=O + f"rbm_{tag}_{i}.txt") for i in range(5)]
    for c in os.environ.get("RB_CTRY", "US,India").split(","):
        x = pl.read_parquet(O + f"pf_test_{c}.parquet").with_columns(is_in=pl.lit(int(c == "India"), pl.Int8))
        if "ce" in feats:
            x = x.join(pl.read_parquet(O + f"ce_test_{c}.parquet"), on=K, how="inner")  # CE-scored (prefiltered) rows only
            assert x["ce1"].null_count() == 0 and x["ce2"].null_count() == 0
            Xs = [x.with_columns(ce=pl.col(f"ce{k}")).select(feats).to_numpy().astype(np.float32) for k in (1, 2)]
        else:
            Xs = [x.select(feats).to_numpy().astype(np.float32)]
        rp = np.zeros(x.height)
        for m in models:
            rp += np.mean([m.predict(X) for X in Xs], axis=0) / len(models)
        o = x.select(K).with_columns(rbp=pl.Series(rp))
        o.write_parquet(O + f"rbp_test_{tag}_{c}.parquet")
        q = np.quantile(rp, [0.5, 0.9, 0.99, 0.999])
        print(f"{c}: {o.height:,} proposals; rbp q50/90/99/99.9 {q.round(4).tolist()}; >=0.5 {(rp >= 0.5).sum():,} "
              f">=0.75 {(rp >= 0.75).sum():,}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
