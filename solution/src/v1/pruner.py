"""v1.1 candidate pruner: a learned candidate-generation stage that runs on blocking-time signals only.

Position in the pipeline (src/baseline_v11.py):
    blocking union (A1 DEFAULT_CONFIG, src/v1/candidates.py)
      -> blocking-time context over the FULL union (src/baseline_v1.build_context: M5 cosines, ranks, gaps, in-degree,
         method bits, pass scores/ranks)
      -> + cheap equality flags computed here (integer-code comparisons, no string similarity)
      -> PRUNER (this module): LightGBM (adopted: 600 trees x 63 leaves) on blocking-time features only
      -> keep rule: top-1 by pruner probability always, then pairs with prob >= thr, at most `cap` per S1
      -> ONLY the kept pairs get the expensive pair features (rapidfuzz etc.), stage 1 and stage 2.

Base features (FEATS, 28 = the list measured in eda_outputs/05_candidate_budget.py):
  * CTX_FEATS (23) = blocking outputs, computed by baseline_v1.build_context over ALL candidate pairs of the universe
    (val) / country (test): cos_name, cos_addr, bs (= M5's score for every pair), rank_q, bs_gap_q, cn_gap_q,
    ca_gap_q, q_ncand, rank_r, bs_gap_r, r_indeg_rel, m_addr_exact, m_tfidf_addr, m_tfidf_name_addr, m_token_idf,
    rk_na, na_null, s_tok, rk_tok, tok_rel, s_ta, rk_ta, s_ae.
  * EQ_FEATS (5) = cheap per-entity key comparisons, computed here from integer codes (one dictionary per key over
    the S1 + pool values, then one int compare per pair):
        hn           0 missing / 1 equal / 2 conflict on the norm-cache house_number (the M2 blocking key)
        x_nkey_eq    1 iff the improved name keys (normx name_key, the M1 key) are equal and non-empty
        street_eq    0 missing / 1 equal / 2 conflict on normx street_core (the M2 blocking key)
        r_addr_empty record address empty (norm cache)
        r_oov_flag   record's raw name has >= 1 Indic out-of-vocabulary token (normx indic_oov; the OOV guard that
                     must travel with the translit-improved names, protocol rule 5)
    They are bit-identical to the columns of the same names that baseline_v1 computes with the expensive feature
    code (checked by baseline_v11 --stages prune on every cached row).
  No rapidfuzz / fuzzy name or address similarity, no stage-1 output, no country, no record identity.

ADOPTED for v1.1 (FEATS_V11, 34 features, PARAMS_V11 / ROUNDS_V11 = 600 trees x 63 leaves, lr 0.05): FEATS plus
  * FREQ_FEATS (4): q_s1freq, q_poolfreq, r_s1freq, r_poolfreq = counts of the S1's / record's v0 name key among all
    S1 and all pool records of the universe / country (build_context output; label-free group-by counts)
  * EXTRA_EQ (2): state, city = 0 missing / 1 equal / 2 conflict on the normalized state_code / city (integer codes)
  Chosen by baseline_v11 --stages prune_ablation on OUT-OF-FOLD predictions of the training folds only (no fold 0):
  at ~5 kept candidates per S1 the F0.5 ceiling is 0.9956 vs 0.9950 for the 28-feature 200x31 model of
  eda_outputs/05_candidate_budget.py (eda_outputs/05b_pruner_ablation.csv).

Training (protocol): only train-role queries (folds 1-4).  Because the matcher's training rows are pruned by it, the
pruner is cross-fitted: model k (k = 1..4) is trained on the training queries of the three other training folds and
prunes fold k; the model trained on all of folds 1-4 prunes fold 0 (val) and test.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CACHE = ROOT / "data_cache"
V1 = CACHE / "v1"
N_THREADS = int(os.environ.get("V11_THREADS", "16"))

CTX_FEATS = ["cos_name", "cos_addr", "bs", "rank_q", "bs_gap_q", "cn_gap_q", "ca_gap_q", "q_ncand", "rank_r",
             "bs_gap_r", "r_indeg_rel", "m_addr_exact", "m_tfidf_addr", "m_tfidf_name_addr", "m_token_idf", "rk_na",
             "na_null", "s_tok", "rk_tok", "tok_rel", "s_ta", "rk_ta", "s_ae"]
EQ_FEATS = ["hn", "x_nkey_eq", "street_eq", "r_addr_empty", "r_oov_flag"]
FEATS = CTX_FEATS + EQ_FEATS
# candidate extensions tried in the ablation (baseline_v11 --stages prune_ablation), all blocking-time / counts / eq:
FREQ_FEATS = ["q_s1freq", "q_poolfreq", "r_s1freq", "r_poolfreq"]   # name-key frequencies (build_context output)
EXTRA_EQ = ["state", "city"]                                          # 0/1/2 equality of state_code / city
ALL_EQ = EQ_FEATS + EXTRA_EQ

PARAMS = dict(objective="binary", learning_rate=0.1, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.9,
              bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=0)
ROUNDS = 200
# adopted v1.1 configuration (see module docstring)
FEATS_V11 = FEATS + FREQ_FEATS + EXTRA_EQ
PARAMS_V11 = dict(num_leaves=63, learning_rate=0.05)   # overrides of PARAMS
ROUNDS_V11 = 600
CAP = 10

# per-entity key columns: from the baseline_v0 frames (norm cache) and from normx
KEYS_NORM = ["house_number", "addr_empty", "state_code", "city"]
KEYS_X = ["name_key", "street_core", "indic_oov"]


# ---------------------------------------------------------------------------------------------------------------------
# cheap equality features
# ---------------------------------------------------------------------------------------------------------------------
def attach_keys(df: pl.DataFrame, split: str, srcs: tuple[str, ...]) -> pl.DataFrame:
    """Add normx name_key, street_core, indic_oov to a frame with entity_id (row order kept)."""
    nx = pl.concat([pl.read_parquet(V1 / f"normx_{split}_{s}.parquet", columns=["entity_id"] + KEYS_X) for s in srcs])
    nx = nx.rename({c: f"k_{c}" for c in KEYS_X})
    out = df.join(nx, on="entity_id", how="left", maintain_order="left")
    assert out.height == df.height and out["entity_id"].equals(df["entity_id"]), "normx key join changed rows"
    return out


def _codes(a: pl.Series, b: pl.Series, empty_is_missing: bool) -> tuple[np.ndarray, np.ndarray]:
    """Shared integer dictionary over the values of a and b; -1 = missing (null, or '' if empty_is_missing)."""
    a, b = a.cast(pl.String), b.cast(pl.String)
    if empty_is_missing:
        a = pl.select(pl.when(a == "").then(None).otherwise(a)).to_series()
        b = pl.select(pl.when(b == "").then(None).otherwise(b)).to_series()
    u = pl.concat([a, b]).drop_nulls().unique().sort()
    m = pl.DataFrame({"k": u, "c": pl.int_range(0, len(u), eager=True, dtype=pl.Int32)})
    ca = a.to_frame("k").join(m, on="k", how="left", maintain_order="left")["c"].fill_null(-1).to_numpy()
    cb = b.to_frame("k").join(m, on="k", how="left", maintain_order="left")["c"].fill_null(-1).to_numpy()
    return ca.astype(np.int32), cb.astype(np.int32)


@dataclass
class Codes:
    """Per-entity integer codes (S1 side indexed by q, pool side by r)."""
    q_hn: np.ndarray
    r_hn: np.ndarray
    q_nk: np.ndarray
    r_nk: np.ndarray
    q_sc: np.ndarray
    r_sc: np.ndarray
    q_st: np.ndarray
    r_st: np.ndarray
    q_ci: np.ndarray
    r_ci: np.ndarray
    r_empty: np.ndarray
    r_oov: np.ndarray


def encode(s1: pl.DataFrame, pool: pl.DataFrame) -> Codes:
    """s1 / pool: frames whose row i has q = i / r = i (baseline_v1.frames_*), with KEYS_NORM + attach_keys columns."""
    assert (s1["q"].to_numpy() == np.arange(s1.height)).all() and (pool["r"].to_numpy() == np.arange(pool.height)).all()
    q_hn, r_hn = _codes(s1["house_number"], pool["house_number"], True)      # baseline_v0._cat3: '' is missing
    q_nk, r_nk = _codes(s1["k_name_key"], pool["k_name_key"], True)          # features: equal & non-empty
    q_sc, r_sc = _codes(s1["k_street_core"], pool["k_street_core"], False)   # features: null is missing
    q_st, r_st = _codes(s1["state_code"], pool["state_code"], True)
    q_ci, r_ci = _codes(s1["city"], pool["city"], True)
    return Codes(q_hn, r_hn, q_nk, r_nk, q_sc, r_sc, q_st, r_st, q_ci, r_ci,
                 r_empty=pool["addr_empty"].fill_null(False).cast(pl.Int8).to_numpy(),
                 r_oov=(pool["k_indic_oov"].fill_null(0) > 0).cast(pl.Int8).to_numpy())


def _cat3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.where((a < 0) | (b < 0), 0, np.where(a == b, 1, 2)).astype(np.int8)


def eq_features(q: np.ndarray, r: np.ndarray, k: Codes, names=ALL_EQ) -> dict[str, np.ndarray]:
    """Cheap equality features for pairs (q[i], r[i])."""
    out = {}
    for n in names:
        if n == "hn":
            out[n] = _cat3(k.q_hn[q], k.r_hn[r])
        elif n == "x_nkey_eq":
            a = k.q_nk[q]
            out[n] = ((a >= 0) & (a == k.r_nk[r])).astype(np.int8)
        elif n == "street_eq":
            out[n] = _cat3(k.q_sc[q], k.r_sc[r])
        elif n == "r_addr_empty":
            out[n] = k.r_empty[r]
        elif n == "r_oov_flag":
            out[n] = k.r_oov[r]
        elif n == "state":
            out[n] = _cat3(k.q_st[q], k.r_st[r])
        elif n == "city":
            out[n] = _cat3(k.q_ci[q], k.r_ci[r])
        else:
            raise KeyError(n)
    return out


def matrix(ctx: pl.DataFrame, eq: dict[str, np.ndarray], feats: list[str]) -> np.ndarray:
    """float32 matrix [rows, feats]: blocking-context columns from ctx, equality flags from eq (row-aligned)."""
    X = np.empty((ctx.height, len(feats)), np.float32)
    for j, f in enumerate(feats):
        X[:, j] = eq[f] if f in eq else ctx[f].cast(pl.Float32).fill_null(np.nan).to_numpy()
    return X


# ---------------------------------------------------------------------------------------------------------------------
# model + keep rule
# ---------------------------------------------------------------------------------------------------------------------
def train(X: np.ndarray, y: np.ndarray, feats: list[str], rounds: int = ROUNDS, params: dict | None = None,
          n_threads: int = N_THREADS):
    import lightgbm as lgb
    p = dict(PARAMS, num_threads=n_threads, **(params or {}))
    return lgb.train(p, lgb.Dataset(X, y.astype(np.float32), feature_name=list(feats), free_raw_data=True), rounds)


def predict(m, X: np.ndarray, n_threads: int = N_THREADS, chunk: int = 4_000_000) -> np.ndarray:
    if X.shape[0] == 0:
        return np.zeros(0, np.float32)
    return np.concatenate([m.predict(X[i:i + chunk], num_threads=n_threads)
                           for i in range(0, X.shape[0], chunk)]).astype(np.float32)


def crossfit(X: np.ndarray, y: np.ndarray, fold: np.ndarray, feats: list[str], rounds: int = ROUNDS,
             params: dict | None = None, save_dir: Path | None = None, tag: str = "pruner", log=print):
    """Rows with fold in 1..4 are training rows.  Returns (oof_pp for every row with fold >= 1 [nan elsewhere],
    full model trained on all fold 1-4 rows, fold models {k: model})."""
    tr = fold >= 1
    pp = np.full(X.shape[0], np.nan, np.float32)
    models = {}
    for k in (1, 2, 3, 4):
        fit = tr & (fold != k)
        m = train(X[fit], y[fit], feats, rounds, params)
        te = fold == k
        pp[te] = predict(m, X[te])
        models[k] = m
        if save_dir is not None:
            m.save_model(str(save_dir / f"{tag}_fold{k}.txt"))
        log(f"  pruner fold model {k}: trained on {int(fit.sum()):,} rows, predicted {int(te.sum()):,}")
    full = train(X[tr], y[tr], feats, rounds, params)
    if save_dir is not None:
        full.save_model(str(save_dir / f"{tag}_full.txt"))
    log(f"  pruner full model: trained on {int(tr.sum()):,} rows (folds 1-4)")
    return pp, full, models


def rank_in_query(df: pl.DataFrame, qcol: str = "s1_id", pcol: str = "pp", tie: str = "rec_id") -> pl.Series:
    """1-based rank of each row inside its query by pruner probability (desc), ties broken by rec_id (asc).
    Returned in df's row order."""
    x = df.select(qcol, pcol, tie).with_row_index("_i").sort([qcol, pcol, tie], descending=[False, True, False])
    x = x.with_columns(_rk=(pl.int_range(pl.len()).over(qcol) + 1).cast(pl.Int16))
    return x.sort("_i")["_rk"]


def keep_expr(thr: float, cap: int = CAP, pcol: str = "pp", rkcol: str = "rk_pp") -> pl.Expr:
    """Top-1 always, then prob >= thr, at most cap per S1."""
    return (pl.col(rkcol) == 1) | ((pl.col(pcol) >= thr) & (pl.col(rkcol) <= cap))


def load_models(path_dir: Path, tag: str = "pruner"):
    import lightgbm as lgb
    return (lgb.Booster(model_file=str(path_dir / f"{tag}_full.txt")),
            {k: lgb.Booster(model_file=str(path_dir / f"{tag}_fold{k}.txt")) for k in (1, 2, 3, 4)})
