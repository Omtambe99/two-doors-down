"""03b step 2 - learn the Indic -> Latin token dictionary from role=='train' owner pairs ONLY.

Alignment per (S2/S3 Indic name, owner S1 name):
  pos  : same token count and every Latin token of the S2/S3 name equals the S1 token at the same position
         -> align by position.
  hung : otherwise drop Latin tokens that occur in the S1 name, then Hungarian assignment of the remaining Indic
         tokens to the remaining S1 tokens on sim = 0.5*ratio(romanized, latin) + 0.5*ratio(skeletons);
         keep assigned pairs with sim >= HUNG_MIN.
Outputs
  eda_outputs/03b_work/align_counts.parquet : indic_token, latin_token, script, method, n
  eda_outputs/03b_work/val_align.parquet    : the same alignment on role=='val' owners (for evaluation only)
"""
import os

os.environ.setdefault("POLARS_MAX_THREADS", "6")
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
from rapidfuzz.fuzz import ratio
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.translit import INDIC_RE, fold_latin, romanize_indic, skeleton, token_script, tokens  # noqa: E402

WORK = ROOT / "eda_outputs" / "03b_work"
HUNG_MIN = 45.0


def align(name: str, s1: str):
    st = tokens(name)
    lt = [fold_latin(t) for t in tokens(s1)]
    is_ind = [bool(INDIC_RE.search(t)) for t in st]
    if len(st) == len(lt) and all(ind or fold_latin(t) == l for t, l, ind in zip(st, lt, is_ind)):
        return [(t, l, "pos") for t, l, ind in zip(st, lt, is_ind) if ind]
    rem = Counter(lt)
    ind_toks = []
    for t, ind in zip(st, is_ind):
        if ind:
            ind_toks.append(t)
        else:
            f = fold_latin(t)
            if rem.get(f, 0) > 0:
                rem[f] -= 1
    lrem = [l for l in lt if rem.get(l, 0) > 0 and not rem.__setitem__(l, rem[l] - 1)]
    if not ind_toks or not lrem:
        return []
    rom = [romanize_indic(t) for t in ind_toks]
    sk_i = [skeleton(r) for r in rom]
    sk_l = [skeleton(l) for l in lrem]
    sim = np.array([[0.5 * ratio(r, l) + 0.5 * ratio(a, b) for l, b in zip(lrem, sk_l)] for r, a in zip(rom, sk_i)])
    ri, ci = linear_sum_assignment(-sim)
    return [(ind_toks[i], lrem[j], "hung") for i, j in zip(ri, ci) if sim[i, j] >= HUNG_MIN]


def run(role: str):
    rec = pl.read_parquet(WORK / "indic_records.parquet").filter(
        (pl.col("split") == "train") & (pl.col("name_kind") != "latin") & (pl.col("owner_role") == role))
    s1 = pl.read_parquet(ROOT / "data_cache" / "train_s1.parquet", columns=["entity_id", "business_name"]).rename(
        {"entity_id": "owner_s1", "business_name": "s1_name"})
    rec = rec.join(s1, on="owner_s1", how="inner").select("rec_id", "src", "name_script", "name_kind",
                                                           "business_name", "s1_name")
    t0 = time.time()
    rows = []
    for rid, src, sc, nm, s1n in zip(rec["rec_id"], rec["src"], rec["name_script"], rec["business_name"],
                                     rec["s1_name"]):
        for it, lt, m in align(nm, s1n):
            rows.append((rid, src, it, lt, m))
    al = pl.DataFrame(rows, schema=["rec_id", "src", "indic_token", "latin_token", "method"], orient="row")
    al = al.with_columns(script=pl.col("indic_token").map_elements(token_script, return_dtype=pl.String))
    print(f"[{role}] records={rec.height} aligned token pairs={al.height} in {time.time() - t0:.0f}s")
    rec_m = al.group_by("rec_id").agg(pl.col("method").first())
    print(rec_m.group_by("method").len())
    return rec, al


def main():
    rec_tr, al_tr = run("train")
    counts = al_tr.group_by("indic_token", "latin_token", "script", "method").len("n")
    counts.write_parquet(WORK / "align_counts.parquet")
    rec_va, al_va = run("val")
    al_va.write_parquet(WORK / "val_align.parquet")
    print("n records with >=1 aligned token train/val:", al_tr["rec_id"].n_unique(), al_va["rec_id"].n_unique())


if __name__ == "__main__":
    main()
