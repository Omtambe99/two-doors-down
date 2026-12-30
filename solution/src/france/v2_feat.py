"""France v2 feature `sub1_sim` (label-free, vocabulary-free).

sub1_sim(name_key_a, name_key_b): when the two normalized names (normx `name_key`: legal forms stripped, tokens
sorted) differ by EXACTLY ONE token substitution (same token count; after removing the common multiset, one token
left on each side), the rapidfuzz ratio (0-100) of the two substituted tokens; otherwise -1.  It uses no vocabulary
and no identity, so it complies with the "no train-vocabulary identity features" rule.  The same function is applied
to the real train / val rows (normx_train_*), the synthetic universe rows (syn_<tag>/v1/normx_test_*) and the real
test France rows (normx_test_*): `attach(df, source)` joins the name keys by (s1_id, rec_id) and computes it.

  python -m src.france.v2_feat check     # identity / determinism checks across the three sources
"""
from __future__ import annotations

from src.france import v2_common as VC  # noqa: I001

import polars as pl  # noqa: E402
from rapidfuzz import fuzz  # noqa: E402

FEAT = VC.FEAT
CACHE = VC.CACHE


def sub1_pair(a: str | None, b: str | None):
    """(token_out, token_in) when a and b differ by exactly one substituted token (multiset sense), else None."""
    if not a or not b or a == b:
        return None
    ta, tb = a.split(), b.split()
    n = len(ta)
    if n != len(tb):
        return None
    ta.sort()
    tb.sort()
    i = j = 0
    da, db = [], []
    while i < n and j < n:
        x, y = ta[i], tb[j]
        if x == y:
            i += 1
            j += 1
        elif x < y:
            da.append(x)
            i += 1
            if len(da) > 1:
                return None
        else:
            db.append(y)
            j += 1
            if len(db) > 1:
                return None
    da += ta[i:]
    db += tb[j:]
    if len(da) == 1 and len(db) == 1:
        return da[0], db[0]
    return None


def sub1_sim(a: str | None, b: str | None) -> float:
    p = sub1_pair(a, b)
    return float(fuzz.ratio(p[0], p[1])) if p else -1.0


def compute(qk: list, rk: list) -> list[float]:
    """sub1_sim over two equal-length lists of name keys (query side, record side)."""
    cache: dict = {}
    out = []
    for a, b in zip(qk, rk):
        key = (a, b)
        v = cache.get(key)
        if v is None:
            v = sub1_sim(a, b)
            cache[key] = v
        out.append(v)
    return out


def name_keys(source: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(s1 keys, record keys) of a source: 'train' (normx_train_*), 'test' (normx_test_*), or a synthetic tag."""
    if source in ("train", "test"):
        d, pre = CACHE / "v1", f"normx_{source}_"
    else:
        d, pre = VC.syn_dir(source) / "v1", "normx_test_"
    q = pl.read_parquet(d / f"{pre}s1.parquet", columns=["entity_id", "name_key"]).rename(
        {"entity_id": "s1_id", "name_key": "_qk"})
    r = pl.concat([pl.read_parquet(d / f"{pre}{s}.parquet", columns=["entity_id", "name_key"]) for s in ("s2", "s3")]) \
        .rename({"entity_id": "rec_id", "name_key": "_rk"})
    return q, r


def attach(df: pl.DataFrame, source: str, keys: tuple | None = None) -> pl.DataFrame:
    """df (s1_id, rec_id, ...) + column sub1_sim (Float32) computed from the source's name keys."""
    q, r = keys or name_keys(source)
    x = df.select("s1_id", "rec_id").join(q, on="s1_id", how="left").join(r, on="rec_id", how="left")
    assert x.height == df.height
    v = compute(x["_qk"].to_list(), x["_rk"].to_list())
    return df.with_columns(pl.Series(FEAT, v, dtype=pl.Float32))


def check():
    """Determinism (two passes), the pure function on hand cases, and a per-source summary."""
    import time
    assert sub1_pair("amicale peche", "peche soins") == ("amicale", "soins")
    assert sub1_pair("amicale peche", "amicale peche") is None
    assert sub1_pair("a b c", "a b") is None
    assert sub1_pair("a a b", "a b b") == ("a", "b")          # multiset: one a -> one b
    assert sub1_pair("a b c", "a d e") is None
    assert sub1_sim("centre elephant", "center elephant") == fuzz.ratio("centre", "center")
    with VC.Run("sub1_sim check: pure-function cases, determinism, per-source summary (train val rows, syn FR_b1 "
                "rows, test France rows)") as r:
        import src.baseline_v11 as V11
        srcs = [("train", V11.load_op_rows("t03", "val", []).select("s1_id", "rec_id")),
                ("FR_b1", pl.read_parquet(VC.syn_dir("FR_b1") / "rows.parquet", columns=["s1_id", "rec_id"])),
                ("test", pl.read_parquet(VC.BC.BW / "test_France_rows.parquet", columns=["s1_id", "rec_id"]))]
        for name, df in srcs:
            t0 = time.time()
            a = attach(df, name)
            b = attach(df, name)
            assert a[FEAT].equals(b[FEAT])
            s = a[FEAT]
            r.nums[f"{name}_rows"] = df.height
            r.nums[f"{name}_sec"] = round(time.time() - t0, 1)
            r.nums[f"{name}_sub1_share"] = float((s >= 0).mean())
            r.nums[f"{name}_sub1_lt50_share"] = float(((s >= 0) & (s < 50)).mean())
            r.nums[f"{name}_null"] = int(s.is_null().sum())


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        check()
