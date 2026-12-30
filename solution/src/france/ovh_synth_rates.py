"""France overhaul A-synth, part 1: measure the S1 -> S2/S3 noise model on TRAIN (labels allowed: training data).

Only train-role entities (folds 1-4 of eda_outputs/val_split_s1_ids.parquet) and their records are used for the pair
rates; orphan rates use train orphans (records without an owner; they carry no fold, they are training data).
Nothing from fold 0 is read except through the universe/pool composition counts (label-free counts of the split).

Writes data_cache/fr/ovh/synth_rates_train.json:
  structure : per country - joint (n_s2, n_s3) distribution of folds 1-4 entities; per universe - pool composition
              (owned / ghost / orphan records per source, +K decoys per S1, S1 count)
  name / addr : per (country, source, role in {match, orphan}) - the rate of every generator operation, measured with a
              detector that mirrors the operation (src/france/ovh_synth.py), plus small categorical distributions
              (junk prefixes, bracket contents, added generic words, legal variants, alias markers, state styles ...)
Run:  python -m src.france.ovh_synth_rates [--n 120000]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "12")
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from rapidfuzz import fuzz  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CACHE = ROOT / "data_cache"
OVH = CACHE / "fr" / "ovh"
OVH.mkdir(parents=True, exist_ok=True)
OUT_JSON = OVH / "synth_rates_train.json"

# ---------------------------------------------------------------------------------------------------------------------
# vocabularies shared with the generator (src/france/ovh_synth.py imports them from here)
# ---------------------------------------------------------------------------------------------------------------------
LEGAL_TOKENS = {
    "inc", "incorporated", "corp", "corporation", "co", "company", "llc", "llp", "lp", "ltd", "limited", "plc",
    "pllc", "pc", "pa", "pvt", "private", "pte", "public", "group", "lc", "lllp", "psc", "opc",
    "sarl", "sas", "sasu", "eurl", "sa", "sci", "snc", "scop", "scm", "selarl", "scp", "gie",
}
FILLER = {"the", "and", "of", "a", "an", "de", "des", "du", "la", "le", "les", "et", "l", "d", "au", "aux", "en", "&"}
HONORIFICS = ["Dr", "Mr", "Mrs", "Ms", "Shri", "Smt", "Sri", "Shree"]
HON_LOW = {h.lower() for h in HONORIFICS}
GENERIC_EXTRA = {"services", "service"}
ALIAS_RE = re.compile(r"\s(a/k/a|aka|d/b/a|dba|f/k/a|fka)\s", re.I)
DOMAIN_RE = re.compile(r"^(www\.)?[^\s@]+\.(com|in|net|org|co|fr)\b", re.I)
ACR_RE = re.compile(r"^\s*[A-Z]{2,5}\s*$")
INDIC_RE = re.compile(r"[ऀ-ൿ]")
LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
ID_TAG_RE = re.compile(r"\(\s*[iIlL][dD]\s*[:#.]?\s*\d+\s*\)")
JUNK_RE = re.compile(r"^([^\w@(\[\"']+)\s*(?=\w)")
DIG4LET_RE = re.compile(r"[A-Za-z][0135][A-Za-z]|\b[0135][A-Za-z]{3,}|[A-Za-z]{3,}[0135]\b")
FAKE_NULL_COMPS = {"NULL", "null", "<NULL>", "N/A", "NA", "Na", "Null", "Nan"}
UNIT_RE = re.compile(r"^(unit|apt|ste|suite|fl|floor|rm|room|bldg|#)\b", re.I)
POBOX_RE = re.compile(r"^(pmb|po box|p\.o\. box)\b", re.I)
HNO_RE = re.compile(r"^(h\.?\s?no\.?|hn|no\.?|plot( no\.?)?|d\.?\s?no\.?)\s*[:#]?\s*\d", re.I)
ZPAD_RE = re.compile(r"(?:^|[\s,#])0+[1-9]\d*")
US_ABBR = {"street": "st", "road": "rd", "avenue": "ave", "drive": "dr", "lane": "ln", "court": "ct",
           "boulevard": "blvd", "circle": "cir", "place": "pl", "highway": "hwy", "parkway": "pkwy",
           "terrace": "ter", "trail": "trl", "square": "sq", "north": "n", "south": "s", "east": "e", "west": "w"}
US_ABBR_INV = {v: k for k, v in US_ABBR.items()}


def fold(s: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))


def has_accent(s: str) -> bool:
    return any(unicodedata.combining(ch) for ch in unicodedata.normalize("NFKD", s) if ch.isascii() is False) or \
        any(0x00C0 <= ord(ch) <= 0x024F for ch in s)


_UNDIGIT = str.maketrans({"0": "o", "1": "l", "3": "e", "5": "s"})


def toks(s: str) -> list[str]:
    s = fold(s).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    out = []
    for t in s.split():
        if re.search(r"[a-z]", t) and re.search(r"[0135]", t):
            t = t.translate(_UNDIGIT)
        out.append(t)
    return out


def content(ts: list[str]) -> list[str]:
    return [t for t in ts if t not in LEGAL_TOKENS and t not in FILLER and t not in HON_LOW and t not in GENERIC_EXTRA
            and t not in ("m", "s", "ms", "id")]


def legal_set(ts: list[str]) -> list[str]:
    return [t for t in ts if t in LEGAL_TOKENS]


# ---------------------------------------------------------------------------------------------------------------------
# name detectors
# ---------------------------------------------------------------------------------------------------------------------
def name_kind(r: str) -> str:
    if r.strip() == "" or r.strip() in ("NA", "N/A", "null"):
        return "null"
    if INDIC_RE.search(r):
        return "indic_mixed" if LATIN_LETTER_RE.search(re.sub(r"\(.*?\)", "", r)) else "indic"
    if r.startswith("@"):
        return "handle"
    if DOMAIN_RE.search(r.strip()):
        return "domain"
    if ACR_RE.match(r):
        return "acronym"
    if ALIAS_RE.search(r):
        return "aka"
    return "latin"


def name_pair_flags(s: str, r: str, kind: str) -> dict:
    """Operation detectors for one (S1 name, record name) true pair (record kind 'latin' or 'aka' side)."""
    f: dict = {}
    if kind == "aka":
        m = ALIAS_RE.search(r)
        left, right = r[:m.start()], r[m.end():]
        f["aka_marker"] = m.group(1).lower()
        # the real side is the one closer to S1
        sl = fuzz.token_set_ratio(fold(left).lower(), fold(s).lower())
        sr = fuzz.token_set_ratio(fold(right).lower(), fold(s).lower())
        f["aka_brand_first"] = int(sr >= sl)
        r = right if sr >= sl else left
    f["dspace"] = int("  " in r)
    f["allcaps"] = int(sum(c.isalpha() for c in r) >= 2 and r == r.upper() and s != s.upper())
    f["alllower"] = int(sum(c.isalpha() for c in r) >= 2 and r == r.lower() and s != s.lower())
    f["accent"] = int(has_accent(r) and not has_accent(s))
    f["hyphen"] = int(r.count("-") > s.count("-"))
    f["id_tag"] = int(bool(ID_TAG_RE.search(r)) and not ID_TAG_RE.search(s))
    r0 = ID_TAG_RE.sub("", r)
    f["bracket"] = int("[" in r0 and "[" not in s)
    f["paren"] = int("(" in r0 and "(" not in s)
    m = JUNK_RE.match(r0)
    f["junk_prefix"] = int(bool(m) and not JUNK_RE.match(s))
    if f["junk_prefix"]:
        f["junk_str"] = m.group(1).strip()
    f["dig4let"] = int(bool(DIG4LET_RE.search(r0)) and not DIG4LET_RE.search(s))
    rt, st = toks(r0), toks(s)
    f["the_prefix"] = int(bool(rt) and rt[0] == "the" and (not st or st[0] != "the"))
    f["honorific"] = int(bool(rt) and rt[0] in HON_LOW and (not st or st[0] not in HON_LOW))
    f["ms_prefix"] = int(bool(re.match(r"^\W*m\s*/\s*s\b", r0, re.I)) and not re.match(r"^\W*m\s*/\s*s\b", s, re.I))
    f["services_suffix"] = int(bool(rt) and rt[-1] in ("services", "service") and (not st or st[-1] not in ("services", "service")))
    f["dup_word"] = int(any(a == b for a, b in zip(rt, rt[1:])) and not any(a == b for a, b in zip(st, st[1:])))
    ls, lr = legal_set(st), legal_set(rt)
    f["legal_s1"] = int(bool(ls))
    if ls and not lr:
        f["legal_op"] = "drop"
    elif lr and not ls:
        f["legal_op"] = "add"
    elif ls and lr and ls != lr:
        f["legal_op"] = "change" if sorted(ls) != sorted(lr) else "reorder"
    else:
        f["legal_op"] = "same"
    # legal first: first non-junk token is a legal token and it was not first in S1
    rt_nohon = [t for t in rt if t not in HON_LOW and t != "the"]
    st_nohon = [t for t in st if t not in HON_LOW and t != "the"]
    f["legal_first"] = int(bool(rt_nohon) and rt_nohon[0] in LEGAL_TOKENS and not (st_nohon and st_nohon[0] in LEGAL_TOKENS))
    if f["legal_op"] == "add":
        f["legal_added"] = " ".join(lr)
    if f["legal_op"] == "change":
        f["legal_change"] = " ".join(ls) + " -> " + " ".join(lr)
    # content tokens
    cs, cr = content(st), content(rt)
    f["n_cs"] = len(cs)
    used = [False] * len(cr)
    exact, typo, dropped = 0, 0, 0
    pos = []
    for t in cs:
        j = next((j for j, u in enumerate(cr) if not used[j] and u == t), None)
        if j is not None:
            used[j] = True
            exact += 1
            pos.append(j)
            continue
        best, bj = 0.0, None
        for j, u in enumerate(cr):
            if not used[j]:
                sc = fuzz.ratio(t, u)
                if sc > best:
                    best, bj = sc, j
        if bj is not None and best >= 60 and len(t) >= 3:
            used[bj] = True
            typo += 1
            pos.append(bj)
        else:
            dropped += 1
    added = [u for j, u in enumerate(cr) if not used[j]]
    f["tok_exact"], f["tok_typo"], f["tok_drop_or_repl"], f["tok_added"] = exact, typo, dropped, len(added)
    f["added_words"] = added
    f["reorder"] = int(len(pos) >= 2 and pos != sorted(pos))
    f["brand"] = int(len(cs) > 0 and exact == 0 and typo == 0)
    return f


# ---------------------------------------------------------------------------------------------------------------------
# address detectors
# ---------------------------------------------------------------------------------------------------------------------
def comps(a: str) -> list[str]:
    return [c.strip() for c in a.split(",") if c.strip() != ""]


def addr_row_flags(a: str, country: str) -> dict:
    """Row-level address formatting detectors (usable on orphans too)."""
    f: dict = {}
    f["empty"] = int(a.strip() == "")
    if f["empty"]:
        return f
    cs = comps(a)
    f["n_comp"] = len(cs)
    letters = [c for c in a if c.isalpha() and c.isascii()]
    f["allcaps"] = int(len(letters) >= 3 and "".join(letters) == "".join(letters).upper())
    f["fake_null"] = int(any(c in FAKE_NULL_COMPS for c in cs))
    f["starts_hash"] = int(a.lstrip().startswith("#"))
    f["double_hash"] = int("##" in a)
    f["hno_prefix"] = int(any(HNO_RE.match(c) for c in cs))
    f["pobox"] = int(any(POBOX_RE.match(c) for c in cs))
    f["unit"] = int(any(UNIT_RE.match(c) for c in cs[1:]))
    f["zero_pad"] = int(bool(ZPAD_RE.search(a)))
    f["dspace"] = int("  " in a)
    f["indic"] = int(bool(INDIC_RE.search(a)))
    f["no_digit"] = int(not re.search(r"\d", a))
    f["dup_adjacent"] = int(any(x.lower() == y.lower() for x, y in zip(cs, cs[1:])))
    return f


# ---------------------------------------------------------------------------------------------------------------------
# main measurement
# ---------------------------------------------------------------------------------------------------------------------
def _mean(rows: list[dict], key: str) -> float:
    v = [r[key] for r in rows if key in r]
    return float(np.mean(v)) if v else 0.0


def measure_names(pairs: pl.DataFrame) -> dict:
    out: dict = {}
    kinds = Counter()
    fl = []
    for s, r in zip(pairs["s1_name"].to_list(), pairs["rec_name"].to_list()):
        k = name_kind(r)
        kinds[k] += 1
        if k in ("latin", "aka"):
            d = name_pair_flags(s, r, k)
            d["kind"] = k
            fl.append(d)
    n = sum(kinds.values())
    out["kind"] = {k: v / n for k, v in kinds.items()}
    for key in ("dspace", "allcaps", "alllower", "accent", "hyphen", "id_tag", "bracket", "paren", "junk_prefix",
                "dig4let", "the_prefix", "honorific", "ms_prefix", "services_suffix", "dup_word", "legal_first",
                "reorder", "brand"):
        out[key] = _mean(fl, key)
    fl_nb = [d for d in fl if not d["brand"] and d["n_cs"] > 0]
    out["tok_typo_per_rec"] = float(np.mean([d["tok_typo"] > 0 for d in fl_nb])) if fl_nb else 0.0
    out["tok_typo_count"] = dict(Counter(min(d["tok_typo"], 3) for d in fl_nb if d["tok_typo"] > 0))
    out["tok_drop_per_rec"] = float(np.mean([d["tok_drop_or_repl"] > 0 for d in fl_nb])) if fl_nb else 0.0
    out["tok_drop_count"] = dict(Counter(min(d["tok_drop_or_repl"], 3) for d in fl_nb if d["tok_drop_or_repl"] > 0))
    out["tok_added_per_rec"] = float(np.mean([d["tok_added"] > 0 for d in fl_nb])) if fl_nb else 0.0
    # drops with an added word of similar length = gibberish / scramble replacement
    out["tok_drop_with_add"] = float(np.mean([(d["tok_drop_or_repl"] > 0 and d["tok_added"] > 0) for d in fl_nb])) \
        if fl_nb else 0.0
    added = Counter(w for d in fl_nb for w in d["added_words"])
    out["added_words_top"] = added.most_common(60)
    legal = Counter(d["legal_op"] for d in fl)
    nl = sum(legal.values())
    out["legal_op"] = {k: v / nl for k, v in legal.items()}
    out["legal_op_given_s1_legal"] = {k: float(np.mean([d["legal_op"] == k for d in fl if d["legal_s1"]]))
                                      for k in ("same", "drop", "change", "reorder")}
    out["legal_add_given_no_s1_legal"] = float(np.mean([d["legal_op"] == "add" for d in fl if not d["legal_s1"]])) \
        if any(not d["legal_s1"] for d in fl) else 0.0
    out["legal_added_top"] = Counter(d["legal_added"] for d in fl if "legal_added" in d).most_common(25)
    out["legal_change_top"] = Counter(d["legal_change"] for d in fl if "legal_change" in d).most_common(40)
    out["junk_top"] = Counter(d["junk_str"] for d in fl if "junk_str" in d).most_common(20)
    ak = [d for d in fl if d["kind"] == "aka"]
    if ak:
        out["aka_marker"] = dict(Counter(d["aka_marker"] for d in ak))
        out["aka_brand_first"] = float(np.mean([d["aka_brand_first"] for d in ak]))
    return out


def measure_name_rows(names: list[str]) -> dict:
    """Row-level name rates for orphans (no S1 to compare with)."""
    kinds = Counter(name_kind(r) for r in names)
    n = len(names)
    lat = [r for r in names if name_kind(r) in ("latin", "aka")]
    rt = [toks(ID_TAG_RE.sub("", r)) for r in lat]
    out = {"kind": {k: v / n for k, v in kinds.items()},
           "dspace": float(np.mean(["  " in r for r in lat])),
           "allcaps": float(np.mean([sum(c.isalpha() for c in r) >= 2 and r == r.upper() for r in lat])),
           "alllower": float(np.mean([sum(c.isalpha() for c in r) >= 2 and r == r.lower() for r in lat])),
           "accent": float(np.mean([has_accent(r) for r in lat])),
           "id_tag": float(np.mean([bool(ID_TAG_RE.search(r)) for r in lat])),
           "bracket": float(np.mean(["[" in ID_TAG_RE.sub("", r) for r in lat])),
           "junk_prefix": float(np.mean([bool(JUNK_RE.match(r)) for r in lat])),
           "dig4let": float(np.mean([bool(DIG4LET_RE.search(r)) for r in lat])),
           "the_prefix": float(np.mean([bool(t) and t[0] == "the" for t in rt])),
           "honorific": float(np.mean([bool(t) and t[0] in HON_LOW for t in rt])),
           "services_suffix": float(np.mean([bool(t) and t[-1] in ("services", "service") for t in rt])),
           "legal_first": float(np.mean([bool(t) and t[0] in LEGAL_TOKENS for t in rt])),
           "hyphen": float(np.mean(["-" in r for r in lat])),
           "n_tok_mean": float(np.mean([len(t) for t in rt])),
           "n_content_mean": float(np.mean([len(content(t)) for t in rt])),
           "has_legal": float(np.mean([bool(legal_set(t)) for t in rt]))}
    return out


def measure_addr_pairs(pairs: pl.DataFrame, country: str) -> dict:
    """Pair-level address rates on true pairs, using the norm cache for the S1/record parsed fields."""
    rows = []
    for a1, ar, hn1, hnr, c1, cr, st1, str_ in zip(pairs["s1_addr"].to_list(), pairs["rec_addr"].to_list(),
                                                   pairs["s1_hn"].to_list(), pairs["rec_hn"].to_list(),
                                                   pairs["s1_city"].to_list(), pairs["rec_city"].to_list(),
                                                   pairs["s1_state"].to_list(), pairs["rec_state"].to_list()):
        f = addr_row_flags(ar, country)
        if f["empty"]:
            rows.append(f)
            continue
        f1 = addr_row_flags(a1, country)
        f["unit_s1"] = f1.get("unit", 0)
        f["unit_kept"] = int(f1.get("unit", 0) == 1 and f["unit"] == 1)
        f["pobox_added"] = int(f["pobox"] and not f1.get("pobox", 0))
        c1s, crs = comps(a1), comps(ar)
        # state first: the record's first component is its state (norm state code found) and S1's is not
        f["hn_s1"] = int(hn1 is not None)
        if hn1 is not None:
            if hnr is None:
                f["hn"] = "drop"
            elif hnr == hn1:
                f["hn"] = "equal"
            else:
                try:
                    d = int(hnr[:9]) - int(hn1[:9])
                except ValueError:
                    d = None
                if d in (-1, -2):
                    f["hn"] = "minus12"
                elif hn1.startswith(hnr) or hn1.endswith(hnr):
                    f["hn"] = "digit_drop"
                elif len(hnr) == len(hn1):
                    f["hn"] = "digit_change"
                else:
                    f["hn"] = "other"
        if c1 is not None:
            if cr is None:
                f["city"] = "missing"
            elif cr == c1:
                f["city"] = "equal"
            elif fuzz.ratio(cr, c1) >= 75:
                f["city"] = "typo"
            else:
                f["city"] = "other"
        f["state"] = "missing" if str_ is None else ("equal" if str_ == st1 else "other")
        # state style of the record: find the component that carries the state
        f["state_first"] = int(bool(crs) and _is_state_comp(crs[0], country) and not _is_state_comp(c1s[0], country))
        f["n_comp_diff"] = len(crs) - len(c1s)
        # street-type abbreviation vs S1 (US)
        t1 = set(toks(a1))
        tr = set(toks(ar))
        f["abbr"] = int(any(w in t1 and US_ABBR[w] in tr and w not in tr for w in US_ABBR))
        f["expand"] = int(any(ab in t1 and full in tr and ab not in tr for ab, full in US_ABBR_INV.items()))
        f["has_full_type_s1"] = int(any(w in t1 for w in ("street", "road", "avenue", "drive", "lane", "court",
                                                          "boulevard", "circle", "place", "way", "trail")))
        rows.append(f)
    out: dict = {}
    for k in ("empty", "allcaps", "fake_null", "starts_hash", "double_hash", "hno_prefix", "pobox_added", "zero_pad",
              "dspace", "indic", "no_digit", "dup_adjacent", "state_first", "abbr", "expand"):
        out[k] = _mean(rows, k)
    ne = [r for r in rows if not r["empty"]]
    out["unit_kept_given_s1_unit"] = float(np.mean([r["unit_kept"] for r in ne if r.get("unit_s1")])) \
        if any(r.get("unit_s1") for r in ne) else 0.0
    out["abbr_given_full_s1"] = float(np.mean([r["abbr"] for r in ne if r.get("has_full_type_s1")])) \
        if any(r.get("has_full_type_s1") for r in ne) else 0.0
    for key in ("hn", "city", "state"):
        c = Counter(r[key] for r in ne if key in r)
        n = sum(c.values())
        out[key] = {k: v / n for k, v in c.items()}
    out["n_comp_diff"] = dict(sorted(Counter(max(-4, min(3, r["n_comp_diff"])) for r in ne).items()))
    return out


_STATE_WORDS: dict = {}


def _is_state_comp(c: str, country: str) -> bool:
    if not _STATE_WORDS:
        from src import normalize as N
        us = set(N._US_STATES) | set(N._US_STATES.values())
        ind = set(N._IN_STATES) | {s for v in N._IN_STATES.values() for s in v}
        fr = {s for v in N._FR_REGIONS.values() for s in v} | {s for v in N._FR_DEPTS.values() for s in v}
        _STATE_WORDS.update(US=us, India=ind, France=fr)
    k = re.sub(r"[^\w]+", " ", fold(c).lower()).strip()
    return k in _STATE_WORDS.get(country, set())


def state_style(a: str, country: str) -> str:
    """Style of the state component of an address: code / full / native / none (US & India)."""
    from src import normalize as N
    cs = comps(a)
    for c in cs:
        k = re.sub(r"[^\w]+", " ", fold(c)).strip()
        if INDIC_RE.search(c) and k.lower() in {s for v in N._IN_STATES.values() for s in v}:
            return "native"
        kl = k.lower()
        if country == "US":
            if kl in N._US_STATES and (k.isupper() or len(k) == 2):
                return "code"
            if kl in N._US_STATES.values():
                return "full"
        elif country == "India":
            if len(kl) == 2 and kl in N._IN_STATES and k.isupper():
                return "code"
            if kl in {s for v in N._IN_STATES.values() for s in v if len(s) > 2}:
                return "full"
    return "none"


def structure() -> dict:
    sp = pl.read_parquet(ROOT / "eda_outputs" / "val_split_s1_ids.parquet")
    out: dict = {"n_s2_n_s3": {}, "universe": {}}
    tr = sp.filter(pl.col("fold") >= 1)
    for c in ("US", "India"):
        j = tr.filter(pl.col("country") == c).group_by("n_s2", "n_s3").len().sort("len", descending=True)
        tot = j["len"].sum()
        out["n_s2_n_s3"][c] = [[int(a), int(b), int(n) / tot] for a, b, n in j.iter_rows()]
        x = tr.filter(pl.col("country") == c)
        out[f"t_mean_{c}"] = float((x["n_s2"] + x["n_s3"]).mean())
        out[f"singleton_{c}"] = float(((x["n_s2"] + x["n_s3"]) == 0).mean())
    ru = pl.read_parquet(CACHE / "train_record_universe.parquet")
    for U in ("US_A", "US_B", "IN"):
        n_s1 = sp.filter(pl.col("universe") == U).height
        g = ru.group_by("src", f"status_{U}").len()
        out["universe"][U] = {"n_s1": n_s1, **{f"{s}_{st}": int(n) for s, st, n in g.iter_rows() if st != "absent"}}
        donors = sp.filter(pl.col("donor_to") == U)
        out["universe"][U]["ghost_entities"] = donors.height
    dec = json.loads((ROOT / "eda_outputs" / "03_decoy_check.json").read_text())["density_per_s1"]
    for U in ("US_A", "US_B", "IN"):
        out["universe"][U]["plusK_decoys_per_s1"] = dec[U]["neg_+K_per_s1"]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120_000)
    args = ap.parse_args(argv)
    t0 = time.time()
    res: dict = {"structure": structure(), "name": {}, "addr": {}, "name_orphan": {}, "addr_orphan": {},
                 "state_style": {}, "state_style_orphan": {}}
    print(f"structure {time.time() - t0:.0f}s", flush=True)
    sp = pl.read_parquet(ROOT / "eda_outputs" / "val_split_s1_ids.parquet", columns=["s1_id", "fold", "country"])
    gt = pl.read_parquet(CACHE / "train_gt_pairs.parquet").join(sp.filter(pl.col("fold") >= 1), on="s1_id",
                                                                 how="inner")
    ncols = ["entity_id", "house_number", "city", "state_code"]
    s1 = pl.read_parquet(CACHE / "train_s1.parquet", columns=["entity_id", "business_name", "business_address"]) \
        .join(pl.read_parquet(CACHE / "norm_train_s1.parquet", columns=ncols), on="entity_id")
    own = pl.read_parquet(CACHE / "train_owner.parquet", columns=["rec_id", "owner_s1", "country", "src"])
    for src in ("S2", "S3"):
        rec = pl.read_parquet(CACHE / f"train_{src.lower()}.parquet",
                              columns=["entity_id", "business_name", "business_address"]) \
            .join(pl.read_parquet(CACHE / f"norm_train_{src.lower()}.parquet", columns=ncols), on="entity_id")
        for c in ("US", "India"):
            key = f"{c}|{src}"
            p = gt.filter((pl.col("src") == src) & (pl.col("country") == c)).sample(args.n, seed=0)
            p = (p.join(s1.rename({"entity_id": "s1_id", "business_name": "s1_name", "business_address": "s1_addr",
                                   "house_number": "s1_hn", "city": "s1_city", "state_code": "s1_state"}), on="s1_id")
                 .join(rec.rename({"entity_id": "rec_id", "business_name": "rec_name", "business_address": "rec_addr",
                                   "house_number": "rec_hn", "city": "rec_city", "state_code": "rec_state"}),
                       on="rec_id"))
            p = p.with_columns(pl.col("s1_name", "rec_name", "s1_addr", "rec_addr").fill_null(""))
            t1 = time.time()
            res["name"][key] = measure_names(p)
            res["addr"][key] = measure_addr_pairs(p, c)
            res["state_style"][key] = dict(Counter(state_style(a, c) for a in p["rec_addr"].to_list() if a))
            o = own.filter(pl.col("owner_s1").is_null() & (pl.col("src") == src) & (pl.col("country") == c))
            o = rec.join(o.select(pl.col("rec_id").alias("entity_id")), on="entity_id", how="semi").sample(
                min(args.n, o.height), seed=0).with_columns(pl.col("business_name", "business_address").fill_null(""))
            res["name_orphan"][key] = measure_name_rows(o["business_name"].to_list())
            ar = [addr_row_flags(a, c) for a in o["business_address"].to_list()]
            res["addr_orphan"][key] = {k: _mean(ar, k) for k in ("empty", "allcaps", "fake_null", "starts_hash",
                                                                   "double_hash", "hno_prefix", "pobox", "unit",
                                                                   "zero_pad", "dspace", "indic", "no_digit",
                                                                   "dup_adjacent")}
            res["state_style_orphan"][key] = dict(Counter(state_style(a, c) for a in o["business_address"].to_list()
                                                          if a))
            print(f"{key}: {time.time() - t1:.0f}s", flush=True)
    # S1 row rates (reference: what S1 already carries)
    s1r = pl.read_parquet(CACHE / "train_s1.parquet", columns=["business_name", "business_address", "country"])
    res["s1_rows"] = {}
    for c in ("US", "India"):
        x = s1r.filter(pl.col("country") == c).sample(args.n, seed=0)
        res["s1_rows"][c] = {"name": measure_name_rows(x["business_name"].to_list()),
                             "addr": {k: _mean([addr_row_flags(a, c) for a in x["business_address"].to_list()], k)
                                      for k in ("unit", "zero_pad", "starts_hash", "no_digit", "dup_adjacent")}}
    res["meta"] = {"n_pairs_per_cell": args.n, "sec": round(time.time() - t0, 1),
                   "note": "pairs: folds 1-4 entities only; orphans: train orphans"}
    OUT_JSON.write_text(json.dumps(res, indent=1, default=float, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT_JSON} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
