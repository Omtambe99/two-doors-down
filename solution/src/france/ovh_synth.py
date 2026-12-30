"""France overhaul A-synth: a synthetic S2/S3 generator that turns S1 records into noisy S2/S3 records with known labels.

The generator reverse-engineers the competition's data generator from the catalogue (02_data_health.md sections 5-7,
03n coverage, 03b transliteration, 03e France, 03a S2/S3 rates) and from TRAIN itself: every rate comes from
data_cache/fr/ovh/synth_rates_train.json (src/france/ovh_synth_rates.py, train folds 1-4 pairs + train orphans).

What it produces for a universe (one country; all S1 of the universe are queries):
  * matches      : for every S1 (and every "ghost" S1 whose cluster is present without its S1), (n_s2, n_s3) drawn from
                   the train joint distribution (5.6 % singletons, mean t 3.46); each record = S1 name/address passed
                   through the per-(country, source) noise model of the MATCH role.
  * +K decoys    : orphans "same name, same street, house number + k", k uniform in {1,2,3,4,5,7,9,11,13,21}, at
                   `decoys_per_s1` per S1 of the universe.
  * generic orphans: name = a universe S1's name, kept (generic clone) or recombined with a content token of another
                   S1 (orphan names are ~0.4-0.5 content tokens longer than S1 names in train); address = another S1's
                   street/city/state with a new house number (train: 94 % of US orphans are on an S1 street, 6 % at an
                   S1 house number; India 40 %); then the ORPHAN-role noise model (lighter: no empty address, no domain,
                   no a/k/a, no word drops).
The noise model is a list of operations with per-(country, source, role) rates (see OPS in the docstring of
`default_profile`).  A France profile can overwrite any rate / table: `load_profile(country, overlay=json)`; the France
noise file of the concurrent A-noise agent (data_cache/fr/ovh/fr_noise_rates.json) is read when present.

API
---
load_profile(country, overlay=None) -> dict
generate_universe(s1, country, profile, *, ghost_s1=None, n_orphans={'S2': n, 'S3': n}, decoys_per_s1=float,
                  seed=0, n_jobs=8) -> (records DataFrame, stats dict)
    s1 / ghost_s1: DataFrame entity_id, business_name, business_address (+ state_code optional)
    records: entity_id, business_name, business_address, country, src ('S2'/'S3'), owner_s1 (null for orphans / ghost
             owner id for ghosts), kind ('match' / 'ghost' / 'decoy' / 'orphan')
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.france import ovh_synth_rates as SR  # noqa: E402

CACHE = ROOT / "data_cache"
OVH = CACHE / "fr" / "ovh"
RATES = OVH / "synth_rates_train.json"
FR_RATES = OVH / "fr_noise_rates.json"
DECOY_TYPES = OVH / "synth_decoy_types_train.json"

PLUS_K = [1, 2, 3, 4, 5, 7, 9, 11, 13, 21]
STATE_SCRIPT = {"mh": "Devanagari", "dl": "Devanagari", "up": "Devanagari", "mp": "Devanagari", "br": "Devanagari",
                "hr": "Devanagari", "rj": "Devanagari", "ka": "Kannada", "tn": "Tamil", "gj": "Gujarati",
                "wb": "Bengali", "tg": "Telugu", "ap": "Telugu", "kl": "Malayalam", "od": "Oriya", "pb": "Gurmukhi"}
ACCENT = {"a": "áàâä", "e": "éèêë", "i": "íìîï", "o": "óòôö", "u": "úùûü", "A": "ÁÀÂ", "E": "ÉÈÊ", "I": "ÍÎ", "O": "ÓÔ",
          "U": "ÚÛ", "c": "ç", "n": "ñ"}
DIG4LET = {"o": "0", "O": "0", "l": "1", "L": "1", "i": "1", "I": "1", "e": "3", "E": "3", "s": "5", "S": "5",
           "g": "6", "G": "6", "b": "8", "B": "8"}
DIG4LET_W = {"o": 6, "O": 6, "l": 3, "L": 3, "i": 2, "I": 2, "e": 1, "E": 1, "s": 1, "S": 1, "g": 1, "G": 1, "b": .5,
             "B": .5}
FAKE_NULLS = ["NULL", "null", "<NULL>", "N/A"]
ALIAS_MARKERS = ["a/k/a", "aka", "d/b/a", "dba", "f/k/a", "fka"]
US_TYPE_ABBR = {"Street": "St", "Road": "Rd", "Avenue": "Ave", "Drive": "Dr", "Lane": "Ln", "Court": "Ct",
                "Boulevard": "Blvd", "Circle": "Cir", "Place": "Pl", "Highway": "Hwy", "Parkway": "Pkwy",
                "Terrace": "Ter", "Trail": "Trl", "Square": "Sq"}
CITY_SUFFIXES = [" Township", " CDP", " City", " Twp", " Village", " Desert", " Heights"]
LETTERS = "abcdefghijklmnopqrstuvwxyz"
VOWELS = "aeiou"
CONS = "bcdfghklmnprstvz"
INDIC_RE = re.compile(r"[ऀ-ൿ]")


# ---------------------------------------------------------------------------------------------------------------------
# profile
# ---------------------------------------------------------------------------------------------------------------------
def _rt(d: dict, k: str, default: float = 0.0) -> float:
    v = d.get(k, default)
    return float(v) if v is not None else default


def _fr_noise_train_rate(pattern: str, base: str, src: str, default: float) -> float:
    """US / India TRAIN rate of a pattern measured by the A-noise agent (all true pairs of folds 1-4)."""
    try:
        d = json.loads(FR_RATES.read_text(encoding="utf-8"))["patterns"][pattern][src]
        return float(d["us_train" if base == "US" else "india_train"])
    except Exception:
        return default


def default_profile(country: str, rates: dict) -> dict:
    """Per-(source, role) operation rates for `country` ('US' / 'India'; other countries start from the US rates
    and are expected to be overlaid).  Every number is read from the train measurement file; the only constants are
    categorical choices the catalogue documents (marker spellings, junk strings, city-suffix words)."""
    base = country if country in ("US", "India") else "US"
    st = rates["structure"]
    prof: dict = {"country": country, "nsn": st["n_s2_n_s3"][base], "src": {}}
    for src in ("S2", "S3"):
        key = f"{base}|{src}"
        n, a = rates["name"][key], rates["addr"][key]
        no, ao = rates["name_orphan"][key], rates["addr_orphan"][key]
        kind = n["kind"]
        lat_share = kind.get("latin", 0) + kind.get("aka", 0)
        lg = n["legal_op_given_s1_legal"]
        added = [(w, c) for w, c in n["added_words_top"] if len(w) >= 4 and w not in ("formerly", "known", "doing",
                                                                                      "business", "trading", "www")]
        m = {  # MATCH role
            "p_domain": kind.get("domain", 0), "p_handle": kind.get("handle", 0), "p_acronym": kind.get("acronym", 0),
            "p_aka": kind.get("aka", 0),
            # Indic: only when every S1 token is in the generator's closed vocabulary (train: 0 % otherwise)
            "p_indic_given_vocab": {"S2": 0.641, "S3": 0.361}[src] if base == "India" else 0.0,
            "p_mixed_given_indic": {"S2": 0.0418, "S3": 0.1253}[src] if base == "India" else 0.0,
            "p_brand": n["brand"] * lat_share,
            # token ops (on Latin names that are not brands)
            "p_drop": max(0.0, n["tok_drop_per_rec"] - n["tok_drop_with_add"]),
            "p_replace": n["tok_drop_with_add"],
            "drop_count": n["tok_drop_count"],
            "p_typo": n["tok_typo_per_rec"],
            "p_add": max(0.0, n["tok_added_per_rec"] - n["tok_drop_with_add"]),
            "added_words": added[:25],
            "p_reorder": n["reorder"], "p_dup": n["dup_word"],
            "legal_drop": lg["drop"], "legal_change": lg["change"] + lg["reorder"],
            "legal_changes": n["legal_change_top"], "legal_add": n["legal_add_given_no_s1_legal"],
            "legal_added": n["legal_added_top"], "p_legal_first": n["legal_first"],
            "p_the": n["the_prefix"], "p_honorific": n["honorific"], "p_ms": n["ms_prefix"],
            "p_services": n["services_suffix"], "p_bracket": n["bracket"], "p_paren": n["paren"],
            "p_id": n["id_tag"], "p_junk": n["junk_prefix"], "junk": [j for j, _ in n["junk_top"][:5]],
            "p_dig4let": n["dig4let"], "p_accent": n["accent"], "p_hyphen": n["hyphen"], "p_dspace": n["dspace"],
            "p_allcaps": n["allcaps"], "p_alllower": n["alllower"],
            "aka_markers": n.get("aka_marker") or {"aka": 1},
            # address
            "a_empty": a["empty"], "a_allcaps": a["allcaps"], "a_fake_null": a["fake_null"],
            "a_hash": max(0.0, a["starts_hash"] - a["double_hash"]), "a_dhash": a["double_hash"],
            "a_hno": a["hno_prefix"], "a_pobox": a["pobox_added"], "a_zpad": a["zero_pad"], "a_dspace": a["dspace"],
            "a_dup_adj": a["dup_adjacent"], "a_state_first": a["state_first"],
            "a_abbr": a["abbr_given_full_s1"], "a_unit_keep": a["unit_kept_given_s1_unit"],
            "a_hn": a["hn"], "a_city": a["city"], "a_ncomp_diff": a["n_comp_diff"],
            "a_state_style": rates["state_style"][key],
            "a_indic_state": a["indic"],
        }
        o = {  # ORPHAN role: row-level rates of train orphans
            "p_domain": no["kind"].get("domain", 0), "p_handle": no["kind"].get("handle", 0), "p_acronym": 0.0,
            "p_aka": 0.0,
            "p_indic_given_vocab": m["p_indic_given_vocab"], "p_mixed_given_indic": m["p_mixed_given_indic"],
            "p_brand": 0.0, "p_drop": 0.0, "p_replace": 0.0, "drop_count": {"1": 1}, "p_typo": 0.0, "p_add": 0.0,
            "added_words": added[:25], "p_reorder": 0.0, "p_dup": m["p_dup"] * 0.8,
            "legal_drop": 0.0, "legal_change": 0.0, "legal_changes": [], "legal_add": m["legal_add"],
            "legal_added": m["legal_added"],
            "p_legal_first": no["legal_first"], "p_the": no["the_prefix"], "p_honorific": no["honorific"],
            "p_ms": m["p_ms"], "p_services": no["services_suffix"], "p_bracket": no["bracket"],
            "p_paren": m["p_paren"] * no["bracket"] / max(n["bracket"], 1e-9), "p_id": no["id_tag"],
            "p_junk": no["junk_prefix"], "junk": m["junk"], "p_dig4let": no["dig4let"], "p_accent": no["accent"],
            "p_hyphen": no["hyphen"], "p_dspace": no["dspace"], "p_allcaps": no["allcaps"],
            "p_alllower": no["alllower"], "aka_markers": m["aka_markers"],
            "a_empty": ao["empty"], "a_allcaps": ao["allcaps"], "a_fake_null": ao["fake_null"],
            "a_hash": max(0.0, ao["starts_hash"] - ao["double_hash"]), "a_dhash": ao["double_hash"],
            "a_hno": ao["hno_prefix"], "a_pobox": ao["pobox"], "a_zpad": ao["zero_pad"], "a_dspace": ao["dspace"],
            "a_dup_adj": ao["dup_adjacent"], "a_state_first": m["a_state_first"], "a_abbr": m["a_abbr"],
            "a_unit_keep": m["a_unit_keep"],
            "a_hn": {"equal": 1.0}, "a_city": {"equal": 0.9, "typo": m["a_city"].get("typo", 0) * 0.5,
                                                "other": 0.1 - m["a_city"].get("typo", 0) * 0.5},
            "a_ncomp_diff": {"0": 1}, "a_state_style": rates["state_style_orphan"][key],
            "a_indic_state": ao["indic"],
        }
        prof["src"][src] = {"match": m, "orphan": o}
    # orphan base construction (US: 6 % of non-decoy orphans keep an S1 house number, India 40 %; train m2 study)
    # self-check calibration (it1): the train detectors re-run on synthetic true pairs (smoke universes) must return
    # the train rates; ops that other ops also trigger (dup words via legal changes, drops via replacements) or that
    # hit a subset (legal-first needs a legal token left) are rescaled so the DETECTED rate matches train.
    for src in ("S2", "S3"):
        m = prof["src"][src]["match"]
        m["p_dup"] *= 0.6 if base == "US" else 0.3
        m["p_legal_first"] *= 2.0 if base == "US" else 1.3
        m["p_paren"] *= 2.0 if base == "US" else 1.45
        m["p_drop"] += 0.025
        m["p_add"] = max(0.0, m["p_add"] - 0.03)
        if base == "India":
            m["p_typo"] *= 1.2
            m["legal_change"] *= 0.85
            m["a_zpad"] *= 1.4
            m["p_tg_ap"] = 0.19          # train: S1 Telangana -> record Andhra Pradesh on 19 % of true pairs
            # S2 body is upper-case on 98.3 % of rows (state component excluded); S3 never
            m["a_allcaps"] = 0.983 if src == "S2" else 0.0
            # S1 India already carries 3.7 % adjacent duplicates: add only the excess
            m["a_dup_adj"] = 0.0   # S1 India already carries 3.7 % adjacent duplicates (+ drops create more)
        o = prof["src"][src]["orphan"]
        if base == "India":
            o["a_allcaps"] = m["a_allcaps"]
            o["a_dup_adj"] = 0.0
        m["a_city_incorporated"] = 0.02
        m["a_street_typo"] = _fr_noise_train_rate("a_street_typo", base, src, 0.024 if base == "US" else 0.018)
        m["a_reorder_extra"] = 0.0      # it5 candidate (set by the build's --overlay / profile when enabled)
        prof["src"][src]["orphan"]["a_street_typo"] = m["a_street_typo"]
    if base == "India":
        # OOV Indic orphan names: normx indic_oov >= 1 rows (train S2 41,386 / S3 22,634; all orphans) over the
        # orphans that are not already in-vocab Indic (S2 537,254 x 0.77, S3 536,249 x 0.88)
        prof["src"]["S2"]["orphan"]["p_indic_oov"] = 41_386 / (537_254 * 0.77)
        prof["src"]["S3"]["orphan"]["p_indic_oov"] = 22_634 / (536_249 * 0.88)
    # it3 orphan composition (train, src/france/ovh_synth_rates measurement m3 -> synth_decoy_types_train.json):
    # US orphans: 21 % same name key at an S1's street + K (K in PLUS_K), 31 % S1 name + ONE suffix token at + K
    # (partners / holdings / group + 21 place words), 23 % other names at + K (median name tset 94: mostly noised
    # decoys; 27 % unrelated names), 24 % elsewhere.  India: 4 % / 12 % / 46 % (India 'other' = coincidental
    # street-core + small house numbers, unrelated names) / 38 %.  Generation shares are set so that after the
    # orphan noise (house-number and name noise also hit orphans) the detected shares land near the train ones.
    dec = json.loads(DECOY_TYPES.read_text(encoding="utf-8")) if DECOY_TYPES.exists() else {}
    sfx = [(w, c) for w, c in dec.get(base, {}).get("suffix", []) if w not in ("center", "services", "partners")
           or base == "US" and w == "partners"]
    prof["orphan"] = {"p_keep_hn": 0.06, "p_keep_name": 0.10, "p_add_token": 0.45,
                      "p_swap_token": 0.25,
                      # it5: + orphans at an EXACT S1 address (m4, train): unrelated name 'coloc' (US 0.048 / S1,
                      # India 0.372 / S1), S1 name with one token phonetically edited 'variant' (0.006 / 0.004:
                      # +yn, +a, +r, a->i, i->u, e->o, c->k, s->z ...) or replaced 'vrepl' (0.012 / 0.014), India
                      # also S1 name + 1 token (0.022) and legal-only change (0.007) at the same address
                      "types": ({"equal": 0.26, "suffix": 0.38, "rname": 0.24, "free": 0.055, "coloc": 0.04,
                                 "variant": 0.005, "vrepl": 0.01} if base == "US" else
                                {"equal": 0.045, "suffix": 0.14, "rname": 0.08, "free": 0.38, "coloc": 0.31,
                                 "variant": 0.0035, "vrepl": 0.012, "suffix0": 0.018, "equal0": 0.006}),
                      "suffixes": sfx[:30] or [("group", 1), ("holdings", 1)],
                      "foreign_share": 0.0}
    prof["orphan"]["country"] = country
    for src in ("S2", "S3"):
        m, o = prof["src"][src]["match"], prof["src"][src]["orphan"]
        # it4: orphans carry the matched records' house-number noise EXCEPT drops (train orphans: house number
        # missing 1.3 % vs 14 % for matched records), and the same token / legal-form noise (real suffix decoys:
        # legal 'one side only' 35 %, name tset < 80 on 21 %; it3 orphans without that noise under-produced both)
        o["a_hn"] = {k: v for k, v in m["a_hn"].items() if k != "drop"}
        # it5: orphans keep the legal-form noise but NOT the token noise: with token noise (it4) the +K decoys lost
        # their name key (equal 0.165 / +1 token 0.227 / other 0.552 per S1 vs real 0.203 / 0.300 / 0.354); without
        # it (it3) they matched (0.203 / 0.290 / 0.377)
        for k in ("legal_drop", "legal_change", "legal_changes", "legal_add", "legal_added"):
            o[k] = m[k]
        # it5: extra address-component reordering for both roles (A-noise a_reorder: 25.6 % US / 24.2 % India of
        # train true pairs have a different component order than the S1; it4 produced ~13 %)
        m["a_reorder_extra"] = 0.13
        o["a_reorder_extra"] = 0.13
    if country == "France":
        france_defaults(prof)
    return prof


def france_defaults(prof: dict) -> None:
    """France starting profile = the US name/address model + the France-specific operations, at the LABEL-FREE whole-
    pool / pseudo-pair rates of eda_outputs/03e_france.md (sections 3.2 / 4) and 02_data_health.md (5.2-5.4).
    Whole-pool rates mix matched and orphan records; they are applied to both roles.  The A-noise pseudo-pair file
    (data_cache/fr/ovh/fr_noise_rates.json, key `synth_profile_overlay`) overwrites any of them."""
    fr = {  # France-only address / name operations
        "fr_dept": 0.318, "fr_noregion": 0.319,      # 03e: department instead of region / neither
        "fr_abbr": 0.376,                              # 03e: French street-type abbreviation (R, BD, AV, ALL, IMP ...)
        "fr_no": 0.163,                                # 03e: N / No / # / (n) prefix
        "fr_bis": 0.057,                               # 03e: bis / ter / letter suffix
        "fr_st": 0.017,                                # 03e: St- / St.- city alias
        "fr_cityonly": 0.037,                          # 03e: city-only address
        "fr_curly": 0.0076, "fr_quote": 0.0005,        # 03e: curly apostrophe / stray quote
        "fr_reorder": 0.152,                           # 03e: component reordering (S1 13.8 %)
    }
    for src in ("S2", "S3"):
        for role in ("match", "orphan"):
            q = prof["src"][src][role]
            q.update(fr)
            q["a_fake_null"] = 0.0                     # 03e: fake-null components 0.0 % in France
            q["a_zpad"] = 0.033                        # 03e: zero-pad 3.3 %
            q["a_pobox"] = 0.0
            q["a_hno"] = 0.0
            q["a_abbr"] = 0.0                          # US street types: replaced by fr_abbr
            q["a_state_first"] = 0.0                   # replaced by fr_reorder
            q["a_unit_keep"] = 0.5
            q["a_hn"] = {"equal": 0.97, "digit_change": 0.01, "digit_drop": 0.01, "minus12": 0.005, "drop": 0.005}
            q["a_city"] = {"equal": 0.94, "typo": 0.05, "other": 0.01}   # 03e: street-name typo 5.8 %
            q["p_dig4let"] = 0.002                     # 03e: digit-for-letter 0.2 %
            q["p_bracket"] = 0.017                     # 03e: bracket tag 1.7 %
            q["p_junk"] = 0.006                        # 03e: junk prefix 0.6 %
            q["p_domain"] = 0.035 if role == "match" else 0.004
            q["p_legal_first"] = 0.05                  # 03e: legal form first 5.0 %
            q["p_honorific"] = 0.0
            q["p_ms"] = 0.0
            q["p_the"] = 0.0
            q["p_accent"] = 0.10                       # 02: 24.5 % accented S2/S3 names vs 15.7 % in S1
            q["p_acronym"] = 0.026 if role == "match" else 0.0   # 03e: 1.66 % of records, ~all matched
            q["p_indic_given_vocab"] = 0.0
        prof["src"][src]["match"]["p_allcaps"] = 0.208 if src == "S2" else 0.056     # 02 5.2
        prof["src"][src]["match"]["p_alllower"] = 0.065
        prof["src"][src]["match"]["a_allcaps"] = 0.95 if src == "S2" else 0.0
        prof["src"][src]["orphan"]["a_allcaps"] = prof["src"][src]["match"]["a_allcaps"]
    prof["orphan"]["p_keep_hn"] = 0.06
    # 06b_suffix_tokens.csv (label-free): France +K suffix decoys; 03e: equal-name +K pairs 0.269 / S1
    # France orphans: ~2.07 per S1 (5.53 records per S1 - 3.46 matches); +K equal-name 0.269 / S1 (03e 3.4) and +K
    # suffix decoys 0.236 / S1 (06b: 61K pairs at d in K / 259K S1) are measured label-free; the split of the rest
    # between unrelated names at +K and elsewhere is NOT measurable for France (US 0.28 / 0.08, India 0.08 / 0.72)
    prof["orphan"]["types"] = {"equal": 0.13, "suffix": 0.115, "rname": 0.335, "free": 0.305, "coloc": 0.10,
                               "variant": 0.005, "vrepl": 0.01}   # same-address types: US-like, unmeasured for France
    prof["orphan"]["suffixes"] = [("France", 20270), ("Groupe", 11603), ("Developpement", 11089),
                                  ("Participations", 9046), ("Distribution", 8613), ("Holding", 8277),
                                  ("International", 8058)]


FR_NAME_MAP = {  # A-noise pattern -> generator key (MATCH role), rates = france_corrected per source
    "n_acronym": "p_acronym", "n_domain": "p_domain", "n_handle": "p_handle", "n_aka": "p_aka", "n_id_tag": "p_id",
    "n_bracket": "p_bracket", "n_paren_added": "p_paren", "n_junk_prefix": "p_junk", "n_honorific": "p_honorific",
    "n_ms_prefix": "p_ms", "n_services_suffix": "p_services", "n_double_space": "p_dspace", "n_dup_token": "p_dup",
    "n_hyphen_added": "p_hyphen", "n_upper": "p_allcaps", "n_lower": "p_alllower", "n_accent_injected": "p_accent",
    "n_d4l": "p_dig4let", "n_typo": "p_typo", "n_scramble": "p_replace", "n_word_dropped": "p_drop",
    "n_word_added": "p_add", "n_brand_replaced": "p_brand", "n_token_reorder": "p_reorder",
    "n_legal_first": "p_legal_first", "n_legal_dotted": "fr_legal_dotted", "n_tag_dropped": "fr_tag_drop",
    "n_amp_changed": "fr_amp",
    "a_empty": "a_empty", "a_fake_null": "a_fake_null", "a_zero_pad": "a_zpad", "a_prefix_added": "fr_no",
    "a_state_first": "fr_state_first", "a_street_typo": "a_street_typo", "a_city_alias": "fr_st",
    "a_hash": "a_hash", "a_upper": "a_allcaps", "a_suf_added": "fr_bis", "a_city_only": "fr_cityonly",
    "a_curly_both": "fr_curly",
}
FR_COND_MAP = {"n_legal_dropped|n_legal_s1": "legal_drop", "n_legal_added|no S1 legal": "legal_add",
               "a_type_abbrev|a_type_s1": "fr_abbr", "a_state_alt_form|a_state_s1": "fr_dept",
               "a_state_dropped|a_state_s1": "fr_noregion", "a_hn_dropped|a_hn_s1": "_hn_drop"}


def overlay_from_fr_noise(d: dict) -> dict:
    """Map the A-noise France file (data_cache/fr/ovh/fr_noise_rates.json: patterns[*][S2|S3].france_corrected and
    conditional rates) onto the generator's France profile keys (MATCH role).  Unmapped patterns are ignored."""
    ov: dict = {"src": {"S2": {"match": {}}, "S3": {"match": {}}}, "overlay_mapped": []}
    for pat, key in FR_NAME_MAP.items():
        v = d.get("patterns", {}).get(pat)
        if not v:
            continue
        for src in ("S2", "S3"):
            x = v.get(src, {}).get("france_corrected")
            if x is not None:
                ov["src"][src]["match"][key] = float(x)
        ov["overlay_mapped"].append(pat)
    for pat, key in FR_COND_MAP.items():
        v = d.get("conditional", {}).get(pat)
        if not v:
            continue
        for src in ("S2", "S3"):
            x = v.get(src, {}).get("france_corrected")
            if x is not None:
                ov["src"][src]["match"][key] = float(x)
        ov["overlay_mapped"].append(pat)
    for src in ("S2", "S3"):
        m = ov["src"][src]["match"]
        if "_hn_drop" in m:
            h = m.pop("_hn_drop")
            ch = float(d["patterns"].get("a_hn_changed", {}).get(src, {}).get("france_corrected", 0.01))
            m["a_hn"] = {"equal": max(0.0, 1 - h - ch), "drop": h, "digit_change": ch / 2, "digit_drop": ch / 2}
        # the France decoy suffixes and the noise tails also appear on TRUE pairs (06b: d = 0 share)
        tails = d.get("details", {}).get("fr_added_tokens_tail", {}).get(src, {}).get("top")
        if tails:
            m["added_words"] = [[w, c] for w, c in tails[:25]]
        lt = d.get("details", {}).get("fr_legal_transition(s1>rec)", {}).get(src, {}).get("top")
        if lt:
            m["legal_added"] = [[b, c] for ab, c in lt for a, b in [ab.split(">")] if a == "" and b][:10] or None
            if m["legal_added"] is None:
                m.pop("legal_added")
        m["legal_change"] = float(d["patterns"].get("n_legal_changed", {}).get(src, {}).get("france_corrected", 0))
        m["legal_changes"] = []
    return ov


def _deep_update(d: dict, u: dict) -> dict:
    for k, v in u.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            _deep_update(d[k], v)
        else:
            d[k] = v
    return d


def load_profile(country: str, overlay: dict | str | Path | None = None) -> dict:
    rates = json.loads(RATES.read_text(encoding="utf-8"))
    prof = default_profile(country, rates)
    if overlay is None and country == "France" and FR_RATES.exists():
        overlay = FR_RATES
    if isinstance(overlay, (str, Path)):
        ov = json.loads(Path(overlay).read_text(encoding="utf-8"))
        prof["overlay_source"] = str(overlay)
        if isinstance(ov, dict) and "patterns" in ov:          # the A-noise France file
            overlay = overlay_from_fr_noise(ov)
        else:
            ov = ov.get("synth_profile_overlay", ov) if isinstance(ov, dict) else {}
            overlay = ov if isinstance(ov, dict) else None
    if overlay:
        _deep_update(prof, overlay)
        for src in ("S2", "S3"):   # orphans follow the (overlaid) matched-record token / legal noise
            m, o = prof["src"][src]["match"], prof["src"][src]["orphan"]
            for k in ("legal_drop", "legal_change", "legal_changes", "legal_add", "legal_added", "a_street_typo"):
                if k in m:
                    o[k] = m[k]
            o["a_hn"] = {k: v for k, v in m["a_hn"].items() if k != "drop"}
    return prof


# ---------------------------------------------------------------------------------------------------------------------
# Indic reverse dictionary (latin token -> native token per script) from the learned translit dictionary
# ---------------------------------------------------------------------------------------------------------------------
_REV: dict = {}


def indic_reverse() -> dict:
    if _REV:
        return _REV
    d = pl.read_parquet(ROOT / "eda_outputs" / "03b_indic_token_dict.parquet",
                        columns=["indic_token", "latin_token", "latin_canon", "support", "script", "alt_latin"])
    rev: dict = {}
    for tok, lt, lc, sup, scr, alt in d.sort("support", descending=True).iter_rows():
        for key in (lt, lc, alt):
            if key and (scr, key) not in rev:
                rev[(scr, key)] = tok
    _REV.update(rev)
    return _REV


# ---------------------------------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------------------------------
def _choice_w(rng: random.Random, table) -> str:
    """table: dict value -> weight, or list of [value, weight]."""
    items = list(table.items()) if isinstance(table, dict) else [(a, b) for a, b in table]
    tot = sum(float(w) for _, w in items)
    x = rng.random() * tot
    for v, w in items:
        x -= float(w)
        if x <= 0:
            return v
    return items[-1][0]


def _cap(t: str) -> str:
    return t[:1].upper() + t[1:] if t else t


def _is_legal(t: str) -> bool:
    return SR.fold(t).lower().strip(".,()[]") in SR.LEGAL_TOKENS


def _is_content(t: str) -> bool:
    k = SR.fold(t).lower().strip(".,()[]&")
    return bool(k) and k not in SR.LEGAL_TOKENS and k not in SR.FILLER and k not in SR.HON_LOW


def _typo(rng: random.Random, w: str) -> str:
    if len(w) < 3:
        return w
    i = rng.randrange(1, len(w))
    op = rng.random()
    if op < 0.3:    # substitution
        c = rng.choice(LETTERS)
        c = c.upper() if w[i].isupper() else c
        return w[:i] + c + w[i + 1:]
    if op < 0.55 and i < len(w) - 1:  # transposition
        return w[:i] + w[i + 1] + w[i] + w[i + 2:]
    if op < 0.8:    # deletion
        return w[:i] + w[i + 1:]
    c = w[i - 1] if rng.random() < 0.5 else rng.choice(LETTERS)   # insertion / duplication
    return w[:i] + c + w[i:]


def _scramble(rng: random.Random, w: str) -> str:
    if len(w) < 3:
        return w + rng.choice(LETTERS)
    mid = list(w[1:])
    rng.shuffle(mid)
    s = w[0] + "".join(mid)
    if rng.random() < 0.4 and len(s) > 4:
        j = rng.randrange(1, len(s))
        s = s[:j] + s[j + 1:]
    return s


def _brand(rng: random.Random) -> str:
    n = rng.choice([2, 2, 3, 3, 3])
    s = "".join(rng.choice(CONS) + rng.choice(VOWELS) for _ in range(n))
    if rng.random() < 0.5:
        s += rng.choice(CONS + "x")
    return s.capitalize()


def _accent(rng: random.Random, s: str) -> str:
    idx = [i for i, c in enumerate(s) if c in ACCENT]
    if not idx:
        return s
    i = rng.choice(idx)
    return s[:i] + rng.choice(ACCENT[s[i]]) + s[i + 1:]


def _dig4let(rng: random.Random, s: str) -> str:
    idx = [i for i, c in enumerate(s) if c in DIG4LET and 0 < i]
    if not idx:
        return s
    w = [DIG4LET_W[s[i]] for i in idx]
    i = rng.choices(idx, weights=w)[0]
    return s[:i] + DIG4LET[s[i]] + s[i + 1:]


def _space_op(rng: random.Random, s: str, rep: str) -> str:
    idx = [i for i, c in enumerate(s) if c == " " and 0 < i < len(s) - 1 and s[i - 1] != " " and s[i + 1] != " "]
    if not idx:
        return s
    i = rng.choice(idx)
    return s[:i] + rep + s[i + 1:]


# ---------------------------------------------------------------------------------------------------------------------
# name noise
# ---------------------------------------------------------------------------------------------------------------------
LEGAL_SURFACE = {"inc": "Inc", "llc": "LLC", "corp": "Corp", "corporation": "Corporation", "ltd": "Ltd", "lp": "LP",
                 "co": "Co", "pc": "PC", "limited": "Limited", "llp": "LLP", "company": "Company",
                 "incorporated": "Incorporated", "private": "Private", "pvt": "Pvt", "group": "Group",
                 "public": "Public", "sarl": "SARL", "sas": "SAS", "eurl": "EURL", "sa": "SA"}


class NameNoiser:
    def __init__(self, country: str, prof: dict):
        self.country = country
        self.prof = prof
        self.rev = indic_reverse() if country == "India" else {}
        self.vocab = {k for (_, k) in self.rev} if self.rev else set()

    # -- kinds ---------------------------------------------------------------------------------------------------
    def domain(self, rng, toks: list[str]) -> str:
        t = [re.sub(r"[^a-z0-9]", "", SR.fold(x).lower()) for x in toks]
        t = [x for x in t if x]
        if rng.random() < 0.5:
            t2 = [x for x in t if x not in SR.LEGAL_TOKENS]
            t = t2 or t
        if len(t) > 1 and rng.random() < 0.4:
            i = rng.randrange(len(t))
            j = rng.randrange(i + 1, len(t) + 1)
            t = t[i:j]
        s = "".join(t) or "biz"
        s = s + ".com"
        r = rng.random()
        if r < 0.1:
            s = "www." + s
        elif r < 0.2:
            s = s.upper()
        if rng.random() < 0.12:
            s = _dig4let(rng, s)
        if rng.random() < 0.05:
            s += f" #{rng.randrange(10000, 99999)}"
        return s

    def handle(self, rng, toks: list[str]) -> str:
        t = [re.sub(r"[^a-z0-9]", "", SR.fold(x).lower()) for x in toks if _is_content(x)] or ["biz"]
        s = "@" + "".join(t[: rng.choice([1, 2, 2, 3])])
        return _dig4let(rng, s) if rng.random() < 0.1 else s

    def acronym(self, toks: list[str]) -> str | None:
        c = [x for x in toks if _is_content(x) and x[:1].isalpha()
             and SR.fold(x).lower().strip("()") not in ("france", "india", "ets", "ste", "fils")]
        if len(c) < 2:
            return None
        return "".join(x[0].upper() for x in c[:5])

    def indic(self, rng, toks: list[str], state: str | None, mixed: bool) -> str | None:
        scr = STATE_SCRIPT.get(state or "")
        if not scr:
            return None
        keys = [re.sub(r"[^a-z0-9]", "", x.lower()) for x in toks]
        if not keys or any(k not in self.vocab for k in keys if k):
            return None
        out = []
        for x, k in zip(toks, keys):
            n = self.rev.get((scr, k))
            if n is None:
                return None
            if k in ("pvt", "ltd"):
                n += "."
            out.append(n)
        if mixed and len(out) >= 2:
            cut = rng.randrange(1, len(out))
            if rng.random() < 0.5:
                out = out[:cut] + toks[cut:]
            else:
                out = toks[:cut] + out[cut:]
        return " ".join(out)

    def indic_crude(self, toks: list[str], state: str | None) -> str | None:
        """Out-of-vocabulary Indic rendering (orphans only: train Indic names with an OOV token are 100 % orphans):
        a rule transliteration of the Latin tokens (indic_transliteration, ITRANS -> script); in-vocab tokens use the
        learned dictionary so that only the other tokens are OOV."""
        scr = STATE_SCRIPT.get(state or "")
        if not scr:
            return None
        keys = [re.sub(r"[^a-z0-9]", "", SR.fold(x).lower()) for x in toks]
        if all((not k) or k in self.vocab for k in keys):
            return None
        from indic_transliteration import sanscript
        target = getattr(sanscript, scr.upper() if scr != "Oriya" else "ORIYA")
        out = []
        for x in toks:
            k = re.sub(r"[^a-z0-9]", "", SR.fold(x).lower())
            if not k:
                continue
            n = self.rev.get((scr, k))
            if n is None:
                try:
                    n = sanscript.transliterate(k, sanscript.ITRANS, target)
                except Exception:
                    n = k
            out.append(n)
        return " ".join(out) if out else None

    # -- main -------------------------------------------------------------------------------------------------------
    def noise(self, rng: random.Random, name: str, state: str | None, p: dict, allow_kinds: bool = True) -> str:
        toks = name.split()
        if not toks:
            return name
        if allow_kinds:
            r = rng.random()
            if r < p["p_domain"]:
                return self.domain(rng, toks)
            r -= p["p_domain"]
            if r < p["p_handle"]:
                return self.handle(rng, toks)
            r -= p["p_handle"]
            if r < p["p_acronym"]:
                a = self.acronym(toks)
                if a:
                    return a
            if p["p_indic_given_vocab"] > 0 and rng.random() < p["p_indic_given_vocab"]:
                s = self.indic(rng, toks, state, rng.random() < p["p_mixed_given_indic"])
                if s is not None:
                    return s
            if p.get("p_indic_oov", 0) > 0 and rng.random() < p["p_indic_oov"]:
                s = self.indic_crude(toks, state)
                if s is not None:
                    return s
        brand_prefix = None
        if allow_kinds and rng.random() < p["p_aka"]:
            brand_prefix = _brand(rng) + " " + _choice_w(rng, p["aka_markers"]) + " "
        if allow_kinds and rng.random() < p["p_brand"]:
            b = _brand(rng)
            lg = [t for t in toks if _is_legal(t)]
            if self.country == "India" and rng.random() < 0.3:
                b = rng.choice(["Mr", "Dr", "Ms"]) + " " + b
            elif lg and rng.random() < 0.5:
                b = b + " " + " ".join(lg)
            toks = b.split()
        else:
            toks = self.token_ops(rng, toks, p)
        s = " ".join(toks)
        s = self.surface_ops(rng, s, p)
        if brand_prefix:
            s = brand_prefix + s
        return s

    def token_ops(self, rng, toks: list[str], p: dict) -> list[str]:
        toks = list(toks)
        content_idx = [i for i, t in enumerate(toks) if _is_content(t)]
        # word drop (possibly several), or replacement by a scrambled / generic word
        r = rng.random()
        if r < p["p_drop"] + p["p_replace"] and len(content_idx) >= 1:
            k = int(_choice_w(rng, p["drop_count"]))
            k = min(k, max(1, len(content_idx) - 1)) if r < p["p_drop"] else 1
            for _ in range(k):
                content_idx = [i for i, t in enumerate(toks) if _is_content(t)]
                if not content_idx or (r < p["p_drop"] and len(content_idx) <= 1 and len(toks) <= 1):
                    break
                i = rng.choice(content_idx)
                if r < p["p_drop"]:
                    if len(content_idx) > 1 or len(toks) > 1:
                        del toks[i]
                else:
                    if rng.random() < 0.6:
                        toks[i] = _scramble(rng, toks[i])
                    else:
                        toks[i] = _cap(_choice_w(rng, p["added_words"]))
        if rng.random() < p["p_typo"] and toks:
            cand = [i for i, t in enumerate(toks) if len(t) >= 3 and t.isalpha()]
            if cand:
                i = rng.choice(cand)
                toks[i] = _typo(rng, toks[i])
        if rng.random() < p["p_add"] and p["added_words"]:
            toks.append(_cap(_choice_w(rng, p["added_words"])))
        if rng.random() < p["p_reorder"]:
            ci = [i for i, t in enumerate(toks) if _is_content(t)]
            if len(ci) >= 2:
                if rng.random() < 0.4:
                    vals = [toks[i] for i in ci][::-1]
                else:
                    j = rng.randrange(len(ci) - 1)
                    vals = [toks[i] for i in ci]
                    vals[j], vals[j + 1] = vals[j + 1], vals[j]
                for i, v in zip(ci, vals):
                    toks[i] = v
        # legal forms
        li = [i for i, t in enumerate(toks) if _is_legal(t)]
        if li:
            r = rng.random()
            if r < p["legal_drop"] and len(toks) > len(li):
                toks = [t for i, t in enumerate(toks) if i not in li]
                if toks and toks[-1].endswith(","):
                    toks[-1] = toks[-1][:-1] if rng.random() < 0.7 else toks[-1]
            elif r < p["legal_drop"] + p["legal_change"] and p["legal_changes"]:
                cur = " ".join(SR.fold(toks[i]).lower().strip(".,()") for i in li)
                opts = [(b, c) for ab, c in p["legal_changes"] for a, b in [ab.split(" -> ")] if a == cur]
                if opts:
                    new = _choice_w(rng, opts).split()
                    surf = [LEGAL_SURFACE.get(w, w.capitalize()) for w in new]
                    toks = toks[:li[0]] + surf + [t for i, t in enumerate(toks) if i > li[0] and i not in li]
        elif rng.random() < p["legal_add"] and p["legal_added"]:
            new = _choice_w(rng, p["legal_added"]).split()
            toks = toks + [LEGAL_SURFACE.get(w, w.capitalize()) for w in new]
        if rng.random() < p["p_dup"] and toks:
            i = len(toks) - 1 if rng.random() < 0.6 else rng.randrange(len(toks))
            toks.insert(i + 1, toks[i])
        if rng.random() < p["p_legal_first"]:
            li = [i for i, t in enumerate(toks) if _is_legal(t)]
            if li and li[0] > 0:
                lg = [toks[i] for i in li]
                toks = lg + [t for i, t in enumerate(toks) if i not in li]
        return toks

    def surface_ops(self, rng, s: str, p: dict) -> str:
        if p.get("fr_tag_drop", 0) and "(France)" in s and rng.random() < p["fr_tag_drop"] / 0.08:
            s = re.sub(r"\s*\(France\)", "", s)
        if p.get("fr_legal_dotted", 0) and rng.random() < p["fr_legal_dotted"] / 0.6:
            s = re.sub(r"\b(SARL|SASU|SAS|EURL|SNC|SCI|SA)\b", lambda m: ".".join(m.group(1)) + ".", s, count=1)
        if p.get("fr_amp", 0) and rng.random() < p["fr_amp"]:
            s = s.replace(" & ", " et ", 1) if " & " in s else s.replace(" et ", " & ", 1)
        if p.get("fr_quote", 0) and rng.random() < p["fr_quote"]:
            t = s.split()
            if len(t) >= 2:
                i = rng.randrange(1, len(t))
                t[i] = '"' + t[i].lower()
                s = " ".join(t)
        if p.get("fr_curly", 0) and "'" in s and rng.random() < p["fr_curly"] * 4:
            s = s.replace("'", "\u2019")
        if rng.random() < p["p_services"]:
            s += rng.choice([" Services", " Services", " Service", " Service Service", " SERVICES"])
        if rng.random() < p["p_bracket"]:
            t = s.split()
            if t:
                li = [i for i, x in enumerate(t) if _is_legal(x)]
                i = li[-1] if li and rng.random() < 0.8 else (len(t) - 1 if rng.random() < 0.6 else rng.randrange(len(t)))
                if len(t) > 1 or rng.random() < 0.3:
                    t[i] = "[" + t[i].strip("[]") + "]"
                else:
                    t.append("[" + _cap(_choice_w(rng, p["added_words"])) + "]")
                s = " ".join(t)
        if rng.random() < p["p_paren"]:
            t = s.split()
            li = [i for i, x in enumerate(t) if _is_legal(x)]
            if t and len(t) > 1:
                i = li[-1] if li else len(t) - 1
                t[i] = "(" + t[i].strip("()") + ")"
                s = " ".join(t)
        if rng.random() < p["p_id"]:
            s += f" ({'ID' if rng.random() < 0.9 else 'lD'}: {rng.randrange(10000, 99999)})"
        if rng.random() < p["p_hyphen"]:
            s = _space_op(rng, s, "-")
        if rng.random() < p["p_dig4let"]:
            s = _dig4let(rng, s)
        if rng.random() < p["p_accent"]:
            s = _accent(rng, s)
        r = rng.random()
        if r < p["p_allcaps"]:
            s = s.upper()
        elif r < p["p_allcaps"] + p["p_alllower"]:
            s = s.lower()
        if rng.random() < p["p_the"]:
            s = ("THE " if s.isupper() else "The ") + s
        if rng.random() < p["p_honorific"]:
            s = rng.choice(["Dr", "Mr", "Shri", "Smt", "Sri", "Mrs", "Shree"]) + " " + s
        if rng.random() < p["p_ms"]:
            s = rng.choice(["M/s ", "M/S ", "M/s. "]) + s
        if rng.random() < p["p_junk"] and p["junk"]:
            s = rng.choice(p["junk"]) + " " + s
        if rng.random() < p["p_dspace"]:
            s = _space_op(rng, s, "  ")
        return s


# ---------------------------------------------------------------------------------------------------------------------
# address noise
# ---------------------------------------------------------------------------------------------------------------------
_US_STATE_FULL: dict = {}
_IN_STATE: dict = {}


def _state_tables():
    if not _US_STATE_FULL:
        from src import normalize as N
        _US_STATE_FULL.update({k: " ".join(w.capitalize() for w in v.split()) for k, v in N._US_STATES.items()})
        for code, names in N._IN_STATES.items():
            eng = [n for n in names if not INDIC_RE.search(n) and len(n) > 2]
            nat = [n for n in names if INDIC_RE.search(n)]
            _IN_STATE[code] = (" ".join(w.capitalize() for w in eng[0].split()) if eng else code.upper(),
                               nat[0] if nat else None)
    return _US_STATE_FULL, _IN_STATE


FR_ABBR = {"rue": ["R", "R.", "RUE"], "avenue": ["AV", "Av.", "AVE", "Av"], "boulevard": ["BD", "Bd", "Blvd", "BLD"],
           "allee": ["ALL", "All.", "Allee"], "impasse": ["IMP", "Imp."], "route": ["RTE", "Rte"],
           "place": ["PL", "Pl."], "chemin": ["CHE", "Ch.", "Chem"], "square": ["SQ", "Sq"], "cours": ["CRS", "Crs"],
           "residence": ["RES", "R\u00e9s.", "Res"], "quai": ["Q", "QU"], "faubourg": ["FBG", "Fg"]}
FR_NO = ["N\u00b0 ", "N\u00ba ", "No. ", "N\u00b0", "# ", "No "]
FR_BIS = [" bis", " Bis", "BIS", " ter", " B", " A", "bis"]
_FR_CITY_DEPT: dict = {}


def fr_city_dept() -> dict:
    """city (folded, lower) -> most frequent department name written next to it in TEST France S2/S3 addresses
    (label-free test content; cached in data_cache/fr/ovh/fr_city_dept.json)."""
    if _FR_CITY_DEPT:
        return _FR_CITY_DEPT
    path = OVH / "fr_city_dept.json"
    if path.exists():
        _FR_CITY_DEPT.update(json.loads(path.read_text(encoding="utf-8")))
        return _FR_CITY_DEPT
    from collections import Counter
    from src import normalize as N
    depts = {d: r for r, ds in N._FR_DEPTS.items() for d in ds}
    regions = {x for v in N._FR_REGIONS.values() for x in v}
    cnt: dict = {}
    for f in ("test_s2", "test_s3"):
        a = pl.read_parquet(CACHE / f"{f}.parquet", columns=["business_address", "country"]).filter(
            pl.col("country") == "France")["business_address"].to_list()
        for addr in a:
            comps = [c.strip() for c in (addr or "").split(",") if c.strip()]
            keys = [re.sub(r"[^a-z]+", " ", SR.fold(c).lower()).strip() for c in comps]
            dk = [(c, k) for c, k in zip(comps, keys) if k in depts]
            if not dk:
                continue
            for c, k in zip(comps, keys):
                if k and k not in depts and k not in regions and not re.search(r"\d", c):
                    cnt.setdefault(k, Counter())[dk[0][0]] += 1
    out = {k: v.most_common(1)[0][0] for k, v in cnt.items() if sum(v.values()) >= 3}
    path.write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
    _FR_CITY_DEPT.update(out)
    return _FR_CITY_DEPT


_NUM_RE = re.compile(r"(?<![\w/-])(\d+)([A-Za-z]?)(?![\w/])")


class AddrNoiser:
    def __init__(self, country: str):
        self.country = country
        self.us_full, self.in_state = _state_tables()
        self.us_codes = {k.upper() for k in self.us_full}
        self.in_names = {}
        for code, (eng, nat) in self.in_state.items():
            self.in_names[eng.lower()] = code
        self.in_names.update({"orissa": "od", "odisha": "od", "tamilnadu": "tn", "nct of delhi": "dl"})
        if country == "France":
            from src import normalize as N
            self.fr_regions = {x: r for r, v in N._FR_REGIONS.items() for x in v}
            self.fr_region_name = {"hdf": "Hauts-de-France", "naq": "Nouvelle-Aquitaine", "pdl": "Pays de la Loire"}
            self.fr_depts = {r: v for r, v in N._FR_DEPTS.items()}
            self.fr_city_dept = fr_city_dept()

    def _is_city(self, c: str) -> bool:
        if not hasattr(self, "_cities"):
            from src import normalize as N
            self._cities = {x.lower() for x in getattr(N, "_INDIA_CITIES", set())}
        return c.strip().lower() in self._cities

    def parse(self, addr: str) -> dict:
        comps = [c.strip() for c in addr.split(",") if c.strip()]
        state, state_code = None, None
        rest = []
        for c in comps:
            k = c.strip()
            if state is None and self.country == "US" and k.upper() in self.us_codes and len(k) == 2:
                state, state_code = k, k.lower()
                continue
            if state is None and self.country == "India" and k.lower() in self.in_names:
                state, state_code = k, self.in_names[k.lower()]
                continue
            if state is None and self.country == "France":
                fk = re.sub(r"[^a-z]+", " ", SR.fold(k).lower()).strip()
                if fk in self.fr_regions:
                    state, state_code = k, self.fr_regions[fk]
                    continue
            rest.append(c)
        if self.country in ("US", "France"):
            street = [c for c in rest if re.search(r"\d", c) and not SR.UNIT_RE.match(c)]
            units = [c for c in rest if SR.UNIT_RE.match(c)]
            other = [c for c in rest if c not in street and c not in units]
            street = street[:1] + [c for c in street[1:]]
            comps2 = street + units + other
        else:
            units = []
            comps2 = rest
        return {"comps": comps2, "units": units, "state": state, "state_code": state_code}

    # ---------------------------------------------------------------------------------------------------------------
    def hn_op(self, rng, comps: list[str], kind: str) -> list[str]:
        for j, c in enumerate(comps):
            m = _NUM_RE.search(c)
            if not m:
                continue
            num, suf = m.group(1), m.group(2)
            if kind == "drop":
                new = (c[:m.start()] + c[m.end():]).strip(" -")
                if new:
                    comps[j] = re.sub(r"\s{2,}", " ", new)
                else:
                    del comps[j]
                return comps
            if kind == "digit_drop" and len(num) >= 2:
                num = num[1:] if rng.random() < 0.5 else num[:-1]
            elif kind == "digit_change":
                i = rng.randrange(len(num))
                d = rng.choice([x for x in "0123456789" if x != num[i]])
                num = (num[:i] + d + num[i + 1:]).lstrip("0") or d
            elif kind == "minus12":
                v = int(num) - rng.choice([1, 2])
                if v <= 0:
                    return comps
                num = str(v)
            elif kind == "other":
                if self.country == "US":
                    num = f"{num}-{int(num) + rng.choice([2, 4, 6, 8, 10])}" if rng.random() < 0.6 else num + "-"
                else:
                    num = f"{rng.randrange(1, 999)}-{num}" if rng.random() < 0.5 else f"{rng.randrange(1, 99)}/{num}"
            comps[j] = c[:m.start()] + num + suf + c[m.end():]
            return comps
        return comps

    def noise(self, rng: random.Random, parsed: dict, p: dict, src: str, cities_by_state: dict | None) -> str:
        if rng.random() < p["a_empty"]:
            return ""
        comps = list(parsed["comps"])
        units = parsed["units"]
        if units and rng.random() >= p["a_unit_keep"]:
            comps = [c for c in comps if c not in units]
        # India: component drops (district before the state; S3 truncation to number + city)
        if self.country == "India" and len(comps) >= 2:
            k = int(_choice_w(rng, p["a_ncomp_diff"]))
            if k < 0:
                if k <= -2 and len(comps) >= 3:
                    first = next((c for c in comps if re.search(r"\d", c)), comps[0])
                    keep = [first, comps[-1]] if comps[-1] != first else [first]
                    if rng.random() < 0.5 and len(comps) >= 4:
                        keep.append(comps[-2])
                    extra = [c for c in comps if c not in keep]
                    rng.shuffle(extra)
                    n_keep = max(0, len(comps) + k - len(keep))
                    comps = [c for c in comps if c in keep or c in extra[:n_keep]]
                else:
                    first = next((j for j, c in enumerate(comps) if re.search(r"\d", c)), -1)
                    cand = [j for j in range(len(comps)) if j != first] or [len(comps) - 1]
                    i = len(comps) - 1 if (rng.random() < 0.75 and (len(comps) - 1) in cand) else rng.choice(cand)
                    del comps[i]
            elif k > 0 and cities_by_state and parsed["state_code"] in cities_by_state:
                wrong = rng.choice(cities_by_state[parsed["state_code"]])
                comps.insert(rng.randrange(1, len(comps) + 1), wrong)
        # house number
        hk = _choice_w(rng, p["a_hn"])
        if hk != "equal":
            comps = self.hn_op(rng, comps, hk)
        # city (US: the last non-street component before the state)
        ck = _choice_w(rng, p["a_city"])
        if ck == "other" and self.country != "US":
            ck = "equal"   # India / France: 'other' city comes from the component drops / inserts above
        if ck in ("typo", "other") and comps:
            ci = len(comps) - 1
            if not re.search(r"\d", comps[ci]):
                if ck == "typo":
                    comps[ci] = _typo(rng, comps[ci])
                else:
                    r = rng.random()
                    if r < p.get("a_city_incorporated", 0.1):
                        comps[ci] = "Incorporated"
                    elif r < 0.45 and comps[ci]:
                        comps[ci] = comps[ci] + rng.choice(CITY_SUFFIXES)
                    elif cities_by_state and parsed["state_code"] in cities_by_state:
                        comps[ci] = rng.choice(cities_by_state[parsed["state_code"]])
        if self.country == "India" and src == "S3" and len(comps) >= 2 and rng.random() < 0.6:
            comps = [c for i, c in enumerate(comps) if i == 0 or c.lower() != comps[i - 1].lower()]
        if self.country == "India" and rng.random() < p["a_dup_adj"] and comps:
            i = rng.randrange(len(comps))
            comps.insert(i + 1, comps[i])
        if rng.random() < p["a_pobox"] and comps:
            comps.insert(1, rng.choice(["PMB", "PO Box"]) + f" {rng.randrange(100, 9999)}")
        # street-name typo (a letter edit in a non-numeric word of the first numbered component)
        if comps and rng.random() < p.get("a_street_typo", 0.0):
            j = next((i for i, c in enumerate(comps) if re.search(r"\d", c)), 0)
            w = comps[j].split(" ")
            cand = [i for i, x in enumerate(w) if len(x) >= 4 and x.isalpha()]
            if cand:
                i = rng.choice(cand)
                w[i] = _typo(rng, w[i])
                comps[j] = " ".join(w)
        # street-type abbreviations (US)
        if self.country == "US" and comps and rng.random() < p["a_abbr"]:
            comps[0] = " ".join(US_TYPE_ABBR.get(w, w) for w in comps[0].split(" "))
        # formatting of the first numbered component
        if comps:
            j = next((i for i, c in enumerate(comps) if re.search(r"\d", c)), None)
            if j is not None:
                c = comps[j]
                if rng.random() < p["a_zpad"]:
                    c = _NUM_RE.sub(lambda m: m.group(1).zfill(len(m.group(1)) + rng.choice([1, 2, 3])) + m.group(2),
                                    c, count=1)
                if rng.random() < p["a_hno"]:
                    pre = rng.choice(["H.NO", "NO", "NO.", "Plot", "Door No", "Hn", "H.no", "No"])
                    if rng.random() < 0.6:
                        c = f"{pre} {rng.randrange(1, 999)} " + c
                    else:
                        c = f"{pre} " + c
                comps[j] = c
        if comps:
            r = rng.random()
            if r < p["a_dhash"]:
                comps[0] = "##" + comps[0]
            elif r < p["a_dhash"] + p["a_hash"]:
                comps[0] = "#" + comps[0]
        if rng.random() < p["a_fake_null"] and comps:
            f = rng.choice(FAKE_NULLS)
            if rng.random() < 0.5 and len(comps) >= 2:
                comps[rng.randrange(1, len(comps))] = f
            else:
                comps.insert(rng.randrange(0, len(comps) + 1), f)
        if self.country == "France" and comps:
            comps = self.fr_ops(rng, comps, parsed, p)
        # it5: extra component reordering (A-noise a_reorder: record order differs from S1 on 25.6 % US / 24.2 %
        # India train pairs; S1 reordering + canonicalisation + state-first give ~13 %): city first or an adjacent swap
        if self.country != "France" and len(comps) >= 2 and rng.random() < p.get("a_reorder_extra", 0.0):
            if rng.random() < 0.6:
                comps = comps[-1:] + comps[:-1]
            else:
                i = rng.randrange(len(comps) - 1)
                comps[i], comps[i + 1] = comps[i + 1], comps[i]
        # case of the non-state components
        if rng.random() < p["a_allcaps"]:
            comps = [c.upper() for c in comps]
        elif src == "S3":
            comps = [" ".join(w[:1].upper() + w[1:].lower() if w[:1].isalpha() else w for w in c.split(" "))
                     for c in comps]
        # state component
        st = self.state_str(rng, parsed, p)
        if st:
            if rng.random() < p["a_state_first"] or (self.country == "France" and getattr(self, "_fr_state_first", False)):
                comps = [st] + comps
            else:
                comps = comps + [st]
        s = ", ".join(comps)
        if rng.random() < p["a_dspace"]:
            s = _space_op(rng, s, "  ")
        return s

    def fr_ops(self, rng, comps: list[str], parsed: dict, p: dict) -> list[str]:
        j = next((i for i, c in enumerate(comps) if _NUM_RE.search(c)), None)
        if j is not None:
            c = comps[j]
            if rng.random() < p.get("fr_abbr", 0):
                w = c.split(" ")
                for i, x in enumerate(w):
                    k = SR.fold(x).lower()
                    if k in FR_ABBR:
                        w[i] = rng.choice(FR_ABBR[k])
                        break
                c = " ".join(w)
            if rng.random() < p.get("fr_bis", 0):
                c = _NUM_RE.sub(lambda m: m.group(1) + rng.choice(FR_BIS), c, count=1)
            if rng.random() < p.get("fr_no", 0):
                m = _NUM_RE.search(c)
                if m and rng.random() < 0.1:
                    c = f"({m.group(1)})" + c[m.end():]
                else:
                    c = rng.choice(FR_NO) + c
            comps[j] = c
        for i, c in enumerate(comps):   # city: St- alias (rate is over all records; ~20 % of cities are Saint-)
            if i != j and re.match(r"^Saint[- ]", c) and rng.random() < p.get("fr_st", 0) / 0.2:
                comps[i] = re.sub(r"^Saint[- ]", rng.choice(["St-", "St.-", "ST-", "St "]), c)
        if rng.random() < p.get("fr_curly", 0):
            comps = [c.replace("'", "\u2019") for c in comps]
        if rng.random() < p.get("fr_cityonly", 0):
            city = [c for i, c in enumerate(comps) if i != j and not re.search(r"\d", c)]
            comps = city[-1:] if city else comps
        if len(comps) >= 2 and rng.random() < p.get("fr_reorder", 0):
            comps = comps[-1:] + comps[:-1]      # city first
        self._fr_state_first = rng.random() < p.get("fr_state_first", 0.0)
        return comps

    def state_str(self, rng, parsed: dict, p: dict) -> str | None:
        code = parsed["state_code"]
        if self.country == "France":
            if code is None:
                return parsed["state"]
            r = rng.random()
            if r < p.get("fr_noregion", 0):
                return None
            if r < p.get("fr_noregion", 0) + p.get("fr_dept", 0):
                city = next((c for c in parsed["comps"][::-1] if not re.search(r"\d", c)), "")
                d = self.fr_city_dept.get(re.sub(r"[^a-z]+", " ", SR.fold(city).lower()).strip())
                if d is None and self.fr_depts.get(code):
                    d = "-".join(w.capitalize() for w in rng.choice(self.fr_depts[code][:3]).split())
                return d or parsed["state"]
            return self.fr_region_name.get(code, parsed["state"])
        if code is None:
            return parsed["state"]
        style = _choice_w(rng, p["a_state_style"]) if p["a_state_style"] else "code"
        if self.country == "US":
            if style == "full":
                return self.us_full.get(code, code.upper())
            return code.upper()
        if code == "tg" and rng.random() < p.get("p_tg_ap", 0.0):
            code = "ap"
        eng, nat = self.in_state.get(code, (parsed["state"], None))
        if style == "none":   # native script (train: 'none' rows are native-script states)
            return nat or eng
        if style == "code":
            return code.upper()
        return eng


# ---------------------------------------------------------------------------------------------------------------------
# universe generation (parallel over chunks)
# ---------------------------------------------------------------------------------------------------------------------
def _sample_nsn(rng: random.Random, table: list) -> tuple[int, int]:
    x = rng.random()
    for a, b, w in table:
        x -= w
        if x <= 0:
            return int(a), int(b)
    return int(table[-1][0]), int(table[-1][1])


_W: dict = {}


def _init_worker(country: str, prof: dict, cities_by_state: dict, s1_pool: list):
    _W.update(country=country, prof=prof, nn=NameNoiser(country, prof), an=AddrNoiser(country), cities=cities_by_state,
              pool=s1_pool)


DECOY_LEGAL = {  # legal forms the decoys switch to (real val decoy examples: 'LP -> Inc', 'Private Limited -> LLP')
    "US": ["LLC", "Inc", "Corp", "Ltd", "Co", "LP", "PC", "Corporation", "Company", "Inc."],
    "India": ["LLP", "Limited", "Public Limited", "Private Limited", "Pvt Ltd", "Ltd", "Pvt. Ltd."],
    "France": ["SARL", "SAS", "SASU", "EURL", "SA", "SCI", "SNC", "EI"],
}


def decoy_legal(rng: random.Random, toks: list[str], country: str) -> list[str]:
    """it4: the generator's same-name hard negatives differ from the S1 in the LEGAL FORM (real val, same name key at
    S1 street + K, y=0: legal feature 'different' 53 % / 'one side only' 45 % / same 1.3 % (US); India 80 % / 17 % /
    3.5 %).  S1 with a legal form -> replace it by another; S1 without -> append one."""
    opts = DECOY_LEGAL.get(country, DECOY_LEGAL["US"])
    li = [i for i, t in enumerate(toks) if _is_legal(t)]
    if li:
        cur = " ".join(SR.fold(toks[i]).lower().strip(".,()") for i in li)
        new = [o for o in opts if SR.fold(o).lower().replace(".", "") != cur]
        body = [t for i, t in enumerate(toks) if i not in li]
        if body and body[-1].endswith(","):
            body[-1] = body[-1][:-1]
        return body + rng.choice(new).split()
    return toks + rng.choice(opts).split()


VARIANT_EDITS = [  # m4 top one-token edits of same-address orphans (US + India, counts)
    ("ins", "yn", 1076), ("ins", "a", 920), ("rep", ("a", "i"), 829), ("ins", "r", 502), ("rep", ("i", "u"), 379),
    ("rep", ("e", "o"), 389), ("rep", ("o", "a"), 291), ("rep", ("c", "k"), 291), ("rep", ("s", "z"), 286),
    ("rep", ("k", "c"), 180), ("rep", ("x", "ks"), 171), ("rep", ("ph", "f"), 150), ("rep", ("u", "e"), 147),
    ("ins", "v", 212), ("ins", "l", 163), ("ins", "er", 253), ("ins", "n", 217), ("ins", "m", 119),
    ("rep", ("a", "e"), 76), ("rep", ("u", "a"), 73), ("rep", ("qu", "kw"), 67), ("ins", "s", 97), ("ins", "e", 51),
    ("rep", ("i", "y"), 83), ("ins", "i", 74)]


def variant_token(rng: random.Random, w: str) -> str:
    """Generator-style phonetic name variant of one token (append or substitute), case-preserving."""
    for _ in range(6):
        kind, arg, _w = VARIANT_EDITS[rng.choices(range(len(VARIANT_EDITS)),
                                                  weights=[e[2] for e in VARIANT_EDITS])[0]]
        lw = w.lower()
        if kind == "ins":
            out = lw + arg
        else:
            a, b = arg
            idx = [i for i in range(len(lw)) if lw.startswith(a, i)]
            if not idx:
                continue
            i = rng.choice(idx)
            out = lw[:i] + b + lw[i + len(a):]
        return out.upper() if w.isupper() else (out.capitalize() if w[:1].isupper() else out)
    return w + "yn"


def self_rname(rng: random.Random, pool: list, op: dict) -> list[str]:
    """Unrelated orphan name: a universe S1 name kept (generic clone) or recombined with a content token of another
    S1 (swap and / or one extra token; train orphan names carry ~0.4-0.5 more content tokens than S1 names)."""
    toks = pool[rng.randrange(len(pool))][0].split()
    if rng.random() < op["p_keep_name"]:
        return decoy_legal(rng, toks, op.get("country", "US"))
    y = pool[rng.randrange(len(pool))][0].split()
    yc = [t for t in y if _is_content(t)]
    ci = [i for i, t in enumerate(toks) if _is_content(t)]
    if not yc:
        return decoy_legal(rng, toks, op.get("country", "US"))
    do_swap = bool(ci) and rng.random() < op["p_swap_token"] / (op["p_swap_token"] + op["p_add_token"])
    if do_swap:
        toks[rng.choice(ci)] = rng.choice(yc)
    if not do_swap or rng.random() < op["p_add_token"]:
        ci = [i for i, t in enumerate(toks) if _is_content(t)]
        pos = (ci[-1] + 1) if ci else 0
        toks.insert(pos if rng.random() < 0.6 else rng.randrange(0, len(toks) + 1), rng.choice(yc))
    return toks


def _gen_chunk(args):
    """args: (chunk_id, seed, jobs); jobs: list of (kind, owner_id, name, addr, state_code, n_s2, n_s3 | src)."""
    chunk_id, seed, jobs = args
    rng = random.Random(seed * 1_000_003 + chunk_id)
    nn, an, prof, cities, pool = _W["nn"], _W["an"], _W["prof"], _W["cities"], _W["pool"]
    op = prof["orphan"]
    out = []
    for job in jobs:
        kind = job[0]
        if kind in ("match", "ghost"):
            _, owner, name, addr, state = job[:5]
            n2, n3 = _sample_nsn(rng, prof["nsn"])
            parsed = an.parse(addr)
            for src, n in (("S2", n2), ("S3", n3)):
                p = prof["src"][src]["match"]
                for _ in range(n):
                    out.append((src, owner, kind, nn.noise(rng, name, state, p), an.noise(rng, parsed, p, src, cities)))
        elif kind in ("coloc", "variant", "vrepl", "suffix0", "equal0"):
            # hard negatives at the EXACT S1 address (same house number)
            _, owner, name, addr, state, src = job
            parsed = an.parse(addr)
            toks = name.split()
            ci = [i for i, t in enumerate(toks) if _is_content(t) and t.isalpha()]
            if kind == "coloc" or not ci:
                toks = self_rname(rng, pool, op)
            elif kind == "variant":
                i = rng.choice(ci)
                toks[i] = variant_token(rng, toks[i])
            elif kind == "vrepl":
                y = [t for t in pool[rng.randrange(len(pool))][0].split() if _is_content(t)]
                toks[rng.choice(ci)] = rng.choice(y) if (y and rng.random() < 0.7) else _brand(rng)
            elif kind == "suffix0":
                li = [i for i, t in enumerate(toks) if _is_legal(t)]
                toks.insert(li[0] if li else len(toks), _choice_w(rng, op["suffixes"]).capitalize())
            else:
                toks = decoy_legal(rng, toks, an.country)
            p = prof["src"][src]["orphan"]
            out.append((src, None, "decoy" if kind != "coloc" else "orphan_a",
                        nn.noise(rng, " ".join(toks), state, p), an.noise(rng, parsed, p, src, cities)))
        elif kind in ("equal", "suffix", "rname"):
            # hard negatives at an S1 street address + K (the base S1 may be outside the universe = foreign)
            _, owner, name, addr, state, src = job
            parsed = an.parse(addr)
            k = rng.choice(PLUS_K)
            comps = list(parsed["comps"])
            j = next((i for i, c in enumerate(comps) if _NUM_RE.search(c)), None)
            if j is None:
                kind = "free"
            else:
                m = _NUM_RE.search(comps[j])
                comps[j] = comps[j][:m.start()] + str(int(m.group(1)) + k) + m.group(2) + comps[j][m.end():]
                parsed = dict(parsed, comps=comps)
                toks = name.split()
                if kind == "equal":
                    toks = decoy_legal(rng, toks, an.country)
                if kind == "suffix":
                    li = [i for i, t in enumerate(toks) if _is_legal(t)]
                    pos = li[0] if li else len(toks)
                    toks.insert(pos, _choice_w(rng, op["suffixes"]).capitalize())
                elif kind == "rname":
                    toks = self_rname(rng, pool, op)
                p = prof["src"][src]["orphan"]
                out.append((src, None, "decoy" if kind != "rname" else "orphan_k",
                            nn.noise(rng, " ".join(toks), state, p), an.noise(rng, parsed, p, src, cities)))
                continue
            _, _, name, addr, state, src = job
            toks = self_rname(rng, pool, op)
            parsed = an.parse(addr)
            p = prof["src"][src]["orphan"]
            out.append((src, None, "orphan", nn.noise(rng, " ".join(toks), state, p),
                        an.noise(rng, parsed, p, src, cities)))
        else:  # 'free' orphan: unrelated name at another S1's street with a new house number
            _, _, name, addr, state, src = job
            toks = self_rname(rng, pool, op)
            parsed = an.parse(addr)
            if rng.random() >= op["p_keep_hn"]:
                comps = list(parsed["comps"])
                j = next((i for i, c in enumerate(comps) if _NUM_RE.search(c)), None)
                if j is not None:
                    donor = pool[rng.randrange(len(pool))][1]
                    md = _NUM_RE.search(donor)
                    newn = md.group(1) if md else str(rng.randrange(1, 9999))
                    m = _NUM_RE.search(comps[j])
                    comps[j] = comps[j][:m.start()] + newn + comps[j][m.end():]
                    parsed = dict(parsed, comps=comps)
            p = prof["src"][src]["orphan"]
            out.append((src, None, "orphan", nn.noise(rng, " ".join(toks), state, p),
                        an.noise(rng, parsed, p, src, cities)))
    return out


def generate_universe(s1: pl.DataFrame, country: str, prof: dict, *, ghost_s1: pl.DataFrame | None = None,
                      n_orphans: dict | None = None, decoys_per_s1: float = 0.0, seed: int = 0, n_jobs: int = 8,
                      foreign_s1: pl.DataFrame | None = None,
                      chunk: int = 20_000, id_offset: int = 900_000_000) -> tuple[pl.DataFrame, dict]:
    """See module docstring.  s1 / ghost_s1 need entity_id, business_name, business_address and state_code (the
    normalizer's code, used for the Indic script and the city tables)."""
    import multiprocessing as mp
    rng = random.Random(seed)
    s1r = s1.select("entity_id", "business_name", "business_address", "state_code").rows()
    gh = ghost_s1.select("entity_id", "business_name", "business_address", "state_code").rows() \
        if ghost_s1 is not None and ghost_s1.height else []
    # city tables per state from the universe S1 (label-free), for wrong-locality / other-city noise
    an = AddrNoiser(country)
    cities: dict = {}
    for _, _, a, stc in s1r[: 400_000]:
        pr = an.parse(a)
        if pr["state_code"] and pr["comps"]:
            c = pr["comps"][-1]
            if not re.search(r"\d", c):
                cities.setdefault(pr["state_code"], []).append(c)
    cities = {k: v[:5000] for k, v in cities.items()}
    jobs = [("match", e, n, a, st) for e, n, a, st in s1r] + [("ghost", e, n, a, st) for e, n, a, st in gh]
    n_orphans = n_orphans or {"S2": 0, "S3": 0}
    op = prof["orphan"]
    fr_rows = foreign_s1.select("entity_id", "business_name", "business_address", "state_code").rows() \
        if foreign_s1 is not None and foreign_s1.height else []
    types = list(op["types"].items())
    orph_jobs = []
    n_dec = 0
    for src in ("S2", "S3"):
        for _ in range(n_orphans[src]):
            base = fr_rows if (fr_rows and rng.random() < op.get("foreign_share", 0.0)) else s1r
            e, n, a, st = base[rng.randrange(len(base))]
            t = _choice_w(rng, types)
            if t == "free":
                _, _, a2, st2 = s1r[rng.randrange(len(s1r))]
                orph_jobs.append(("free", None, n, a2, st2, src))
            else:
                n_dec += t != "rname"
                orph_jobs.append((t, e, n, a, st, src))
    dec_jobs = []
    all_jobs = jobs + orph_jobs
    chunks = [(i, seed, all_jobs[s:s + chunk]) for i, s in enumerate(range(0, len(all_jobs), chunk))]
    pool_names = [(r[1], r[2]) for r in s1r]
    if n_jobs > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(n_jobs, initializer=_init_worker, initargs=(country, prof, cities, pool_names)) as pool:
            res = pool.map(_gen_chunk, chunks, chunksize=1)
    else:
        _init_worker(country, prof, cities, pool_names)
        res = [_gen_chunk(c) for c in chunks]
    rows = [r for part in res for r in part]
    df = pl.DataFrame(rows, schema=["src", "owner_s1", "kind", "business_name", "business_address"], orient="row")
    df = df.with_row_index("_i").with_columns(
        entity_id=pl.col("src") + "-" + (pl.col("_i").cast(pl.Int64) + id_offset).cast(pl.String),
        country=pl.lit(country)).drop("_i")
    df = df.select("entity_id", "business_name", "business_address", "country", "src", "owner_s1", "kind")
    st = {"records": df.height, **{f"{k}": int(v) for k, v in df.group_by("kind").len().iter_rows()},
          "decoys_requested": n_dec, "s1": len(s1r), "ghost_s1": len(gh), "foreign_s1": len(fr_rows)}
    return df, st


if __name__ == "__main__":   # smoke: 2,000 train S1 of each country, print a few clusters
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    s1 = pl.read_parquet(CACHE / "train_s1.parquet", columns=["entity_id", "business_name", "business_address",
                                                              "country"])
    ns = pl.read_parquet(CACHE / "norm_train_s1.parquet", columns=["entity_id", "state_code"])
    for c in ("US", "India"):
        x = s1.filter(pl.col("country") == c).sample(2000, seed=1).join(ns, on="entity_id")
        prof = load_profile(c)
        df, st = generate_universe(x, c, prof, n_orphans={"S2": 500, "S3": 500}, decoys_per_s1=0.1, n_jobs=1)
        print(c, st)
        for e in x.head(6).iter_rows(named=True):
            print("S1 |", e["business_name"], "|", e["business_address"])
            for r in df.filter(pl.col("owner_s1") == e["entity_id"]).iter_rows(named=True):
                print("   ", r["src"], "|", r["business_name"], "|", r["business_address"])
        for r in df.filter(pl.col("kind") != "match").head(8).iter_rows(named=True):
            print(" ", r["kind"], r["src"], "|", r["business_name"], "|", r["business_address"])
