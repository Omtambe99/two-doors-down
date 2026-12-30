"""Indic -> Latin transliteration and Latin accent folding for comparison keys (see eda_outputs/03b_transliteration.md).

Recommended method (decided in 03b):
  1. NFKC, drop ZWNJ/ZWJ/soft-hyphen, fold curly quotes.
  2. Tokenize on anything that is not a letter / combining mark / digit (so "प्रा. लि." -> ["प्रा", "लि"]).
  3. Indic token -> learned back-transliteration dictionary (eda_outputs/03b_indic_token_dict.parquet, learned from
     train-role owner pairs only).  Multi-word values are allowed ("एलएलपी" -> "llp").
  4. Uncovered Indic token -> own rule-based romanizer (`romanize_indic`, all 9 scripts, schwa deletion, nukta,
     chillus, Tamil aytham) -> optional snap to a Latin vocabulary through the phonetic `skeleton` key.
  5. Latin text -> NFKD + drop combining marks + small ligature map (oe, ae, o-slash, sharp-s, ...), lowercase.

Pure standard library + (optionally) polars/pyarrow to read the dictionary.  No GPL code: unidecode is NOT used.

Public API
  to_latin(name: str) -> str                 lowercase ASCII-folded Latin tokens joined by ' ' (apply to BOTH sides:
                                             Latin variants are canonicalised: sree->shree, laxmi->lakshmi,
                                             jay->jai, shiv->shiva, pvt->private, ltd->limited)
  to_latin_batch(names: list[str]) -> list    same, memoised per token (fast on millions of rows)
  fold_latin(s) -> str                        accent/ligature fold + lowercase (for Latin-only text, e.g. France)
  romanize_indic(token) -> str                rule-based fallback, no dictionary
  indic_oov_count(name) -> int                Indic tokens outside the dictionary (train: >=1 => orphan, 100 %)
  set_snap_vocabulary({token: count})         optional skeleton snap of OOV tokens (default off)
  skeleton(latin_token) -> str               coarse phonetic consonant key
  IN_STATE_NATIVE : dict native-script state -> English state (learned, see 03b_state_map.parquet)
  INDIC_LEGAL     : dict Indic legal token -> latin legal token (learned, see 03b_legal_map.parquet)
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DICT_PATH = ROOT / "eda_outputs" / "03b_indic_token_dict.parquet"
STATE_PATH = ROOT / "eda_outputs" / "03b_state_map.parquet"
LEGAL_PATH = ROOT / "eda_outputs" / "03b_legal_map.parquet"
CANON_PATH = ROOT / "eda_outputs" / "03b_latin_canon.parquet"

# ----------------------------------------------------------------------------------------------------------------------
# Scripts
# ----------------------------------------------------------------------------------------------------------------------
SCRIPT_BASES = {
    0x0900: "Devanagari", 0x0980: "Bengali", 0x0A00: "Gurmukhi", 0x0A80: "Gujarati", 0x0B00: "Oriya",
    0x0B80: "Tamil", 0x0C00: "Telugu", 0x0C80: "Kannada", 0x0D00: "Malayalam",
}
INDO_ARYAN = {"Devanagari", "Bengali", "Gurmukhi", "Gujarati", "Oriya"}  # final/medial schwa is deleted
INDIC_RE = re.compile(r"[\u0900-\u0D7F]")
# letters + digits + combining marks (py `re` \w excludes Indic vowel signs / virama, so add the blocks explicitly,
# minus dandas U+0964/5 and the abbreviation signs U+0970 / U+0AF0, which act as separators like '.')
_TOKEN_RE = re.compile(r"(?:[^\W_]|[\u0300-\u036F\u0900-\u0963\u0966-\u096F\u0971-\u0AEF\u0AF1-\u0D7F])+")
_DROP = dict.fromkeys(map(ord, "\u200B\u200C\u200D\u00AD\uFEFF"), None)


def script_of(ch: str) -> str | None:
    cp = ord(ch)
    if 0x0900 <= cp <= 0x0D7F:
        return SCRIPT_BASES[cp & ~0x7F]
    return None


def token_script(tok: str) -> str | None:
    for ch in tok:
        s = script_of(ch)
        if s:
            return s
    return None


# offsets inside a 128-code-point block (ISCII-parallel layout shared by all 9 scripts)
_INDEP_V = {0x04: "a", 0x05: "a", 0x06: "a", 0x07: "i", 0x08: "i", 0x09: "u", 0x0A: "u", 0x0B: "ri", 0x0C: "li",
            0x0D: "e", 0x0E: "e", 0x0F: "e", 0x10: "ai", 0x11: "o", 0x12: "o", 0x13: "o", 0x14: "au",
            0x60: "ri", 0x61: "li", 0x72: "a", 0x73: "o", 0x74: "o", 0x75: "au", 0x76: "u", 0x77: "u"}
_CONS = {0x15: "k", 0x16: "kh", 0x17: "g", 0x18: "gh", 0x19: "n", 0x1A: "ch", 0x1B: "chh", 0x1C: "j", 0x1D: "jh",
         0x1E: "n", 0x1F: "t", 0x20: "th", 0x21: "d", 0x22: "dh", 0x23: "n", 0x24: "t", 0x25: "th", 0x26: "d",
         0x27: "dh", 0x28: "n", 0x29: "n", 0x2A: "p", 0x2B: "ph", 0x2C: "b", 0x2D: "bh", 0x2E: "m", 0x2F: "y",
         0x30: "r", 0x31: "r", 0x32: "l", 0x33: "l", 0x34: "l", 0x35: "v", 0x36: "sh", 0x37: "sh", 0x38: "s",
         0x39: "h",
         # precomposed nukta letters (Devanagari 0958-095F, Bengali/Oriya/Gurmukhi equivalents)
         0x58: "q", 0x59: "kh", 0x5A: "g", 0x5B: "z", 0x5C: "r", 0x5D: "rh", 0x5E: "f", 0x5F: "y",
         0x78: "d", 0x79: "z", 0x7A: "y", 0x7B: "g", 0x7C: "j", 0x7E: "d", 0x7F: "b"}
_VSIGN = {0x3E: "a", 0x3F: "i", 0x40: "i", 0x41: "u", 0x42: "u", 0x43: "ri", 0x44: "ri", 0x45: "e", 0x46: "e",
          0x47: "e", 0x48: "ai", 0x49: "o", 0x4A: "o", 0x4B: "o", 0x4C: "au", 0x4F: "o", 0x56: "ai", 0x57: "au",
          0x62: "li", 0x63: "li", 0x3A: "e", 0x3B: "e", 0x55: ""}
_VIRAMA = {0x4D, 0x3B + 0x100}  # 0x4D everywhere (Malayalam 0D3B/0D3C handled below)
_NUKTA_MAP = {"k": "q", "kh": "kh", "g": "g", "j": "z", "d": "r", "dh": "rh", "ph": "f", "y": "y", "b": "b",
              "t": "t", "s": "s", "l": "l", "r": "r", "n": "n", "p": "f", "v": "v"}
_SPECIAL = {  # absolute code points with script-specific meaning
    0x09CE: ("C", "t"),  # Bengali khanda ta
    0x09F0: ("C", "r"), 0x09F1: ("C", "w"),  # Assamese ra / wa
    0x0B71: ("C", "w"),  # Oriya wa
    0x0A75: ("C", "y"),  # Gurmukhi yakash
    0x0A70: ("N", "n"),  # Gurmukhi tippi (nasal)
    0x0A71: ("G", ""),  # Gurmukhi addak (gemination)
    0x0B83: ("A", ""),  # Tamil aytham
    0x0D7A: ("F", "n"), 0x0D7B: ("F", "n"), 0x0D7C: ("F", "r"), 0x0D7D: ("F", "l"), 0x0D7E: ("F", "l"),
    0x0D7F: ("F", "k"), 0x0D54: ("F", "m"), 0x0D55: ("F", "y"), 0x0D56: ("F", "l"),  # Malayalam chillus
    0x0D4E: ("F", "r"),  # Malayalam dot reph
    0x0D3B: ("V", ""), 0x0D3C: ("V", ""),  # Malayalam vertical-bar / circular virama
    0x0970: ("S", ""), 0x0AF0: ("S", ""), 0x0964: ("S", ""), 0x0965: ("S", ""),  # abbreviation signs, dandas
}
_TAMIL_OVERRIDE = {0x1A: "s", 0x1F: "t", 0x24: "th", 0x34: "zh"}  # Tamil ச ~ s in English loans


def romanize_indic(tok: str) -> str:
    """Rule-based romanization of one Indic token (any of the 9 scripts), English-oriented, lowercase ASCII.

    Latin characters inside the token are passed through (lowercased).  Unknown code points are dropped.
    """
    tok = unicodedata.normalize("NFC", tok).translate(_DROP)
    script = token_script(tok)
    if script == "Malayalam":  # റ്റ = /tt/ (English t), ന്റ = /nt/
        tok = tok.replace("\u0D31\u0D4D\u0D31", "\u0D1F").replace("\u0D28\u0D4D\u0D31", "\u0D28\u0D4D\u0D1F")
    elif script == "Tamil":  # ற்ற = /tr/ ~ English t, ன்ற = /ndr/
        tok = tok.replace("\u0BB1\u0BCD\u0BB1", "\u0B9F").replace("\u0BA9\u0BCD\u0BB1", "\u0BA9\u0BCD\u0B9F")
    units: list[list] = []  # [kind, text, inherent_vowel_flag]; kind: C (consonant w/o vowel yet), V, X (other)
    tamil = script == "Tamil"
    aytham = False
    for ch in tok:
        cp = ord(ch)
        if not (0x0900 <= cp <= 0x0D7F):
            if ch.isascii() and ch.isalnum():
                units.append(["X", ch.lower(), False])
            continue
        off = cp & 0x7F
        sp = _SPECIAL.get(cp)
        if sp:
            kind, val = sp
            if kind == "C":
                units.append(["C", val, True])
            elif kind == "F":  # final consonant (chillu) - no inherent vowel
                units.append(["C", val, False])
            elif kind == "N":
                units.append(["X", val, False])
            elif kind == "V" and units and units[-1][0] == "C":
                units[-1][2] = False
            elif kind == "A":
                aytham = True
            continue
        if off in _CONS:
            c = _CONS[off]
            if tamil and off in _TAMIL_OVERRIDE:
                c = _TAMIL_OVERRIDE[off]
            if aytham:  # Tamil ஃப = f, ஃஜ = z
                c = {"p": "f", "j": "z"}.get(c, c)
                aytham = False
            units.append(["C", c, True])
        elif off in _INDEP_V:
            units.append(["V", _INDEP_V[off], False])
        elif off in _VSIGN:
            if units and units[-1][0] == "C" and units[-1][2]:
                units[-1][1] += _VSIGN[off]
                units[-1][2] = False
                units[-1].append("v")  # has explicit vowel
            else:
                units.append(["V", _VSIGN[off], False])
        elif off == 0x4D:  # virama
            if units and units[-1][0] == "C":
                units[-1][2] = False
                units[-1].append("h")  # halant
        elif off == 0x3C:  # nukta
            if units and units[-1][0] == "C":
                base = units[-1][1]
                units[-1][1] = _NUKTA_MAP.get(base, base)
        elif off in (0x01, 0x02):  # candrabindu / anusvara
            units.append(["X", "n", False])
        elif off == 0x03:  # visarga
            units.append(["X", "h", False])
        elif 0x66 <= off <= 0x6F:
            units.append(["X", str(off - 0x66), False])
    # anusvara before labials -> m
    for i, u in enumerate(units):
        if u[0] == "X" and u[1] == "n" and i + 1 < len(units) and units[i + 1][0] == "C" \
                and units[i + 1][1][:1] in ("p", "b", "m"):
            u[1] = "m"
    # schwa deletion for Indo-Aryan scripts: final, and medial V C _ C V (Ohala)
    n = len(units)
    if script in INDO_ARYAN and n:
        def ends_vowel(u):
            return u[0] == "V" or (u[0] == "C" and (u[2] or (len(u) > 3 and u[3] == "v")))

        # medial
        for i in range(1, n - 1):
            u = units[i]
            if u[0] == "C" and u[2] and ends_vowel(units[i - 1]):
                nx = units[i + 1]
                if nx[0] == "C" and (nx[2] or (len(nx) > 3 and nx[3] == "v")):
                    u[2] = False
        # final (ignore trailing nasal/visarga markers)
        j = n - 1
        while j >= 0 and units[j][0] == "X" and units[j][1] in ("n", "m", "h"):
            j -= 1
        if j > 0 and units[j][0] == "C" and units[j][2]:
            units[j][2] = False
    out = []
    for u in units:
        out.append(u[1] + ("a" if u[0] == "C" and u[2] else ""))
    return "".join(out)


# ----------------------------------------------------------------------------------------------------------------------
# Latin folding
# ----------------------------------------------------------------------------------------------------------------------
_LIG = str.maketrans({"œ": "oe", "Œ": "oe", "æ": "ae", "Æ": "ae", "ø": "o", "Ø": "o", "ß": "ss", "ł": "l", "Ł": "l",
                      "đ": "d", "Đ": "d", "ð": "d", "þ": "th", "ı": "i", "’": "'", "‘": "'", "‛": "'", "`": "'",
                      "´": "'", "“": '"', "”": '"', "«": '"', "»": '"', "°": " ", "º": " ", "–": "-",
                      "—": "-", "\x1a": "'", "½": " 1/2 "})
# inherited mojibake (UTF-8 read as cp1252, keeps C1 controls): 'â\x80\x99' -> ', 'Â\x80\x93' -> -, then drop C1
_MOJI_RE = re.compile("[\u00c2\u00e2\u00c3][\u0080-\u00bf]{1,2}")
_MOJI_MAP = {"\u0080\u0099": "'", "\u0080\u0098": "'", "\u0080\u0093": "-", "\u0080\u0094": "-",
             "\u0080\u009c": '"', "\u0080\u009d": '"', "\u0080¦": " "}
_C1_RE = re.compile("[\u0080-\u009f]")


def _fix_moji(m: re.Match) -> str:
    return _MOJI_MAP.get(m.group(0)[1:], " ")


def fold_latin(s: str) -> str:
    """Symmetric accent + ligature fold, lowercase.  'Crèche Œuvre N°9' -> 'creche oeuvre n 9'.

    '°' and 'º' both become a space ('N°9' and 'Nº9' -> 'n 9'); mojibake 'â\\x80\\x99' -> "'"; C1 controls dropped.
    """
    if _C1_RE.search(s):
        s = _C1_RE.sub("", _MOJI_RE.sub(_fix_moji, s))
    s = s.translate(_LIG).translate(_DROP)
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


# ----------------------------------------------------------------------------------------------------------------------
# French addresses (test-only country, no labels): mappings measured in 03b (eda_outputs/03b_fr_norm_freq.csv)
# ----------------------------------------------------------------------------------------------------------------------
# street-type abbreviations seen in S2/S3 (share of numbered addresses in S2: R 26 %, AV 4.0 %, AVE 1.6 %, ALL 1.8 %,
# BD 1.7 %, BLVD 0.4 %, PL 0.8 %, IMP 0.9 %, RTE 0.8 %, CH 0.5 %, CRS 0.3 %, Q 0.3 %, RES 0.07 %, PSG/PASS 0.1 %)
FR_STREET = {"r": "rue", "av": "avenue", "ave": "avenue", "aveue": "avenue", "bd": "boulevard", "blvd": "boulevard",
             "boul": "boulevard", "all": "allee", "imp": "impasse", "pl": "place", "ch": "chemin", "che": "chemin",
             "chem": "chemin", "rte": "route", "q": "quai", "qu": "quai", "sq": "square", "crs": "cours",
             "res": "residence", "psg": "passage", "pass": "passage", "fg": "faubourg", "fbg": "faubourg",
             "espl": "esplanade", "lot": "lotissement", "sent": "sentier", "prom": "promenade"}
_FR_STREET_ANYWHERE = {k: v for k, v in FR_STREET.items() if len(k) >= 3 and k not in ("all", "lot", "pass")} | {
    "st": "saint", "ste": "sainte", "bd": "boulevard", "av": "avenue", "pl": "place", "sq": "square"}
FR_SUFFIX = {"b": "bis", "t": "ter", "q": "quater"}  # '86 B Blvd' -> '86 bis boulevard'
# department -> region, derived label-free from city co-occurrence (purity >= 0.997, 03b_fr_dept_region.csv)
FR_DEPT_REGION = {"gironde": "nouvelle aquitaine", "nord": "hauts de france", "pas de calais": "hauts de france",
                  "loire atlantique": "pays de la loire", "charente": "nouvelle aquitaine"}
FR_STOP = {"de", "du", "des", "la", "le", "les", "d", "l", "a", "au", "aux", "et", "en", "sur"}
_FR_NUMPFX = re.compile(r"\b(?:n|no|num|numero)\s*\.?\s*(?=\d)")
_NUM_LETTER = re.compile(r"\b(\d+)([a-z])\b")


def fr_address_key(addr: str, drop_stop: bool = True) -> list[str]:
    """French address -> canonical token list (apply to S1 AND S2/S3).

    fold accents / mojibake, drop 'N°'/'Nº'/'No' number prefixes, strip leading zeros, '12B' -> '12 bis',
    street-type + Saint/St/Ste abbreviations -> full words, department component -> region, drop elided d'/l' and
    stop words (optional).  Order is preserved; compare as sets or sorted lists.
    """
    s = fold_latin(addr or "")
    comps = []
    for c in s.split(","):
        c = re.sub(r"[^a-z0-9]+", " ", c).strip()
        comps.append(FR_DEPT_REGION.get(c, c))
    s = " , ".join(comps)
    s = _FR_NUMPFX.sub(" ", s)
    s = _NUM_LETTER.sub(lambda m: f"{m.group(1)} {m.group(2)}", s)
    out: list[str] = []
    prev_num = False
    for t in s.split():
        if t == ",":
            prev_num = False
            continue
        if t.isdigit():
            out.append(t.lstrip("0") or "0")
            prev_num = True
            continue
        if prev_num and t in FR_SUFFIX:
            out.append(FR_SUFFIX[t])
            continue
        if prev_num and t in FR_STREET:
            t = FR_STREET[t]
        else:
            t = _FR_STREET_ANYWHERE.get(t, t)
        prev_num = t in ("bis", "ter", "quater")
        if drop_stop and t in FR_STOP:
            continue
        out.append(t)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Phonetic skeleton (coarse consonant key)
# ----------------------------------------------------------------------------------------------------------------------
_SK_DIGRAPH = [("chh", "S"), ("ch", "S"), ("sh", "S"), ("zh", "L"), ("ph", "P"), ("th", "T"), ("dh", "T"),
               ("kh", "K"), ("gh", "K"), ("bh", "P"), ("jh", "S"), ("ck", "K"), ("qu", "KP"), ("x", "KS"),
               ("wh", "P")]
_SK_SOFT_C = re.compile(r"c(?=[eiy])")
_SK_CLASS = {"p": "P", "b": "P", "f": "P", "v": "P", "w": "P", "t": "T", "d": "T", "k": "K", "g": "K", "c": "K",
             "q": "K", "s": "S", "z": "S", "j": "S", "m": "N", "n": "N", "l": "L", "r": "R"}


@lru_cache(maxsize=1 << 20)
def skeleton(tok: str) -> str:
    """Coarse phonetic consonant skeleton of a Latin token: 'healthcare' -> 'LTKR' (leading vowel kept as 'A').

    Classes: P={p,b,f,v,w,ph,bh}, T={t,d,th,dh}, K={k,g,c(hard),q,kh,gh}, S={s,z,j,ch,sh,c(soft),x->KS},
    N={m,n}, L, R.  Vowels, y and h are dropped, repeats collapsed.
    """
    s = tok.lower()
    s = _SK_SOFT_C.sub("s", s)
    for a, b in _SK_DIGRAPH:
        s = s.replace(a, b)
    out = []
    if s and s[0] in "aeiouy":
        out.append("A")
    for ch in s:
        c = _SK_CLASS.get(ch, ch if ch.isupper() or ch.isdigit() else "")
        if c and (not out or out[-1] != c):
            out.append(c)
    return "".join(out)


# ----------------------------------------------------------------------------------------------------------------------
# Tokenization
# ----------------------------------------------------------------------------------------------------------------------
def clean(s: str) -> str:
    return unicodedata.normalize("NFKC", s or "").translate(_DROP)


def tokens(s: str) -> list[str]:
    """Split on anything that is not a letter, combining mark or digit (NFKC first, ZWNJ/ZWJ removed)."""
    return _TOKEN_RE.findall(clean(s))


# ----------------------------------------------------------------------------------------------------------------------
# Learned maps (lazy)
# ----------------------------------------------------------------------------------------------------------------------
_MAPS: dict = {}


def _load_maps() -> dict:
    if _MAPS:
        return _MAPS
    d, st, lg, cn = {}, {}, {}, {}
    try:
        import pyarrow.parquet as pq
        if DICT_PATH.exists():
            t = pq.read_table(DICT_PATH, columns=["indic_token", "latin_canon"]).to_pydict()
            d = dict(zip(t["indic_token"], t["latin_canon"]))
        if CANON_PATH.exists():
            t = pq.read_table(CANON_PATH, columns=["variant", "canon"]).to_pydict()
            cn = {k: v for k, v in zip(t["variant"], t["canon"]) if k != v}
        if STATE_PATH.exists():
            t = pq.read_table(STATE_PATH, columns=["native", "state"]).to_pydict()
            st = dict(zip(t["native"], t["state"]))
        if LEGAL_PATH.exists():
            t = pq.read_table(LEGAL_PATH, columns=["indic_token", "latin_canon"]).to_pydict()
            lg = dict(zip(t["indic_token"], t["latin_canon"]))
    except Exception:  # pragma: no cover - maps are optional, fallback romanizer still works
        pass
    _MAPS.update(dict=d, state=st, legal=lg, canon=cn, vocab=None)
    return _MAPS


def set_snap_vocabulary(latin_tokens_with_counts: dict | None) -> None:
    """Optional: Latin vocabulary (token -> count), e.g. from the S1 names of the same country (label-free).

    Uncovered Indic tokens are then snapped to the most frequent vocabulary token with the same phonetic skeleton
    when the romanized form is close enough (rapidfuzz ratio >= SNAP_MIN).  Clears the token memo.
    """
    m = _load_maps()
    if not latin_tokens_with_counts:
        m["vocab"] = None
    else:
        by_sk: dict[str, list] = {}
        for w, c in latin_tokens_with_counts.items():
            if w.isascii() and w.isalpha() and len(w) >= 2:
                by_sk.setdefault(skeleton(w), []).append((c, w))
        for k in by_sk:
            by_sk[k].sort(reverse=True)
            by_sk[k] = by_sk[k][:25]
        m["vocab"] = by_sk
    _convert_token.cache_clear()


SNAP_MIN = 50.0  # tuned in 03b: freq-preferring snap, ratio >= 50 -> token exact 75.1 % vs 27.2 % unsnapped


def _snap(rom: str) -> str:
    """Most frequent vocabulary token with the same skeleton and rapidfuzz ratio >= SNAP_MIN, else `rom`."""
    vocab = _MAPS.get("vocab")
    if not vocab:
        return rom
    cands = vocab.get(skeleton(rom))
    if not cands:
        return rom
    from rapidfuzz.fuzz import ratio
    for c, w in cands:  # sorted by count, descending
        if ratio(rom, w) >= SNAP_MIN:
            return w
    return rom


@lru_cache(maxsize=1 << 21)
def _convert_token(tok: str) -> str:
    m = _load_maps()
    if not INDIC_RE.search(tok):
        f = fold_latin(tok)
        return m["canon"].get(f, f)
    v = m["dict"].get(tok)
    if v is not None:
        return v
    rom = romanize_indic(tok)
    return _snap(rom) if m.get("vocab") else rom


def to_latin(name: str) -> str:
    """Full name -> lowercase ASCII-folded Latin string, tokens joined by single spaces.

    Latin tokens are only accent-folded; Indic tokens go dictionary -> rule romanizer (-> optional skeleton snap).
    """
    if not name:
        return ""
    return " ".join(_convert_token(t) for t in tokens(name))


def to_latin_batch(names: list[str]) -> list[str]:
    """Vectorised-by-memo version of to_latin (token conversions are cached across the batch)."""
    _load_maps()
    conv = _convert_token
    out = []
    for name in names:
        if not name:
            out.append("")
            continue
        toks = tokens(name)
        out.append(" ".join(conv(t) for t in toks))
    return out


def indic_oov_count(name: str) -> int:
    """Number of Indic-script tokens NOT in the learned dictionary.

    In train, every Indic-name S2/S3 record with >= 1 such token is an orphan (64,020 / 64,020): the generator
    inserts one 'shop word' (Traders, Stores, Motors, ...) outside the 151-word transliteration table.
    """
    if not name or not INDIC_RE.search(name):
        return 0
    d = _load_maps()["dict"]
    return sum(1 for t in tokens(name) if INDIC_RE.search(t) and t not in d)


def canon_latin(s: str) -> str:
    """Latin-only helper: fold + tokenise + variant canonicalisation (sree->shree, pvt->private, ltd->limited...).

    Identical to to_latin() on Latin input; provided for clarity when building S1-side keys.
    """
    return to_latin(s)


def state_to_english(native: str) -> str | None:
    """Native-script Indian state name (e.g. 'महाराष्ट्र') -> English state ('Maharashtra'), learned map."""
    return _load_maps()["state"].get(clean(native).strip())


def __getattr__(name):  # lazy module attributes
    if name == "IN_STATE_NATIVE":
        return _load_maps()["state"]
    if name == "INDIC_LEGAL":
        return _load_maps()["legal"]
    if name == "INDIC_DICT":
        return _load_maps()["dict"]
    raise AttributeError(name)
