"""France normalization layer (overhaul step 1, "A3").  Report: eda_outputs/07_france_overhaul/a_norm_french_normalization.md

Design
------
The shared normalizer (src/normalize.py) already reproduces the France rows of data_cache/norm_test_*.parquet exactly
when re-run on the raw strings (checked: 0 differing cells on 1,694,445 France records).  This layer is therefore a
France-only RAW-STRING PRE-PASS + the unchanged normalizer + a few TOKEN POST-STEPS, so every derived column
(addr_clean, addr_tokens, house_number, addr_numbers, city, addr_empty, state_code, name_* , legal_form) stays
consistent by construction.  Every step is gated on country == 'France': rows of any other country are returned
exactly as they came in (verified by ovh_a_checks.py noop: 0 changed cells on every US / India train + test record).

Steps (toggles; `DEFAULT_STEPS` = the full layer minus the two S1-side name deletions `suffix` / `ets`)
  raw pre-pass (address)
    postal   5-digit postcodes (valid department prefix; standalone component or '<postcode> <city>', never
             '<number> <street type>'), 'Cedex [n]', 'BP / CS / TSA <n>' removed from the address; the postcode is kept in
             new columns fr_postcode / fr_dept / fr_pc_region (department -> region, full table below) and
             fr_pc_region_ok (postcode department region == state_code).
    numsfx   house-number suffixes to ONE canonical letter, like the normalizer's own bis -> b: ter / T -> t,
             quater / Q (+ street type) -> q ('12 bis' = house 12 + suffix b); new column hn_suffix (b / t / q / a-h)
             read off addr_clean.  One letter because street_core_expr skips 1-char tokens ('12 ter rue x' -> core x).
             Runs after `stype` (raw pre-pass order: postal, stype, numsfx, city).
    stype    street-type word in the type position (first word after the house number, or first word of a
             component): record-only abbreviations (q. -> quai, psg / pass -> passage, espl -> esplanade, bld / bvd ->
             boulevard, ...) and one-edit typos of a type word (aveue -> avenue, alele -> allee, oulevard -> boulevard,
             ...; data-driven map `type_map`, label-free: tokens that S1 rarely uses and that are one Damerau-Levenshtein
             edit from a type word).  The normalizer then maps the full word to its usual short form (avenue -> av).
    city     record address components that are one edit away from exactly one city of the vocabulary (normalized S1
             cities used by >= 20 France S1 + the normalizer's known France cities) -> that city (data-driven map
             `city_map`, label-free).
  token post-steps (names; France rows of the normalizer output)
    legal    French legal forms the shared normalizer does not know: 'ei', 'eirl'*, 'sel', 'selafa', 'selca', 'selasu',
             'selas'*, 'selarl'* and digit-noise spellings of every French form (5as -> sas, 5a -> sa, 5arl -> sarl,
             5ci -> sci, eur1 -> eurl, ...): removed from name_latin / name_core, added to legal_form
             (* already known to the normalizer; listed for completeness).  Dotted forms (S.A.R.L.) are joined by the
             normalizer already.  'SC' is NOT a legal form here: in S1 it is a leading initials token like 'GX', 'WY'.
    abbrev   name abbreviations only the records use, read off one-to-one token substitutions on address-anchored
             pairs (eda_outputs/07_france_overhaul/a_name_substitutions.csv): cie -> compagnie, frs -> freres,
             st -> saint, cb -> club.
    acr      acronym-only record names with accented capitals ('ÉPB', 'LÉ'): accents folded in the RAW name used by the
             acronym features (src/v1/features.ACR_RE only matches [A-Z]); name_latin is unchanged (already folded).
  optional (off by default; they delete S1-side name tokens, so they also merge S1 name keys)
    suffix   connector suffixes '& Fils', 'et Fils', '& Cie', 'et Compagnie', '& Associés', '+ Cie' removed from the raw
             name (both sides); the removed word is kept in fr_name_suffix.
    ets      'ets', 'etablissements', 'societe' tokens dropped from name_latin / name_core (if another token remains).
Decoy guard (06b): no step drops, merges or canonicalizes france / groupe / developpement / participations /
distribution / holding / international (asserted in `check_guard`).

Department table: all 101 departments (96 metropolitan incl. 2A / 2B, 5 overseas) with INSEE code and region; the
test uses Hauts-de-France (02 59 60 62 80), Nouvelle-Aquitaine (16 17 19 23 24 33 40 47 64 79 86 87) and Pays de la
Loire (44 49 53 72 85).

Public API
----------
build_context(raw_s1, raw_pool, s1_city) -> dict   label-free maps (type_map, city_map, city vocabulary), France rows
apply_layer(raw, steps, ctx, norm=None) -> (norm2, raw2, info)
    raw  : entity_id, business_name, business_address, country (one source's rows, any countries)
    norm : the normalizer output for the same rows (optional; used for non-France rows and when no raw step is on)
    norm2: src.normalize.OUTPUT_COLUMNS + entity_id, country + EXTRA_COLUMNS (null on non-France rows)
    raw2 : entity_id, business_name, business_address, country after the raw pre-pass (acr fold included)
raw_patterns(raw) -> per-record boolean pattern flags (coverage tables)
"""
from __future__ import annotations

import polars as pl

from src.normalize import _LEGAL_RANKED, normalize_records

FR = "France"
DECOY_SUFFIXES = ("france", "groupe", "developpement", "participations", "distribution", "holding", "international")
EXTRA_COLUMNS = ["fr_postcode", "fr_dept", "fr_pc_region", "fr_pc_region_ok", "hn_suffix", "fr_name_suffix"]
ALL_STEPS = ("postal", "stype", "numsfx", "city", "legal", "abbrev", "acr", "suffix", "ets")
DEFAULT_STEPS = ("postal", "stype", "numsfx", "city", "legal", "abbrev", "acr")
RAW_ADDR_STEPS = ("postal", "stype", "numsfx", "city")
RAW_NAME_STEPS = ("suffix",)

# ---------------------------------------------------------------------------------------------------------------------
# departments and regions (INSEE code, name, region code of src/normalize._FR_REGIONS; overseas codes added)
# ---------------------------------------------------------------------------------------------------------------------
REGION_NAMES = {
    "hdf": "Hauts-de-France", "naq": "Nouvelle-Aquitaine", "pdl": "Pays de la Loire", "idf": "Ile-de-France",
    "ara": "Auvergne-Rhone-Alpes", "bfc": "Bourgogne-Franche-Comte", "bre": "Bretagne", "cvl": "Centre-Val de Loire",
    "cor": "Corse", "ges": "Grand Est", "nor": "Normandie", "occ": "Occitanie", "pac": "Provence-Alpes-Cote d'Azur",
    "gua": "Guadeloupe", "mtq": "Martinique", "guf": "Guyane", "reu": "La Reunion", "myt": "Mayotte",
}
DEPARTMENTS: list[tuple[str, str, str]] = [
    ("01", "Ain", "ara"), ("02", "Aisne", "hdf"), ("03", "Allier", "ara"), ("04", "Alpes-de-Haute-Provence", "pac"),
    ("05", "Hautes-Alpes", "pac"), ("06", "Alpes-Maritimes", "pac"), ("07", "Ardeche", "ara"), ("08", "Ardennes", "ges"),
    ("09", "Ariege", "occ"), ("10", "Aube", "ges"), ("11", "Aude", "occ"), ("12", "Aveyron", "occ"),
    ("13", "Bouches-du-Rhone", "pac"), ("14", "Calvados", "nor"), ("15", "Cantal", "ara"), ("16", "Charente", "naq"),
    ("17", "Charente-Maritime", "naq"), ("18", "Cher", "cvl"), ("19", "Correze", "naq"), ("2A", "Corse-du-Sud", "cor"),
    ("2B", "Haute-Corse", "cor"), ("21", "Cote-d'Or", "bfc"), ("22", "Cotes-d'Armor", "bre"), ("23", "Creuse", "naq"),
    ("24", "Dordogne", "naq"), ("25", "Doubs", "bfc"), ("26", "Drome", "ara"), ("27", "Eure", "nor"),
    ("28", "Eure-et-Loir", "cvl"), ("29", "Finistere", "bre"), ("30", "Gard", "occ"), ("31", "Haute-Garonne", "occ"),
    ("32", "Gers", "occ"), ("33", "Gironde", "naq"), ("34", "Herault", "occ"), ("35", "Ille-et-Vilaine", "bre"),
    ("36", "Indre", "cvl"), ("37", "Indre-et-Loire", "cvl"), ("38", "Isere", "ara"), ("39", "Jura", "bfc"),
    ("40", "Landes", "naq"), ("41", "Loir-et-Cher", "cvl"), ("42", "Loire", "ara"), ("43", "Haute-Loire", "ara"),
    ("44", "Loire-Atlantique", "pdl"), ("45", "Loiret", "cvl"), ("46", "Lot", "occ"), ("47", "Lot-et-Garonne", "naq"),
    ("48", "Lozere", "occ"), ("49", "Maine-et-Loire", "pdl"), ("50", "Manche", "nor"), ("51", "Marne", "ges"),
    ("52", "Haute-Marne", "ges"), ("53", "Mayenne", "pdl"), ("54", "Meurthe-et-Moselle", "ges"), ("55", "Meuse", "ges"),
    ("56", "Morbihan", "bre"), ("57", "Moselle", "ges"), ("58", "Nievre", "bfc"), ("59", "Nord", "hdf"),
    ("60", "Oise", "hdf"), ("61", "Orne", "nor"), ("62", "Pas-de-Calais", "hdf"), ("63", "Puy-de-Dome", "ara"),
    ("64", "Pyrenees-Atlantiques", "naq"), ("65", "Hautes-Pyrenees", "occ"), ("66", "Pyrenees-Orientales", "occ"),
    ("67", "Bas-Rhin", "ges"), ("68", "Haut-Rhin", "ges"), ("69", "Rhone", "ara"), ("70", "Haute-Saone", "bfc"),
    ("71", "Saone-et-Loire", "bfc"), ("72", "Sarthe", "pdl"), ("73", "Savoie", "ara"), ("74", "Haute-Savoie", "ara"),
    ("75", "Paris", "idf"), ("76", "Seine-Maritime", "nor"), ("77", "Seine-et-Marne", "idf"), ("78", "Yvelines", "idf"),
    ("79", "Deux-Sevres", "naq"), ("80", "Somme", "hdf"), ("81", "Tarn", "occ"), ("82", "Tarn-et-Garonne", "occ"),
    ("83", "Var", "pac"), ("84", "Vaucluse", "pac"), ("85", "Vendee", "pdl"), ("86", "Vienne", "naq"),
    ("87", "Haute-Vienne", "naq"), ("88", "Vosges", "ges"), ("89", "Yonne", "bfc"),
    ("90", "Territoire de Belfort", "bfc"), ("91", "Essonne", "idf"), ("92", "Hauts-de-Seine", "idf"),
    ("93", "Seine-Saint-Denis", "idf"), ("94", "Val-de-Marne", "idf"), ("95", "Val-d'Oise", "idf"),
    ("971", "Guadeloupe", "gua"), ("972", "Martinique", "mtq"), ("973", "Guyane", "guf"), ("974", "La Reunion", "reu"),
    ("976", "Mayotte", "myt"),
]
DEPT_REGION = {c: r for c, _, r in DEPARTMENTS}
TEST_REGIONS = {r: [c for c, _, rr in DEPARTMENTS if rr == r] for r in ("hdf", "naq", "pdl")}


def postcode_dept(pc: str) -> str | None:
    """5-digit postcode -> department code (20xxx -> 2A (< 20200) / 2B; 97xxx -> 3-digit overseas code)."""
    if not pc or len(pc) != 5 or not pc.isdigit():
        return None
    if pc.startswith("97"):
        d = pc[:3]
    elif pc.startswith("20"):
        d = "2A" if int(pc) < 20200 else "2B"
    else:
        d = pc[:2]
    return d if d in DEPT_REGION else None


# ---------------------------------------------------------------------------------------------------------------------
# vocabularies
# ---------------------------------------------------------------------------------------------------------------------
FR_LEGAL = ["sarl", "sas", "sasu", "eurl", "sa", "sci", "snc", "scop", "scm", "scp", "selarl", "selas", "sca", "gie",
            "eirl", "ei", "sel", "selafa", "selca", "selasu"]
DIGIT_FIX = {"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t"}
LEGAL_RANK = {v[2:]: int(v[:2]) for v in _LEGAL_RANKED.values()}
for _i, _f in enumerate(("sel", "selafa", "selca", "selasu", "ei")):
    LEGAL_RANK.setdefault(_f, 90 + _i)
NAME_ABBREV = {"cie": "compagnie", "frs": "freres", "st": "saint", "cb": "club"}
ETS_TOKENS = ["ets", "etablissements", "societe"]
# full street-type words (accent-folded) -> themselves; the normalizer's _FR_TOK then shortens the ones it knows
TYPE_WORDS = ["rue", "avenue", "boulevard", "allee", "allees", "impasse", "place", "chemin", "route", "quai", "square",
              "cours", "cour", "faubourg", "residence", "passage", "esplanade", "promenade", "chaussee", "lotissement",
              "cite", "sentier", "venelle", "ruelle", "hameau", "domaine", "parvis", "digue", "sente", "mail", "clos",
              "parc", "rond", "voie", "square", "traverse", "montee", "carrefour", "galerie"]
# record-only abbreviations of type words (S1 never writes them; the normalizer does not map them)
TYPE_ABBREV = {"q": "quai", "psg": "passage", "pass": "passage", "espl": "esplanade", "bld": "boulevard",
               "bvd": "boulevard", "blv": "boulevard", "bvld": "boulevard", "bldv": "boulevard",
               "boulvard": "boulevard", "prom": "promenade", "qai": "quai", "qaui": "quai", "quia": "quai"}
# every token the normalizer already knows in the type position (never remapped)
KNOWN_TYPE = set(TYPE_WORDS) | {"r", "av", "ave", "bd", "blvd", "boul", "all", "imp", "pl", "che", "ch", "chem", "rte",
                                "qu", "sq", "crs", "fbg", "res", "resid", "rpt", "st", "ste", "saint", "sainte", "grande",
                                "grand", "petite", "petit", "la", "le", "les", "l", "de", "du", "des", "pas", "i", "eme",
                                "etage", "b", "t"}
# street-type words / abbreviations only (no articles): a word from this set after a number means "street", so
#   '<5 digits> <TYPE>' is a house number, not a postcode, and '<n> Q <TYPE>' / '<n> T <TYPE>' is a house suffix
TYPE_START = sorted(set(TYPE_WORDS) | set(TYPE_ABBREV) | {
    "r", "av", "ave", "bd", "blvd", "boul", "all", "imp", "pl", "che", "ch", "chem", "rte", "qu", "sq", "crs", "fbg",
    "res", "resid", "rpt", "zone", "za", "zi", "zac", "lieu", "port", "centre", "batiment", "bat", "immeuble"})
# ... plus saint / bis / ter / quater for the postcode test ('14118 Saint Sauveur' is a numbered street); and for the
# city map: record components starting with any of these are streets, never cities
STREET_START = sorted(set(TYPE_START) | KNOWN_TYPE | {"bis", "ter", "quater"})
PC_PREFIX = r"(?:0[1-9]|[1-8]\d|9[0-5]|97)\d{3}"
FOLD = {"à": "a", "â": "a", "ä": "a", "á": "a", "ç": "c", "é": "e", "è": "e", "ê": "e", "ë": "e", "î": "i", "ï": "i",
        "ô": "o", "ö": "o", "ù": "u", "û": "u", "ü": "u", "ÿ": "y", "œ": "oe", "æ": "ae"}


def _fold(e: pl.Expr) -> pl.Expr:
    """lowercase + accent fold (NFKD, marks dropped)."""
    return e.str.to_lowercase().str.normalize("NFKD").str.replace_all(r"\p{M}", "")


def _key(e: pl.Expr) -> pl.Expr:
    """component comparison key: folded, non-alphanumerics -> single space."""
    return _fold(e).str.replace_all(r"[^a-z0-9]+", " ").str.strip_chars()


def check_guard(mapping: dict) -> None:
    bad = [k for k, v in mapping.items() if k in DECOY_SUFFIXES or v in DECOY_SUFFIXES]
    assert not bad, f"decoy-suffix guard violated by {bad}"


# ---------------------------------------------------------------------------------------------------------------------
# label-free context (France rows of the test S1 / pool only)
# ---------------------------------------------------------------------------------------------------------------------
_TYPE_POS = (r"^\s*(?:n\s*[°º]\s*|no\.?\s+|#\s*|\()?\s*\d+\s*\)?\s*(?:(?:bis|ter|quater|[a-h])\b\.?\s*)?(?:-\s*)?"
             r"([^\s\d,().-][^\s\d,()]*)")


def _type_tokens(raw: pl.DataFrame) -> pl.DataFrame:
    """type-position token (folded, trailing dot stripped) of every numbered address component of France rows."""
    c = (raw.filter(pl.col("country") == FR).select(c=pl.col("business_address").fill_null("").str.split(","))
         .explode("c"))
    return (c.select(t=_fold(pl.col("c")).str.extract(_TYPE_POS, 1).str.strip_chars_end("."))
            .drop_nulls().filter(pl.col("t") != ""))


def type_map(raw_s1: pl.DataFrame, raw_pool: pl.DataFrame, min_pool: int = 5, max_s1_share: float = 0.10) -> dict:
    """Record-side type-position tokens -> full type word: explicit TYPE_ABBREV + tokens at one Damerau-Levenshtein
    edit (len >= 4) of a type word (len >= 5), used by >= min_pool records and rarely by S1 (S1 share of the token's
    uses <= max_s1_share, vs ~0.26 for real words; S1 is 15% of France records)."""
    from rapidfuzz.distance import DamerauLevenshtein as DL
    c1 = _type_tokens(raw_s1).group_by("t").len("s1")
    cp = _type_tokens(raw_pool).group_by("t").len("pool")
    c = cp.join(c1, on="t", how="left").with_columns(pl.col("s1").fill_null(0)).filter(
        (pl.col("pool") >= min_pool) & (pl.col("s1") / (pl.col("s1") + pl.col("pool")) <= max_s1_share))
    words = [w for w in dict.fromkeys(TYPE_WORDS) if len(w) >= 5]
    out = {}
    for t in c["t"].to_list():
        if t in KNOWN_TYPE or not t.isalpha():
            continue
        if t in TYPE_ABBREV:
            out[t] = TYPE_ABBREV[t]
            continue
        if len(t) < 4:
            continue
        d = sorted((DL.distance(t, w), w) for w in words)
        if d[0][0] == 1 and (len(d) == 1 or d[1][0] > 1):
            out[t] = d[0][1]
    for k, v in TYPE_ABBREV.items():
        out.setdefault(k, v)
    check_guard(out)
    return out


def _components(raw: pl.DataFrame) -> pl.DataFrame:
    return (raw.filter(pl.col("country") == FR).select(c=pl.col("business_address").fill_null("").str.split(","))
            .explode("c").select(k=_key(pl.col("c"))).filter(pl.col("k") != ""))


def city_map(s1_city: pl.Series, raw_pool: pl.DataFrame, min_s1: int = 20) -> tuple[dict, list[str]]:
    """City vocabulary = normalized `city` values of >= min_s1 France S1 (15 cities on test) + the normalizer's known
    France cities (src/normalize._FR_CITY_REGION); record address components (folded key) that are not in it, used by
    >= 2 records, and one edit (len >= 5; two edits for len >= 10) from exactly one vocabulary city -> that city."""
    from rapidfuzz.distance import DamerauLevenshtein as DL
    from src.normalize import _FR_CITY_REGION, _FR_DEPTS, _FR_REGIONS
    geo = {n for v in _FR_REGIONS.values() for n in v} | {n for v in _FR_DEPTS.values() for n in v} | {
        n.lower().replace("-", " ").replace("'", " ") for _, n, _ in DEPARTMENTS}
    c1 = s1_city.drop_nulls().value_counts()
    vocab = sorted({k for k, n in c1.iter_rows() if n >= min_s1} | set(_FR_CITY_REGION))
    vs = set(vocab)
    cp = _components(raw_pool).filter(~pl.col("k").str.contains(r"\d")).group_by("k").len("pool").filter(
        pl.col("pool") >= 2)
    out = {}
    start = set(STREET_START)
    for k in cp["k"].to_list():
        if k in vs or k in geo or len(k) < 5 or k.split(" ")[0] in start:
            continue
        lim = 2 if len(k) >= 10 else 1
        best = [(DL.distance(k, v), v) for v in vocab if abs(len(v) - len(k)) <= lim]
        best = sorted(b for b in best if b[0] <= lim)
        if best and (len(best) == 1 or best[1][0] > best[0][0]):
            out[k] = best[0][1]
    check_guard(out)
    return out, vocab


def build_context(raw_s1: pl.DataFrame, raw_pool: pl.DataFrame, s1_city: pl.Series) -> dict:
    """raw_s1 / raw_pool: raw France S1 / S2+S3 rows; s1_city: normalized `city` of the France S1 rows."""
    tm = type_map(raw_s1, raw_pool)
    cm, vocab = city_map(s1_city, raw_pool)
    return {"type_map": tm, "city_map": cm, "s1_cities": vocab}


# ---------------------------------------------------------------------------------------------------------------------
# raw pre-pass
# ---------------------------------------------------------------------------------------------------------------------
_CEDEX = r"(?i)\bcedex\b(?:\s*\d{1,3}\b)?"
_BOX = r"(?i)(?:^|\b)(?:b\.?\s?p\.?|c\.?\s?s\.?|tsa)\s*[:#.]?\s*\d{1,6}\b"


def _addr_prepass(raw: pl.DataFrame, steps: tuple, ctx: dict) -> tuple[pl.DataFrame, dict]:
    """France rows only: component-wise address rewrite.  Returns raw with business_address replaced and the postcode
    columns (fr_postcode, fr_dept) + counts."""
    info = {}
    fr = raw.filter(pl.col("country") == FR).select("entity_id", "business_address").with_row_index("_i")
    comp = (fr.select("_i", c=pl.col("business_address").fill_null("").str.split(",")).with_row_index("_row")
            .explode("c").with_columns(_j=pl.int_range(pl.len()).over("_i")))
    c = pl.col("c")
    pcs = []
    if "postal" in steps:
        k0 = comp["c"]
        comp = comp.with_columns(c=c.str.replace_all(_CEDEX, " ").str.replace_all(_BOX, " "))
        info["postal_cedex_box_comps"] = int((comp["c"] != k0).sum())
        f = _fold(c).str.strip_chars()
        rest_word = f.str.extract(r"^(?:" + PC_PREFIX + r")\s+([a-z]+)", 1)
        standalone = f.str.contains(r"^" + PC_PREFIX + r"$")
        with_city = f.str.contains(r"^" + PC_PREFIX + r"\s+[a-z]") & ~rest_word.is_in(STREET_START)
        comp = comp.with_columns(_pc=pl.when(standalone | with_city).then(f.str.extract(r"^(\d{5})", 1)))
        comp = comp.with_columns(c=pl.when(standalone).then(pl.lit(" "))
                                 .when(with_city).then(c.str.replace(r"^\s*\d{5}\s+", " "))
                                 .otherwise(c))
        pcs = comp.filter(pl.col("_pc").is_not_null()).group_by("_i").agg(fr_postcode=pl.col("_pc").first())
        info["postal_postcodes"] = pcs.height
    if "stype" in steps:
        tm = ctx["type_map"]
        tok = _fold(c).str.extract(_TYPE_POS, 1).str.strip_chars_end(".")
        # position of the type word in the ORIGINAL component (same length prefix after folding for these forms):
        pre = c.str.extract(r"(?i)^(\s*(?:n\s*[°º]\s*|no\.?\s+|#\s*|\()?\s*\d+\s*\)?\s*(?:(?:bis|ter|quater|[a-h])\b\.?"
                            r"\s*)?(?:-\s*)?)[^\s\d,().-]", 1)
        word = c.str.extract(r"(?i)^\s*(?:n\s*[°º]\s*|no\.?\s+|#\s*|\()?\s*\d+\s*\)?\s*(?:(?:bis|ter|quater|[a-h])\b\.?"
                             r"\s*)?(?:-\s*)?([^\s\d,().-][^\s\d,()]*)", 1)
        rep = tok.replace_strict(list(tm), list(tm.values()), default=None, return_dtype=pl.String)
        # 'q' / 't' followed by a street-type word is a house-number suffix ('8 Q RUE ...'), not 'quai'
        nxt = _fold(c).str.extract(_TYPE_POS + r"\.?\s+([a-z]+)", 2)
        rep = pl.when(tok.is_in(["q", "t"]) & nxt.is_in(TYPE_START)).then(None).otherwise(rep)
        k0 = comp["c"]
        comp = comp.with_columns(c=pl.when(rep.is_not_null() & pre.is_not_null() & word.is_not_null())
                                 .then(pre + rep + c.str.slice(pre.str.len_chars() + word.str.len_chars()))
                                 .otherwise(c))
        info["stype_comps"] = int((comp["c"] != k0).sum())
    if "numsfx" in steps:
        k0 = comp["c"]
        # canonical ONE-LETTER suffixes (bis -> b is the normalizer's own spelling): ter / t -> t, quater -> q, and
        # q -> q only when a street-type word follows ('8 Q RUE ...'; a bare 'Q.' before a name is 'quai', handled by
        # `stype` above).  One letter matters: src/blocking.street_core_expr skips 1-char tokens, so '12 ter rue x'
        # (0.66% of France S1) otherwise gets the street core 'ter' instead of 'x'.
        types = "|".join(sorted((w for w in TYPE_START if len(w) >= 2 and w.isalpha()), key=len, reverse=True))
        comp = comp.with_columns(c=c.str.replace_all(r"(?i)\b(\d+)\s*(?:ter|t)\.?\s+([a-zà-ÿ])", "${1} t ${2}")
                                 .str.replace_all(r"(?i)\b(\d+)\s*quater\.?\s+([a-zà-ÿ])", "${1} q ${2}")
                                 .str.replace_all(r"(?i)\b(\d+)\s*q\.?\s+((?:" + types + r")\b)", "${1} q ${2}"))
        info["numsfx_comps"] = int((comp["c"] != k0).sum())
    if "city" in steps:
        cm = ctx["city_map"]
        k = _key(c)
        rep = k.replace_strict(list(cm), list(cm.values()), default=None, return_dtype=pl.String)
        k0 = comp["c"]
        comp = comp.with_columns(c=pl.when(rep.is_not_null()).then(" " + rep).otherwise(c))
        info["city_comps"] = int((comp["c"] != k0).sum())
    new = comp.sort("_i", "_j").group_by("_i", maintain_order=True).agg(pl.col("c").str.join(","))
    fr = fr.join(new, on="_i", how="left", maintain_order="left").with_columns(
        business_address=pl.when(pl.col("business_address").is_null()).then(None).otherwise(pl.col("c")))
    info["addr_changed"] = int((fr["business_address"].fill_null("") != raw.filter(pl.col("country") == FR)[
        "business_address"].fill_null("")).sum())
    if "postal" in steps and pcs.height:
        fr = fr.join(pcs, on="_i", how="left")
    else:
        fr = fr.with_columns(fr_postcode=pl.lit(None, pl.String))
    return fr.select("entity_id", "business_address", "fr_postcode"), info


_SUFFIX_RE = r"(?i)\s*(?:&|\+|\bet\b)\s*-?\s*\(?\[?(fils|cie|compagnie|associ[eé]s)\b\.?\]?\)?"
_ACR_ACC = r"^\s*[A-ZÀ-ÖØ-Þ]{2,5}\s*$"


def _name_prepass(raw: pl.DataFrame, steps: tuple) -> tuple[pl.DataFrame, dict]:
    info = {}
    fr = raw.filter(pl.col("country") == FR).select("entity_id", "business_name")
    nm = pl.col("business_name")
    if "suffix" in steps:
        fr = fr.with_columns(fr_name_suffix=_fold(nm.str.extract(_SUFFIX_RE, 1)),
                             business_name=nm.str.replace_all(_SUFFIX_RE, " ").str.strip_chars())
        info["suffix_names"] = int(fr["fr_name_suffix"].is_not_null().sum())
    else:
        fr = fr.with_columns(fr_name_suffix=pl.lit(None, pl.String))
    return fr, info


def _acr_fold(raw: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    nm = pl.col("business_name")
    hit = (pl.col("country") == FR) & nm.fill_null("").str.contains(_ACR_ACC) & ~nm.fill_null("").str.contains(
        r"^\s*[A-Z]{2,5}\s*$")
    n = int(raw.select(hit.sum()).item())
    return raw.with_columns(business_name=pl.when(hit).then(
        nm.str.normalize("NFKD").str.replace_all(r"\p{M}", "")).otherwise(nm)), n


# ---------------------------------------------------------------------------------------------------------------------
# token post-steps
# ---------------------------------------------------------------------------------------------------------------------
def _legal_token_map(tokens: list[str]) -> dict[str, str]:
    out = {f: f for f in ("ei", "eirl", "sel", "selafa", "selca", "selasu")}
    for t in tokens:
        if t and any(ch.isdigit() for ch in t) and any(ch.isalpha() for ch in t) and len(t) <= 6:
            fixed = "".join(DIGIT_FIX.get(ch, ch) for ch in t)
            if fixed in FR_LEGAL:
                out[t] = fixed
    return out


def _post_names(n: pl.DataFrame, steps: tuple, info: dict) -> pl.DataFrame:
    fr = pl.col("country") == FR
    if not any(s in steps for s in ("legal", "abbrev", "ets")):
        return n
    el = pl.element()
    toks = pl.col("name_latin").fill_null("").str.split(" ").list.eval(el.filter(el != ""))
    n = n.with_columns(_t=pl.when(fr).then(toks).otherwise(pl.lit(None, pl.List(pl.String))))
    old_nm, old_lf = n["name_latin"], n["legal_form"]
    if "abbrev" in steps:
        check_guard(NAME_ABBREV)
        n = n.with_columns(_t=pl.col("_t").list.eval(el.replace(NAME_ABBREV)))
    if "legal" in steps:
        vocab = n.select(pl.col("_t").explode().unique().drop_nulls())[:, 0].to_list()
        lmap = _legal_token_map(vocab)
        check_guard(lmap)
        info["legal_token_map"] = len(lmap)
        lk, lv = list(lmap), list(lmap.values())
        found = pl.col("_t").list.eval(el.replace_strict(lk, lv, default=None)).list.drop_nulls()
        rest = pl.col("_t").list.eval(el.filter(~el.is_in(lk)))
        old_l = pl.col("legal_form").fill_null("").str.split(" ").list.eval(el.filter(el != ""))
        rk_k, rk_v = list(LEGAL_RANK), list(LEGAL_RANK.values())
        new_l = (old_l.list.concat(found).list.unique()
                 .list.eval(el.sort_by(el.replace_strict(rk_k, rk_v, default=98))).list.join(" "))
        n = n.with_columns(legal_form=pl.when(fr & (found.list.len() > 0)).then(new_l).otherwise(pl.col("legal_form")),
                           _t=pl.when(rest.list.len() > 0).then(rest).otherwise(pl.col("_t")))
    if "ets" in steps:
        rest = pl.col("_t").list.eval(el.filter(~el.is_in(ETS_TOKENS)))
        n = n.with_columns(_t=pl.when(rest.list.len() > 0).then(rest).otherwise(pl.col("_t")))
    new = pl.when(fr).then(pl.col("_t").list.join(" ")).otherwise(pl.col("name_latin"))
    n = n.with_columns(name_latin=new).with_columns(
        name_core=pl.when(fr).then(pl.col("name_latin")).otherwise(pl.col("name_core")),
        name_sorted=pl.when(fr).then(pl.col("name_latin").str.split(" ").list.unique().list.sort().list.join(" "))
        .otherwise(pl.col("name_sorted"))).drop("_t")
    info["post_name_changed"] = int((n["name_latin"].fill_null("") != old_nm.fill_null("")).sum())
    info["post_legal_changed"] = int((n["legal_form"].fill_null("") != old_lf.fill_null("")).sum())
    return n


def _extras(n: pl.DataFrame) -> pl.DataFrame:
    """hn_suffix + postcode department / region columns (France rows; null elsewhere)."""
    fr = pl.col("country") == FR
    sfx = pl.col("addr_clean").fill_null("").str.extract(r"(?:^|, )\d+ ([a-hqt])\b", 1)
    pc = pl.col("fr_postcode")
    dept = (pl.when(pc.str.starts_with("97")).then(pc.str.slice(0, 3))
            .when(pc.str.starts_with("20")).then(pl.when(pc.cast(pl.Int32, strict=False) < 20200).then(pl.lit("2A"))
                                                 .otherwise(pl.lit("2B")))
            .otherwise(pc.str.slice(0, 2)))
    n = n.with_columns(hn_suffix=pl.when(fr).then(sfx), fr_dept=pl.when(fr).then(dept))
    n = n.with_columns(fr_pc_region=pl.col("fr_dept").replace_strict(DEPT_REGION, default=None,
                                                                      return_dtype=pl.String))
    return n.with_columns(fr_pc_region_ok=pl.when(pl.col("fr_pc_region").is_not_null() & pl.col("state_code")
                                                  .is_not_null()).then(pl.col("fr_pc_region") == pl.col("state_code")))


# ---------------------------------------------------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------------------------------------------------
def apply_layer(raw: pl.DataFrame, steps, ctx: dict | None = None, norm: pl.DataFrame | None = None
                ) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    from src.normalize import OUTPUT_COLUMNS
    steps = tuple(steps)
    bad = set(steps) - set(ALL_STEPS)
    assert not bad, f"unknown steps {bad}"
    info: dict = {}
    raw = raw.select("entity_id", "business_name", "business_address", "country")
    is_fr = raw["country"] == FR
    raw2 = raw
    extra = raw.filter(is_fr).select("entity_id")
    if any(s in steps for s in RAW_ADDR_STEPS):
        a, inf = _addr_prepass(raw, steps, ctx or {})
        info.update(inf)
        raw2 = raw2.join(a.select("entity_id", pl.col("business_address").alias("_a")), on="entity_id", how="left",
                         maintain_order="left").with_columns(
            business_address=pl.when(pl.col("country") == FR).then(pl.col("_a")).otherwise(pl.col("business_address"))
        ).drop("_a")
        extra = extra.join(a.select("entity_id", "fr_postcode"), on="entity_id", how="left", maintain_order="left")
    else:
        extra = extra.with_columns(fr_postcode=pl.lit(None, pl.String))
    nm, inf = _name_prepass(raw, steps)
    info.update(inf)
    if "suffix" in steps:
        raw2 = raw2.join(nm.select("entity_id", pl.col("business_name").alias("_n")), on="entity_id", how="left",
                         maintain_order="left").with_columns(
            business_name=pl.when(pl.col("country") == FR).then(pl.col("_n")).otherwise(pl.col("business_name"))
        ).drop("_n")
    extra = extra.join(nm.select("entity_id", "fr_name_suffix"), on="entity_id", how="left", maintain_order="left")
    # normalizer on the France rows whose raw strings changed; everything else from `norm` (or normalized as is)
    fr_raw = raw2.filter(pl.col("country") == FR)
    if norm is None:
        norm = normalize_records(raw)
    assert norm["entity_id"].equals(raw["entity_id"]), "norm and raw rows must align"
    norm = norm.select(["entity_id", "country"] + OUTPUT_COLUMNS)
    if any(s in steps for s in RAW_ADDR_STEPS + RAW_NAME_STEPS):
        fr_norm = normalize_records(fr_raw).select(["entity_id", "country"] + OUTPUT_COLUMNS)
        n2 = pl.concat([norm.filter(pl.col("country") != FR), fr_norm], how="vertical_relaxed")
        n2 = raw.select("entity_id").join(n2, on="entity_id", how="left", maintain_order="left")
    else:
        n2 = norm
    n2 = _post_names(n2, steps, info)
    n2 = n2.join(extra, on="entity_id", how="left", maintain_order="left")
    n2 = _extras(n2)
    if "acr" in steps:
        raw2, info["acr_folded"] = _acr_fold(raw2)
    assert n2["entity_id"].equals(raw["entity_id"])
    for c in ("name_latin", "legal_form", "addr_clean", "addr_tokens", "house_number", "addr_numbers", "state_code",
              "city", "addr_empty"):
        info[f"changed_{c}"] = int((n2[c].cast(pl.String).fill_null("<N>") != norm[c].cast(pl.String)
                                    .fill_null("<N>")).sum())
    info["raw_name_changed"] = int((raw2["business_name"].fill_null("") != raw["business_name"].fill_null("")).sum())
    info["raw_addr_changed"] = int((raw2["business_address"].fill_null("") != raw["business_address"].fill_null(""))
                                   .sum())
    return n2, raw2, info


# ---------------------------------------------------------------------------------------------------------------------
# coverage: raw pattern flags
# ---------------------------------------------------------------------------------------------------------------------
def raw_patterns(raw: pl.DataFrame) -> pl.DataFrame:
    """One boolean column per French pattern (raw strings).  Name tokens are read on a folded, dot-joined copy."""
    nm0 = pl.col("business_name").fill_null("")
    ad0 = pl.col("business_address").fill_null("")
    nm = _fold(nm0)
    ad = _fold(ad0)

    def tok(e, words):
        return e.str.contains(r"(?:^|[^a-z0-9])(?:" + "|".join(words) + r")(?:[^a-z0-9]|$)")
    lf = lambda w: r"\b" + r"\.?\s?".join(w) + r"\b\.?"  # noqa: E731  dotted / spaced forms
    pats = {
        # names: legal forms (any spelling: plain, dotted S.A.R.L., spaced)
        "n_sarl": nm.str.contains(lf("sarl")), "n_sas": nm.str.contains(r"\bs\.?a\.?s\.?(?:[^a-z.u]|$)"),
        "n_sasu": nm.str.contains(lf("sasu")), "n_eurl": nm.str.contains(lf("eurl")),
        "n_sa": nm.str.contains(r"(?:^|[^a-z.])s\.?a\.?(?:[^a-z.]|$)"), "n_sci": nm.str.contains(lf("sci")),
        "n_snc": nm.str.contains(lf("snc")), "n_scop": nm.str.contains(lf("scop")), "n_gie": nm.str.contains(lf("gie")),
        "n_sel_family": tok(nm, ["sel", "selarl", "selas", "selafa", "selca", "selasu"]),
        "n_ei_eirl": tok(nm, ["ei", "eirl"]), "n_sc_token": tok(nm, ["sc"]),
        "n_dotted_legal": nm0.str.contains(r"(?i)\b(?:s\.a\.r\.l|s\.a\.s|e\.u\.r\.l|s\.c\.i|s\.a)\b\.?"),
        "n_digit_legal": tok(nm, ["5arl", "5as", "5asu", "5a", "5ci", "eur1", "5nc", "5cop", "sar1", "5a5"]),
        "n_ets": tok(nm, ["ets", "etablissements", "etbs"]), "n_societe": tok(nm, ["ste", "societe"]),
        "n_cie": tok(nm, ["cie", "compagnie"]), "n_et_cie": nm.str.contains(r"(?:&|\bet\b|\+)\s*-?\s*(?:cie|compagnie)\b"),
        "n_et_fils": nm.str.contains(r"(?:&|\bet\b|\+)\s*-?\s*fils\b"),
        "n_et_associes": nm.str.contains(r"(?:&|\bet\b|\+)\s*-?\s*associes\b"),
        "n_freres_frs": tok(nm, ["freres", "frs"]), "n_france_tag": nm0.str.contains(r"(?i)[(\[]\s*france\s*[)\]]"),
        "n_france_bare": nm.str.contains(r"\bfrance\b") & ~nm0.str.contains(r"(?i)[(\[]\s*france\s*[)\]]"),
        "n_acronym_only": nm0.str.contains(r"^\s*[A-Z]{2,5}\s*$"),
        "n_acronym_accented": nm0.str.contains(_ACR_ACC) & ~nm0.str.contains(r"^\s*[A-Z]{2,5}\s*$"),
        "n_alias_marker": nm.str.contains(r"\b(?:a/k/a|aka|d/b/a|dba|f/k/a|fka|t/a|trading as|formerly|known as|"
                                          r"doing business as|nee)\b"),
        "n_quote_bracket": nm0.str.contains(r"[\"'«»\[\]]"),
        # addresses
        "a_num_prefix": ad.str.contains(r"(?:^|,)\s*(?:n\s*[°º]|no\.?\s|#|\(\d)"),
        "a_bis": ad.str.contains(r"\b\d+\s*(?:bis|b)\b"), "a_ter": ad.str.contains(r"\b\d+\s*(?:ter)\b"),
        "a_ter_t": ad.str.contains(r"\b\d+\s*t\.?\s+[a-z]"), "a_quater": ad.str.contains(r"\b\d+\s*(?:quater|q\.?\s)"),
        "a_letter_sfx": ad.str.contains(r"\b\d+\s*[a-h]\s+[a-z]{2,}"), "a_glued": ad.str.contains(r"\b\d+(?:bis|ter|[a-z])\b"),
        "a_zero_pad": ad.str.contains(r"(?:^|,)\s*(?:n\s*[°º]\s*|no\.?\s|#\s*|\()?0\d"),
        "a_type_abbrev": ad.str.contains(r"(?:^|,)\s*[^,]*?\d+\s*\)?\s*(?:bis|ter|[a-h])?\s*(?:r|av|ave|bd|blvd|all|imp|pl|"
                                         r"rte|ch|chem|crs|sq|res|q|psg|pass|fbg|espl)\b\.?"),
        "a_type_dot": ad.str.contains(r"\b(?:r|av|bd|all|imp|pl|rte|ch|chem|q|psg|res|bat)\."),
        "a_zone": tok(ad, ["za", "zi", "zac", "zae", "zone"]), "a_batiment": tok(ad, ["bat", "batiment", "immeuble"]),
        "a_unit": tok(ad, ["appt", "appartement", "etage", "esc", "escalier", "porte"]),
        "a_lotissement": tok(ad, ["lot", "lotissement"]), "a_residence": tok(ad, ["res", "residence"]),
        "a_bp_cs": ad.str.contains(r"(?:^|\b)(?:b\.?\s?p\.?|c\.?\s?s\.?|tsa)\s*[:#.]?\s*\d"),
        "a_cedex": tok(ad, ["cedex"]), "a_postcode": ad.str.contains(r"(?:^|,)\s*" + PC_PREFIX + r"(?:\s*,|\s*$|\s+[a-z])"),
        "a_saint_city": ad0.str.contains(r"(?i)\bst[e]?[-.]\s?[A-Za-z]"),
        "a_empty": ad0.str.strip_chars() == "",
    }
    return raw.select("entity_id", "country", **{k: v.fill_null(False) for k, v in pats.items()})
