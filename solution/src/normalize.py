"""Shared record normalizer (names + addresses) for S1/S2/S3 business records.  Report: eda_outputs/03n_normalizer.md

Public API
----------
normalize_records(df, country_col="country", *, name_col="business_name", addr_col="business_address",
                  translit=None, disable=(), chunk_size=2_000_000, debug=False, what="all") -> pl.DataFrame
    Returns `entity_id` (if present), `country` and the columns below, in input row order. Country-specific rules are
    applied per value of `country` ("US", "India", "France"; anything else gets generic/US rules).
      name_clean     str   NFKC, mojibake repaired, controls/ZWNJ/ZWJ stripped ( = lost apostrophe), curly quotes /
                           degree signs normalised, casefolded, Latin accents stripped (Indic marks kept), junk prefix,
                           "(ID: n)", leading honorifics (dr mr mrs ms miss shri shree sri smt messrs) and M/s removed,
                           bracket characters dropped (tag CONTENT kept: it is the name's own word 75-77% of the time),
                           dotted acronyms joined (L.L.C. -> llc), & -> and, digit-for-letter repaired (0->o 1->l 3->e
                           5->s between letters and at word edges next to >=3 letters), "ln"->"in" at word start,
                           punctuation -> space, whitespace collapsed. For a/k/a|aka|d/b/a|dba|f/k/a|fka names this is
                           the REAL side (after the marker); for domains it is the label without ".com".
      name_core      str   name_clean minus legal-form tokens and filler tokens (the/and/of/a/an/de/la/..., honorifics,
                           native-script "shri"), minus trailing "service(s)" right after a legal form; falls back to
                           name_clean if nothing is left. Indic tokens stay in their script here.
      name_sorted    str   unique tokens of name_core, sorted.
      legal_form     str   canonical legal-form tokens found anywhere in the name, in a fixed canonical order
                           ("pvt ltd", "llc", "public ltd", "pvt ltd co", "sarl", ...); "" when none. Indic spellings
                           (limited/private/pra./li./LLP in 9 scripts) included, independent of the translit hook.
      name_alt       str   the random-brand side of a/k/a | aka | d/b/a | dba | f/k/a | fka (cleaned), else null.
      name_is_domain bool  name was "<label>.com" or a single glued "<label>com" token (label kept as name text).
      name_is_handle bool  name was "@handle" (handle kept as text).
      name_script    str   'latin' | 'devanagari' | 'bengali' | 'gurmukhi' | 'gujarati' | 'oriya' | 'tamil' | 'telugu'
                           | 'kannada' | 'malayalam' | 'mixed'  (on name_clean; names without letters -> 'latin').
      name_latin     str   name_core with Indic tokens transliterated by the translit hook (ASCII lowercase).
      addr_clean     str   cleaned components joined by ", " in original order (fake nulls / empties dropped, # H.NO NO.
                           N° PMB/PO-Box removed, numbers de-padded, ordinals 4th->4, street types + city aliases
                           canonical); state/region/department components replaced by their code.
      addr_tokens    str   sorted unique tokens of all NON-state components (US: unit/apt/ste designators dropped).
      house_number   str   first number of the non-state address that is not a unit/floor number ("unit 289", "4 fl")
                           and not a numbered street name ("4 ave"), de-padded; null if none.
      addr_numbers   str   unique numbers of the non-state address, numerically sorted, space-joined ("" if none).
      state_code     str   US: 2-letter code; India: 2-letter code (mh dl up ka tn gj wb tg hr rj kl br mp ap pb od ...;
                           English, code or native script); France: region code (hdf naq pdl idf ...; departments ->
                           region; imputed from ~150 known cities when the address has no region). null if none.
      city           str   best effort: last digit-free, non-street component (India: first known major city if any),
                           " city/district/north/..." suffix stripped; null if none.
      addr_empty     bool  address empty, or only city-like components naming at most one place (e.g. "Mumbai, MH").
    what="names" / "addresses" returns only NAME_COLUMNS / ADDR_COLUMNS (faster); disable=(step, ...) switches steps
    off (see STEPS) for ablations; debug=True adds `_comps` (canonical address components before state removal).

Translit hook
-------------
A hook is `fn(tokens: list[str]) -> list[str]` mapping UNIQUE Indic-script tokens (already NFKC/NFC, ZWNJ/ZWJ-free,
lowercase, punctuation-free) to lowercase ASCII. `default_translit` uses indic_transliteration (MIT) sanscript -> ITRANS
+ ASCII fold + final-schwa deletion (+ fixes for Tamil, Malayalam chillus, candra O, nukta). Replace globally with
set_translit_hook(fn) or per call with translit=fn
(e.g. `from src.translit import translit_tokens; normalize_records(df, translit=translit_tokens)`).
Only name_latin depends on the hook.

Performance: all string work is vectorised polars (Rust regex) on a multi-chunk frame (eager polars only parallelises
across chunks); Python only runs over the ~1.5K unique Indic tokens. ~4 s per 1M rows with POLARS_MAX_THREADS=10
(set it before importing polars).
"""
from __future__ import annotations

from typing import Callable, Iterable, Sequence

import polars as pl

__all__ = [
    "normalize_records", "default_translit", "set_translit_hook", "get_translit_hook",
    "LEGAL_CANON", "FILLER", "OUTPUT_COLUMNS", "NAME_COLUMNS", "ADDR_COLUMNS", "STEPS",
]

OUTPUT_COLUMNS = [
    "name_clean", "name_core", "name_sorted", "legal_form", "name_alt", "name_is_domain", "name_is_handle",
    "name_script", "name_latin", "addr_clean", "addr_tokens", "house_number", "addr_numbers", "state_code", "city",
    "addr_empty",
]
NAME_COLUMNS = OUTPUT_COLUMNS[:9]
ADDR_COLUMNS = OUTPUT_COLUMNS[9:]

# Steps that can be switched off (ablation / debugging) via normalize_records(disable=...).
STEPS = (
    "mojibake", "nfkc", "controls", "quotes", "casefold", "accents", "alias", "id_tag", "brackets", "domain",
    "junk_prefix", "acronym", "digit_fix", "honorific", "punct", "legal", "filler", "services_tail", "translit",
    # address
    "fake_null", "addr_prefix", "pobox", "depad", "street_types", "city_alias", "state",
)

INDIC = "ऀ-ൿ"
_SCRIPTS = [  # (name, first code point of block, regex class)
    ("devanagari", 0x0900, r"\p{Devanagari}"), ("bengali", 0x0980, r"\p{Bengali}"),
    ("gurmukhi", 0x0A00, r"\p{Gurmukhi}"), ("gujarati", 0x0A80, r"\p{Gujarati}"),
    ("oriya", 0x0B00, r"\p{Oriya}"), ("tamil", 0x0B80, r"\p{Tamil}"), ("telugu", 0x0C00, r"\p{Telugu}"),
    ("kannada", 0x0C80, r"\p{Kannada}"), ("malayalam", 0x0D00, r"\p{Malayalam}"),
]

# --------------------------------------------------------------------------------------------------------------------
# Name vocabularies
# --------------------------------------------------------------------------------------------------------------------
# canonical legal form -> accepted tokens (after casefold/accent strip/acronym join). Order = output order.
_LEGAL_GROUPS: list[tuple[str, list[str]]] = [
    ("pvt", ["pvt", "private", "pte", "pvte",
             # default-translit spellings of Indic "private" / "pra."
             "praivet", "praibhet", "piraivet", "praivat", "pra"]),
    ("public ltd", ["publiclimited"]),  # produced by the "public limited|ltd" rewrite
    ("ltd", ["ltd", "limited", "ltda", "limitet", "limitad", "limatid", "li"]),
    ("opc", ["opc"]),
    ("llp", ["llp", "elaelapi", "elelpi"]),
    ("lllp", ["lllp"]),
    ("llc", ["llc"]),
    ("lp", ["lp"]),
    ("lc", ["lc"]),
    ("inc", ["inc", "incorporated"]),
    ("corp", ["corp", "corporation", "corpn"]),
    ("co", ["co", "company", "companies", "cos"]),
    ("plc", ["plc"]),
    ("pllc", ["pllc"]),
    ("pc", ["pc"]),
    ("pa", ["pa"]),
    ("psc", ["psc"]),
    ("gmbh", ["gmbh"]),
    ("sarl", ["sarl"]), ("sas", ["sas"]), ("sasu", ["sasu"]), ("eurl", ["eurl"]), ("sa", ["sa"]),
    ("sci", ["sci"]), ("snc", ["snc"]), ("scop", ["scop"]), ("scm", ["scm"]), ("scp", ["scp"]),
    ("selarl", ["selarl"]), ("selas", ["selas"]), ("sca", ["sca"]), ("gie", ["gie"]), ("eirl", ["eirl"]),
]
LEGAL_CANON: dict[str, str] = {tok: canon for canon, toks in _LEGAL_GROUPS for tok in toks}
_LEGAL_RANKED: dict[str, str] = {
    tok: f"{i:02d}{canon}" for i, (canon, toks) in enumerate(_LEGAL_GROUPS) for tok in toks
}

# Native-script legal tokens seen in S2/S3 (all 1,518 distinct Indic name tokens were inspected).
_NATIVE_LEGAL: dict[str, str] = {
    # limited
    "लिमिटेड": "ltd", "లిమిటెడ్": "ltd", "ಲಿಮಿಟೆಡ್": "ltd", "லிமிடெட்": "ltd", "লিমিটেড": "ltd", "લિમિટેડ": "ltd",
    "ലിമിറ്റഡ്": "ltd", "ଲିମିଟେଡ୍": "ltd", "ଲିମିଟେଡ": "ltd", "ਲਿਮਟਿਡ": "ltd", "ਲਿਮਿਟੇਡ": "ltd",
    "लि": "ltd", "લિ": "ltd", "ਲਿ": "ltd", "লি": "ltd", "ଲି": "ltd",
    # private
    "प्राइवेट": "pvt", "ప్రైవేట్": "pvt", "ಪ್ರೈವೇಟ್": "pvt", "பிரைவேட்": "pvt", "প্রাইভেট": "pvt", "પ્રાઇવેટ": "pvt",
    "പ്രൈവറ്റ്": "pvt", "ପ୍ରାଇଭେଟ୍": "pvt", "ପ୍ରାଇଭେଟ": "pvt", "ਪ੍ਰਾਈਵੇਟ": "pvt",
    "प्रा": "pvt", "પ્રા": "pvt", "ਪ੍ਰਾ": "pvt", "প্রা": "pvt", "ପ୍ରା": "pvt",
    # LLP
    "एलएलपी": "llp", "ఎల్ఎల్పీ": "llp", "ಎಲ್ಎಲ್ಪಿ": "llp", "எல்எல்பி": "llp", "এলএলপি": "llp", "એલએલપી": "llp",
    "ଏଲ୍ଏଲ୍ପି": "llp",
}
# Honorifics / filler. Removed from name_core wherever they occur (they are also stripped as a *leading* prefix
# from name_clean).
_HONORIFICS = ["dr", "mr", "mrs", "ms", "miss", "shri", "shree", "sri", "smt", "messrs"]
FILLER = frozenset(
    ["the", "and", "of", "a", "an", "de", "des", "du", "la", "le", "les", "et", "l", "d", "au", "aux", "en"]
    + _HONORIFICS
)
_NATIVE_FILLER = ["श्री", "ಶ್ರೀ", "శ్రీ", "ஸ்ரீ", "শ্রী", "શ્રી", "ਸ਼੍ਰੀ", "ਸ੍ਰੀ", "ଶ୍ରୀ", "ശ്രീ"]

_ALIAS_MARK = r"(?:a/k/a|a\.k\.a\.?|aka|d/b/a|d\.b\.a\.?|dba|f/k/a|f\.k\.a\.?|fka)"
_FAKE_NULLS = ["null", "<null>", "n/a", "na", "nan", "none", "nil", "-", "--", "---", "n.a.", "n.a", "<na>"]

# --------------------------------------------------------------------------------------------------------------------
# Address vocabularies
# --------------------------------------------------------------------------------------------------------------------
_US_STATES = {
    "al": "alabama", "ak": "alaska", "az": "arizona", "ar": "arkansas", "ca": "california", "co": "colorado",
    "ct": "connecticut", "de": "delaware", "fl": "florida", "ga": "georgia", "hi": "hawaii", "id": "idaho",
    "il": "illinois", "in": "indiana", "ia": "iowa", "ks": "kansas", "ky": "kentucky", "la": "louisiana",
    "me": "maine", "md": "maryland", "ma": "massachusetts", "mi": "michigan", "mn": "minnesota",
    "ms": "mississippi", "mo": "missouri", "mt": "montana", "ne": "nebraska", "nv": "nevada",
    "nh": "new hampshire", "nj": "new jersey", "nm": "new mexico", "ny": "new york", "nc": "north carolina",
    "nd": "north dakota", "oh": "ohio", "ok": "oklahoma", "or": "oregon", "pa": "pennsylvania",
    "ri": "rhode island", "sc": "south carolina", "sd": "south dakota", "tn": "tennessee", "tx": "texas",
    "ut": "utah", "vt": "vermont", "va": "virginia", "wa": "washington", "wv": "west virginia",
    "wi": "wisconsin", "wy": "wyoming", "dc": "district of columbia", "pr": "puerto rico", "gu": "guam",
    "vi": "virgin islands", "as": "american samoa", "mp": "northern mariana islands",
}
_US_STATE_EXTRA = {"d c": "dc", "washington dc": "dc", "washington d c": "dc"}

_IN_STATES = {  # code -> spellings (English + native script for the 16 states that occur)
    "ap": ["andhra pradesh", "ఆంధ్రప్రదేశ్", "ఆంధ్ర ప్రదేశ్"], "ar": ["arunachal pradesh"], "as": ["assam"],
    "br": ["bihar", "बिहार"], "cg": ["chhattisgarh", "chattisgarh", "chhatisgarh", "cg", "ct"], "ga": ["goa"],
    "gj": ["gujarat", "ગુજરાત"], "hr": ["haryana", "हरियाणा"], "hp": ["himachal pradesh", "hp"],
    "jh": ["jharkhand", "jh"], "ka": ["karnataka", "ಕರ್ನಾಟಕ"], "kl": ["kerala", "keralam", "കേരളം"],
    "mp": ["madhya pradesh", "मध्य प्रदेश"], "mh": ["maharashtra", "महाराष्ट्र"], "mn": ["manipur"],
    "ml": ["meghalaya"], "mz": ["mizoram"], "nl": ["nagaland"], "od": ["odisha", "orissa", "ଓଡ଼ିଶା", "or"],
    "pb": ["punjab", "ਪੰਜਾਬ"], "rj": ["rajasthan", "राजस्थान"], "sk": ["sikkim"],
    "tn": ["tamil nadu", "tamilnadu", "தமிழ்நாடு"], "tg": ["telangana", "తెలంగాణ", "ts"], "tr": ["tripura"],
    "up": ["uttar pradesh", "उत्तर प्रदेश"], "uk": ["uttarakhand", "uttaranchal", "uk", "ut"],
    "wb": ["west bengal", "পশ্চিমবঙ্গ"], "an": ["andaman and nicobar islands", "andaman and nicobar"],
    "ch": ["chandigarh"], "dn": ["dadra and nagar haveli"], "dd": ["daman and diu"],
    "dl": ["delhi", "nct of delhi", "दिल्ली"], "jk": ["jammu and kashmir", "jammu kashmir", "jk"],
    "la": ["ladakh"], "ld": ["lakshadweep"], "py": ["puducherry", "pondicherry", "py"],
}
_IN_CODES_AS_KEYS = ["ap", "br", "gj", "hr", "ka", "kl", "mp", "mh", "od", "pb", "rj", "tn", "tg", "up", "wb", "dl"]

_FR_REGIONS = {
    "hdf": ["hauts de france", "nord pas de calais", "picardie"],
    "naq": ["nouvelle aquitaine", "aquitaine", "poitou charentes", "limousin"],
    "pdl": ["pays de la loire"], "idf": ["ile de france"], "ara": ["auvergne rhone alpes", "auvergne", "rhone alpes"],
    "bfc": ["bourgogne franche comte", "bourgogne", "franche comte"], "bre": ["bretagne"],
    "cvl": ["centre val de loire"], "cor": ["corse"],
    "ges": ["grand est", "alsace", "lorraine", "champagne ardenne"], "nor": ["normandie"],
    "occ": ["occitanie", "languedoc roussillon", "midi pyrenees"],
    "pac": ["provence alpes cote d azur", "provence alpes cote dazur", "paca"],
}
_FR_DEPTS = {
    "hdf": ["nord", "pas de calais", "somme", "aisne", "oise"],
    "naq": ["gironde", "landes", "pyrenees atlantiques", "lot et garonne", "dordogne", "charente",
            "charente maritime", "deux sevres", "vienne", "haute vienne", "creuse", "correze"],
    "pdl": ["loire atlantique", "maine et loire", "mayenne", "sarthe", "vendee"],
    "idf": ["paris", "seine et marne", "yvelines", "essonne", "hauts de seine", "seine saint denis", "val de marne",
            "val d oise"],
    "ara": ["ain", "allier", "ardeche", "cantal", "drome", "isere", "loire", "haute loire", "puy de dome", "rhone",
            "savoie", "haute savoie"],
    "bfc": ["cote d or", "doubs", "jura", "nievre", "haute saone", "saone et loire", "yonne", "territoire de belfort"],
    "bre": ["cotes d armor", "finistere", "ille et vilaine", "morbihan"],
    "cvl": ["cher", "eure et loir", "indre", "indre et loire", "loir et cher", "loiret"],
    "cor": ["corse du sud", "haute corse"],
    "ges": ["ardennes", "aube", "marne", "haute marne", "meurthe et moselle", "meuse", "moselle", "bas rhin",
            "haut rhin", "vosges"],
    "nor": ["calvados", "eure", "manche", "orne", "seine maritime"],
    "occ": ["ariege", "aude", "aveyron", "gard", "haute garonne", "gers", "herault", "lot", "lozere",
            "hautes pyrenees", "pyrenees orientales", "tarn", "tarn et garonne"],
    "pac": ["alpes de haute provence", "hautes alpes", "alpes maritimes", "bouches du rhone", "var", "vaucluse"],
}

_US_TOK = {
    "street": "st", "str": "st", "saint": "st", "road": "rd", "avenue": "ave", "av": "ave", "drive": "dr", "drv": "dr",
    "lane": "ln", "court": "ct", "boulevard": "blvd", "boul": "blvd", "circle": "cir", "place": "pl",
    "highway": "hwy", "hiway": "hwy", "parkway": "pkwy", "pky": "pkwy", "suite": "ste", "apartment": "apt",
    "building": "bldg", "floor": "fl", "flr": "fl", "room": "rm", "terrace": "ter", "trail": "trl",
    "square": "sq", "expressway": "expy", "freeway": "fwy", "turnpike": "tpke", "crossing": "xing", "point": "pt",
    "mount": "mt", "mountain": "mtn", "fort": "ft", "center": "ctr", "centre": "ctr", "heights": "hts",
    "junction": "jct", "plaza": "plz", "ridge": "rdg", "alley": "aly", "route": "rte", "county": "cnty",
    "creek": "crk", "valley": "vly", "village": "vlg", "station": "sta", "north": "n", "south": "s", "east": "e",
    "west": "w", "northeast": "ne", "northwest": "nw", "southeast": "se", "southwest": "sw",
}
_IN_TOK = {
    "road": "rd", "street": "st", "str": "st", "floor": "fl", "flr": "fl", "near": "nr", "opposite": "opp",
    "building": "bldg", "apartment": "apt", "apartments": "apt", "apts": "apt", "lane": "ln", "avenue": "ave",
    "sector": "sec", "district": "dist",
    # city aliases -> the spelling most used in S1
    "bombay": "mumbai", "calcutta": "kolkata", "madras": "chennai", "bengaluru": "bangalore",
    "gurugram": "gurgaon", "poona": "pune", "trivandrum": "thiruvananthapuram", "cochin": "kochi",
    "mysuru": "mysore", "baroda": "vadodara", "benares": "varanasi", "banaras": "varanasi",
    "prayagraj": "allahabad", "calicut": "kozhikode", "pondicherry": "puducherry", "vizag": "visakhapatnam",
    "vishakhapatnam": "visakhapatnam", "visakapatnam": "visakhapatnam", "trichy": "tiruchirappalli",
    "tiruchirapalli": "tiruchirappalli", "mangaluru": "mangalore", "belagavi": "belgaum", "hubballi": "hubli",
    "gauhati": "guwahati", "simla": "shimla", "ahmadabad": "ahmedabad", "kalikata": "kolkata",
}
_FR_TOK = {
    "r": "rue", "avenue": "av", "ave": "av", "boulevard": "bd", "blvd": "bd", "boul": "bd", "allee": "all",
    "allees": "all", "impasse": "imp", "place": "pl", "chemin": "che", "ch": "che", "chem": "che", "route": "rte",
    "qu": "quai", "square": "sq", "cours": "crs", "faubourg": "fbg", "residence": "res", "resid": "res",
    "rpt": "rpt", "st": "saint", "ste": "sainte", "bis": "b",
}
_CITY_ALIAS_KEYS = {k for k, v in _IN_TOK.items() if v not in {"rd", "st", "fl", "nr", "opp", "bldg", "apt", "ln",
                                                                  "ave", "sec", "dist"}}

_INDIA_CITIES = {
    "delhi", "new delhi", "mumbai", "bangalore", "kolkata", "hyderabad", "pune", "chennai", "thane", "ahmedabad",
    "howrah", "jaipur", "gurgaon", "lucknow", "noida", "ghaziabad", "patna", "ernakulam", "indore", "surat",
    "coimbatore", "nagpur", "bhubaneswar", "faridabad", "vadodara", "nashik", "rajkot", "navi mumbai",
    "thiruvananthapuram", "aurangabad", "bhopal", "kozhikode", "malappuram", "secunderabad", "thrissur", "agra",
    "varanasi", "visakhapatnam", "kanpur", "gandhinagar", "kanchipuram", "ludhiana", "kolhapur", "mohali",
    "meerut", "guntur", "kalyan", "allahabad", "jodhpur", "udaipur", "panvel", "mysore", "vasai", "gorakhpur",
    "gwalior", "madurai", "chandigarh", "kochi", "mangalore", "vijayawada", "raipur", "ranchi", "dehradun",
    "amritsar", "jalandhar", "bhilai", "jamshedpur", "cuttack", "tiruchirappalli", "salem", "tiruppur",
    "tirupur", "vellore", "hubli", "belgaum", "guwahati", "shimla", "jabalpur", "ujjain", "dhanbad", "asansol",
    "durgapur", "siliguri", "bikaner", "kota", "ajmer", "aligarh", "bareilly", "moradabad", "saharanpur",
    "dewas", "sonipat", "panipat", "rohtak", "karnal", "hisar", "ambala", "bathinda", "patiala", "gaya",
    "bhagalpur", "muzaffarpur", "nellore", "warangal", "kurnool", "tirupati", "rajahmundry", "kakinada",
    "davanagere", "bellary", "gulbarga", "kalaburagi", "shimoga", "udupi", "tumkur", "hosur", "erode",
    "thanjavur", "tirunelveli", "puducherry", "kollam", "kannur", "palakkad", "alappuzha", "kottayam",
    "bardhaman", "burdwan", "durg", "bilaspur", "jammu", "srinagar", "bhavnagar", "jamnagar", "junagadh",
    "anand", "bharuch", "valsad", "vapi", "navsari", "mehsana", "solapur", "sangli", "satara", "ahmednagar",
    "jalgaon", "akola", "amravati", "latur", "nanded", "dombivli", "bhiwandi", "ulhasnagar", "mira bhayandar",
    "greater noida", "sahibzada ajit singh nagar", "rangareddy", "hooghly", "north 24 parganas",
    "south 24 parganas", "bardez", "margao", "panaji", "haridwar", "roorkee", "jhansi", "mathura", "firozabad",
    "noida sector", "hapur", "bulandshahr", "sikar", "alwar", "bhilwara", "sri ganganagar",
}
_CITY_SUFFIX_RE = r"\s(?:city corporation|city|district|rural|urban|suburban|north|south|east|west|central)$"
_NON_CITY_WORDS = (
    r"\b(?:floor|block|blk|sec|plot|nr|opp|behind|complex|tower|house|marg|cross|main|phase|layout|colony|market|"
    r"chowk|bazar|bazaar|school|office|mall|hospital|society|residency|garden|estate|maison|batiment|rdc|chez|"
    r"cedex|pmb|box|shop|flat|door|room|rm|ward|gali|lane|road|street|nagar|enclave|vihar|park|mandir|temple)\b"
)
_NON_CITY_RE = {  # street-like components are not city candidates (US/India: type last; France: type first)
    "France": _NON_CITY_WORDS + r"|(?:^|\s)(?:rue|av|bd|all|imp|che|rte|quai|sq|pl|crs|fbg|res|rpt|cours|chemin)\b",
    "default": _NON_CITY_WORDS + r"|\s(?:st|rd|ave|dr|ln|ct|blvd|cir|pl|hwy|pkwy|ste|apt|unit|fl|bldg|ter|trl|way|"
               r"sq|pt|plz|rdg|aly|xing|expy|fwy)\b|^(?:unit|apt|ste|fl|bldg)\b",
}

# France: region imputed from the city when the address has no region/department component (city already canonical:
# lowercase, accent-free, hyphens -> spaces, st -> saint).
_FR_CITY_REGION = {c: r for r, cs in {
    "hdf": ["lille", "tourcoing", "dunkerque", "roubaix", "calais", "lomme", "hellemmes", "hellemmes lille",
            "saint pol sur mer", "villeneuve d ascq", "marcq en baroeul", "lambersart", "wattrelos", "croix", "wasquehal",
            "loos", "la madeleine", "mons en baroeul", "grande synthe", "coudekerque branche", "gravelines",
            "saint omer", "arras", "boulogne sur mer", "amiens", "lens", "douai", "valenciennes", "cambrai", "beauvais",
            "compiegne", "saint quentin", "hazebrouck", "armentieres", "seclin", "ronchin", "faches thumesnil"],
    "naq": ["bordeaux", "pessac", "la teste de buch", "merignac", "lege cap ferret", "begles", "talence",
            "villenave d ornon", "gradignan", "le bouscat", "cenon", "lormont", "arcachon", "gujan mestras",
            "andernos les bains", "eysines", "blanquefort", "floirac", "bruges", "saint medard en jalles", "libourne",
            "la rochelle", "poitiers", "pau", "bayonne", "angouleme", "niort", "limoges", "biarritz", "anglet",
            "perigueux", "agen", "mont de marsan", "dax", "brive la gaillarde"],
    "pdl": ["nantes", "saint nazaire", "pornic", "la baule escoublac", "saint herblain", "le clion", "saint marc sur mer",
            "reze", "orvault", "vertou", "bouguenais", "carquefou", "coueron", "la chapelle sur erdre", "guerande",
            "le pouliguen", "pornichet", "saint brevin les pins", "angers", "le mans", "cholet", "la roche sur yon",
            "laval", "saint sebastien sur loire", "sainte luce sur loire", "treillieres", "basse goulaine"],
    "idf": ["paris", "boulogne billancourt", "argenteuil", "saint denis", "montreuil", "versailles", "nanterre",
            "creteil", "vitry sur seine", "colombes", "asnieres sur seine", "courbevoie", "aubervilliers"],
    "pac": ["marseille", "nice", "toulon", "aix en provence", "avignon", "cannes", "antibes"],
    "ara": ["lyon", "saint etienne", "grenoble", "villeurbanne", "clermont ferrand", "annecy", "chambery", "valence"],
    "occ": ["toulouse", "montpellier", "nimes", "perpignan", "beziers", "narbonne"],
    "ges": ["strasbourg", "reims", "metz", "mulhouse", "nancy", "colmar", "troyes"],
    "bre": ["rennes", "brest", "quimper", "lorient", "vannes", "saint malo", "saint brieuc"],
    "nor": ["le havre", "rouen", "caen", "cherbourg en cotentin", "evreux"],
    "bfc": ["dijon", "besancon", "belfort", "chalon sur saone", "auxerre"],
    "cvl": ["tours", "orleans", "bourges", "blois", "chartres"],
    "cor": ["ajaccio", "bastia"],
}.items() for c in cs}

_ORDINAL_WORDS = {
    "first": "1", "second": "2", "third": "3", "fourth": "4", "fifth": "5", "sixth": "6", "seventh": "7",
    "eighth": "8", "ninth": "9", "tenth": "10", "eleventh": "11", "twelfth": "12", "thirteenth": "13",
    "fourteenth": "14", "fifteenth": "15", "sixteenth": "16", "seventeenth": "17", "eighteenth": "18",
    "nineteenth": "19", "twentieth": "20",
}
_US_TOK.update(_ORDINAL_WORDS)
_IN_TOK.update(_ORDINAL_WORDS)
_UNIT_WORDS = r"(?:unit|apt|ste|fl|rm|bldg|flat|shop|office|lot|spc|space|dept|trlr|box|pmb|block|blk|sec|wing)"
_UNIT_NUM_RE = r"\b" + _UNIT_WORDS + r"(?:\s+" + _UNIT_WORDS + r")*\s+(?:[a-z]\s+)?\d+|\b\d+\s+fl\b"
_STREET_TYPES_RE = r"(?:st|ave|rd|dr|ln|ct|blvd|cir|pl|hwy|pkwy|ter|trl|way|sq|aly|rte|expy|fwy|xing|plz|rdg|cross|main)"
_STREET_NUM_RE = r"\b\d+\s+(?:[nsew]\s+)?" + _STREET_TYPES_RE + r"$"
# designator tokens dropped from addr_tokens (S1 writes "Unit 289", S3 "# 289", S2 drops units entirely)
_ADDR_TOKEN_DROP = {"US": {"unit", "apt", "ste"}}

# "legal": drop trailing service(s) only right after a legal form ("Kalinga Private Limited Services");
# "any": drop any trailing service(s). Chosen by the full-train key-collision study (03n report).
_SERVICES_TAIL_MODE = "legal"

_HOOK: Callable[[list[str]], list[str]] | None = None
_CACHE: dict = {}


# ====================================================================================================================
# Transliteration hook
# ====================================================================================================================
def default_translit(tokens: Sequence[str]) -> list[str]:
    """Indic token -> lowercase ASCII via indic_transliteration sanscript (ITRANS) + light phonetic clean-up.

    Handles: Tamil via the ISCII-aligned Devanagari block (sanscript's Tamil scheme maps plain consonants to voiced
    aspirates), Malayalam chillu letters, candra O/E, nukta recomposition, final-schwa deletion ("limiTeDa" ->
    "limited"), anusvara -> n/m, ITRANS case/punctuation folding.
    """
    from indic_transliteration import sanscript
    from indic_transliteration.sanscript import transliterate

    schemes = {0x0900: sanscript.DEVANAGARI, 0x0980: sanscript.BENGALI, 0x0A00: sanscript.GURMUKHI,
               0x0A80: sanscript.GUJARATI, 0x0B00: sanscript.ORIYA, 0x0B80: "tamil", 0x0C00: sanscript.TELUGU,
               0x0C80: sanscript.KANNADA, 0x0D00: sanscript.MALAYALAM}
    pre = {
        # candra O / candra E -> O / E (Devanagari, Gujarati)
        "ऑ": "ओ", "ॉ": "ो", "ॅ": "े", "ॲ": "ए",
        "ઑ": "ઓ", "ૉ": "ો", "ૅ": "ે",
        # Malayalam chillus -> consonant + virama
        "ൺ": "ണ്", "ൻ": "ന്", "ർ": "ര്", "ൽ": "ല്",
        "ൾ": "ള്", "ൿ": "ക്",
    }
    nukta_pairs = {
        "क़": "क़", "ख़": "ख़", "ग़": "ग़", "ज़": "ज़",
        "ड़": "ड़", "ढ़": "ढ़", "फ़": "फ़", "य़": "य़",
        "ऩ": "न", "ऱ": "र", "ऴ": "ळ",
        "ড়": "ড়", "ঢ়": "ঢ়", "য়": "য়",
        "ਖ਼": "ਖ਼", "ਗ਼": "ਗ਼", "ਜ਼": "ਜ਼", "ਫ਼": "ਫ਼",
        "ਸ਼": "ਸ਼", "ਲ਼": "ਲ਼",
        "ଡ଼": "ଡ଼", "ଢ଼": "ଢ଼",
    }
    nuktas = "़়਼઼଼఼಼"
    vowels = set("aeiouAEIOU")
    out = []
    for tok in tokens:
        t = tok
        for a, b in pre.items():
            if a in t:
                t = t.replace(a, b)
        for a, b in nukta_pairs.items():
            if a in t:
                t = t.replace(a, b)
        t = "".join(ch for ch in t if ch not in nuktas)
        base = None
        for ch in t:
            o = ord(ch)
            if 0x0900 <= o < 0x0D80:
                base = 0x0900 + ((o - 0x0900) // 0x80) * 0x80
                break
        if base is None:
            out.append(tok)
            continue
        scheme = schemes[base]
        if scheme == "tamil":  # map onto Devanagari by block offset (same ISCII layout)
            t = "".join(chr(ord(c) - 0x0B80 + 0x0900) if 0x0B80 <= ord(c) < 0x0C00 else c for c in t)
            t = t.replace("ऩ", "न").replace("ऱ", "र").replace("ऴ", "ळ")
            scheme = sanscript.DEVANAGARI
        r = transliterate(t, scheme, sanscript.ITRANS)
        # final schwa deletion: consonant + inherent 'a' at word end (long vowel is 'A', kept)
        if len(r) > 2 and r[-1] == "a" and r[-2] not in vowels and r[-2].isalpha():
            r = r[:-1]
        r = (r.replace("RRi", "ri").replace("RRI", "ri").replace("LLi", "li").replace("RR", "t")
             .replace("~N", "n").replace("~n", "n").replace(".N", "n").replace(".n", "n")
             .replace("Hph", "f").replace("Hp", "f").replace(".h", "").replace(".a", "")
             .replace("GY", "gy").replace("x", "ksh").replace("è", "e").replace("ò", "o").replace("w", "v"))
        # anusvara: m before labials / at the end, n elsewhere
        buf = []
        for i, ch in enumerate(r):
            if ch == "M":
                nxt = r[i + 1] if i + 1 < len(r) else ""
                buf.append("m" if nxt in ("", "p", "b", "m", "P", "B") else "n")
            else:
                buf.append(ch)
        r = "".join(buf).lower()
        r = "".join(ch for ch in r if ("a" <= ch <= "z") or ("0" <= ch <= "9"))
        out.append(r if r else tok)
    return out


def set_translit_hook(fn: Callable[[list[str]], list[str]] | None) -> None:
    """Install a global transliteration hook (None restores default_translit)."""
    global _HOOK
    _HOOK = fn


def get_translit_hook() -> Callable[[list[str]], list[str]]:
    return _HOOK if _HOOK is not None else default_translit


# ====================================================================================================================
# Shared character-level cleaning
# ====================================================================================================================
def _encoding_fix(e: pl.Expr, off: frozenset) -> pl.Expr:
    """Mojibake repair, N°/degree signs, curly quotes, NFKC, control / zero-width removal."""
    if "mojibake" not in off:
        e = (e.str.replace_all(r"[ÂâÃ]\x80[\x90-\x95]", "-")
             .str.replace_all(r"[ÂâÃ]\x80[\x98\x99\x9b]", "'")
             .str.replace_all(r"[ÂâÃ]\x80[\x9c\x9d\x9e]", "\"")
             .str.replace_all(r"[ÂâÃ][\x80-\x9f][\x80-\xbf]?", " ")
             .str.replace_all(r"\x92", "'").str.replace_all(r"[\x93\x94]", "\"").str.replace_all(r"[\x96\x97]", "-"))
    if "quotes" not in off:
        e = (e.str.replace_all(r"(?i)\bn\s*[°º]\s*", "no ")          # N°9 / Nº 72 -> no 9 (before NFKC turns º into o)
             .str.replace_all(r"[°º]", " ")
             .str.replace_all(r"[’‘‛′`´]", "'").str.replace_all(r"[“”„″«»]", "\""))
    if "controls" not in off:
        e = (e.str.replace_all(r"\x1a", "'")                          # SUB = lost apostrophe/quote
             .str.replace_all(r"\\[ntr]", " ")                        # literal "\n" / "\t" sequences
             .str.replace_all(r"[\t\n\r]", " ")
             .str.replace_all(r"[\x00-\x1f\x7f-\x9f­​-‏‪-‮⁠-⁤﻿]", ""))
    if "nfkc" not in off:
        e = e.str.normalize("NFKC")
    return e


def _fold(e: pl.Expr, off: frozenset) -> pl.Expr:
    """Casefold + strip accents of Latin letters only (Indic vowel signs are combining marks and must stay)."""
    if "casefold" not in off:
        e = e.str.to_lowercase()
    if "accents" not in off:
        e = (e.str.normalize("NFKD").str.replace_all(r"(\p{Latin})\p{Mn}+", "${1}").str.normalize("NFC")
             .str.replace_many({"œ": "oe", "æ": "ae", "ß": "ss", "ø": "o", "ł": "l", "đ": "d", "ð": "d",
                                "þ": "th", "ı": "i", "⁄": "/"}))
    return e


def _apostrophes(e: pl.Expr) -> pl.Expr:
    # elision (l'europe, d'ares, o'brien) -> space; possessive / inner apostrophes (harvey's) -> deleted
    return e.str.replace_all(r"(^|[^\p{L}\p{N}])(\p{L})'(\p{L})", "${1}${2} ${3}").str.replace_all(r"['\"]", "")


# ====================================================================================================================
# Names
# ====================================================================================================================
_ID_TAG_RE = r"\(\s*id\s*[:#.]?\s*\d+\s*\)"
# "<label>.com" or a single glued token "<label>com" (S1 has 2 such tokens: "Telecom"; S2/S3 have ~8K each)
_DOMAIN_RE = r"^(?:www\.)?(?:[^\s@]+\.com|[a-z0-9-]{4,}com)$"


def _pre_domain(e: pl.Expr, off: frozenset) -> pl.Expr:
    if "id_tag" not in off:
        e = e.str.replace_all(_ID_TAG_RE, " ").str.strip_chars()
    return e


def _name_chain(e: pl.Expr, off: frozenset) -> pl.Expr:
    """String-level name cleaning after encoding fix + fold (and after the alias split)."""
    e = _pre_domain(e, off)
    if "brackets" not in off:
        e = e.str.replace_all(r"[\[\]]", " ")                          # keep tag content (75-77% is a real name word)
    if "domain" not in off:
        e = e.str.replace(r"^(?:www\.)?([^\s@]+)\.com$", "${1}").str.replace(r"^([a-z0-9-]{4,})com$", "${1}")
    if "junk_prefix" not in off:
        e = e.str.replace(r"^[^\p{L}\p{N}]+", "")
    if "acronym" not in off:
        e = (e.str.replace_all(r"\b(\p{L})\.(\p{L})(?:\.(\p{L}))?(?:\.(\p{L}))?(?:\.(\p{L}))?\b\.?", "${1}${2}${3}${4}${5}")
             .str.replace_all(r"\bl l (c|p)\b", "ll${1}"))
    e = e.str.replace_all("&", " and ")
    if "honorific" not in off:
        e = e.str.replace(r"^(?:m\s*/\s*s|messrs)\b\.?\s*", "")
    if "digit_fix" not in off:
        # between letters (Giff0rd, WHO1ESOME); at a word edge next to >=3 letters (5ervices, Denta1): measured on
        # train S1 names 2 + 0 such edge tokens vs 17.6K + 9.8K in S2 -> safe.
        for d, c in (("0", "o"), ("1", "l"), ("3", "e"), ("5", "s")):
            e = (e.str.replace_all(f"([a-z]){d}([a-z])", f"${{1}}{c}${{2}}")
                 .str.replace_all(f"([a-z]){d}([a-z])", f"${{1}}{c}${{2}}")
                 .str.replace_all(f"\\b{d}([a-z]{{3,}})", f"{c}${{1}}")
                 .str.replace_all(f"([a-z]{{3,}}){d}\\b", f"${{1}}{c}"))
        e = e.str.replace_all(r"\bln([a-z])", "in${1}")                # OCR l-for-I: lnc, lndia, lndustries
    if "punct" not in off:
        e = _apostrophes(e).str.replace_all(r"[^\p{L}\p{N}\p{M}]+", " ")
    e = e.str.replace_all(r"\s+", " ").str.strip_chars()
    if "legal" not in off:
        e = e.str.replace_all(r"\bpublic (?:limited|ltd)\b", "publiclimited").str.replace_all(
            r"\bp (ltd|limited)\b", "pvt ${1}")
    if "honorific" not in off:
        e = e.str.replace(r"^(?:(?:" + "|".join(_HONORIFICS) + r")\s+)+", "")
    return e


def _prep_name(e: pl.Expr, off: frozenset) -> pl.Expr:
    return _fold(_encoding_fix(e, off), off)


def _normalize_native_keys(keys: Iterable[str], off: frozenset = frozenset()) -> list[str]:
    s = pl.DataFrame({"k": list(keys)}).select(
        _name_chain(_prep_name(pl.col("k"), off), off).alias("k"))["k"]
    return s.to_list()


def _native_tables(off: frozenset):
    key = ("native", off)
    if key not in _CACHE:
        legal_keys = _normalize_native_keys(_NATIVE_LEGAL.keys(), off)
        legal = {k: v for k, v in zip(legal_keys, _NATIVE_LEGAL.values()) if k}
        filler = {k for k in _normalize_native_keys(_NATIVE_FILLER, off) if k}
        _CACHE[key] = (legal, filler)
    return _CACHE[key]


def _names(df: pl.DataFrame, name_col: str, off: frozenset, hook) -> pl.DataFrame:
    s = _prep_name(pl.col(name_col), off)
    df = df.with_columns(_n0=s)
    if "alias" not in off:
        mark = r"\s" + _ALIAS_MARK + r"\s"
        has = pl.col("_n0").str.contains(mark)
        real = pl.when(has).then(pl.col("_n0").str.replace(r"^.*?" + mark + r"\s*", "")).otherwise(pl.col("_n0"))
        brand = pl.when(has).then(pl.col("_n0").str.extract(r"^(.*?)" + mark, 1)).otherwise(None)
        df = df.with_columns(_real=real, _brand=brand)
    else:
        df = df.with_columns(_real=pl.col("_n0"), _brand=pl.lit(None, pl.String))
    df = df.with_columns(
        name_is_domain=_pre_domain(pl.col("_real"), off).str.contains(_DOMAIN_RE),
        name_is_handle=_pre_domain(pl.col("_real"), off).str.contains(r"^@[^\s@]+$"),
        name_clean=_name_chain(pl.col("_real"), off),
        name_alt=_name_chain(pl.col("_brand"), off),
    ).drop("_n0", "_real", "_brand")
    df = df.with_columns(name_alt=pl.when(pl.col("name_alt") == "").then(None).otherwise(pl.col("name_alt")))

    # ---- script
    has_indic = pl.col("name_clean").str.contains(f"[{INDIC}]")
    n_scr = pl.sum_horizontal([pl.col("name_clean").str.contains(rx).cast(pl.Int8) for _, _, rx in _SCRIPTS])
    has_lat = pl.col("name_clean").str.contains(r"\p{Latin}")
    scr = pl.lit("mixed")
    for nm, _, rx in reversed(_SCRIPTS):
        scr = pl.when(pl.col("name_clean").str.contains(rx)).then(pl.lit(nm)).otherwise(scr)
    df = df.with_columns(
        name_script=pl.when(~has_indic).then(pl.lit("latin"))
        .when((n_scr > 1) | has_lat).then(pl.lit("mixed")).otherwise(scr)
    )

    # ---- Indic token table (unique tokens only -> Python hook)
    ind_tok = (df.filter(pl.col("name_script") != "latin")
               .select(pl.col("name_clean").str.split(" ").alias("t")).explode("t")
               .filter(pl.col("t").str.contains(f"[{INDIC}]")).unique("t")["t"].to_list())
    tr = []
    if ind_tok and "translit" not in off:
        tr = hook(ind_tok)
    tr_map = dict(zip(ind_tok, tr)) if tr else {}
    native_legal, native_filler = _native_tables(off)
    default_tr = dict(zip(ind_tok, default_translit(ind_tok))) if ind_tok else {}

    legal_ranked = {} if "legal" in off else dict(_LEGAL_RANKED)
    drop = set()
    if "legal" not in off:
        drop |= set(LEGAL_CANON)
        for t in ind_tok:  # native-script legal tokens: table first, then default-translit spelling
            canon = native_legal.get(t) or LEGAL_CANON.get(default_tr.get(t, ""))
            if canon:
                legal_ranked[t] = next(v for k, v in _LEGAL_RANKED.items() if LEGAL_CANON[k] == canon)
                drop.add(t)
    if "filler" not in off:
        drop |= set(FILLER)
        for t in ind_tok:
            if t in native_filler or default_tr.get(t) in {"shri", "sri", "shree"}:
                drop.add(t)
    drop_l = sorted(drop)

    toks = pl.col("name_clean").str.split(" ")
    el = pl.element()
    core = toks.list.eval(pl.when(el.is_in(drop_l)).then(None).otherwise(el)).list.drop_nulls().list.join(" ")
    if "services_tail" not in off:
        tail = r"(?:^|\s)(?:services?\s?)+$"
        if _SERVICES_TAIL_MODE == "legal":  # only "... <legal form> service(s)" (97% injected, see report)
            legal_alt = "|".join(sorted((k for k in LEGAL_CANON if k.isascii()), key=len, reverse=True))
            flag = pl.col("name_clean").str.contains(r"\b(?:" + legal_alt + r")(?:\s+services?)+$")
            core = pl.when(flag).then(core.str.replace(tail, "")).otherwise(core)
        else:
            core = core.str.replace(tail, "")
    df = df.with_columns(_core=core)
    df = df.with_columns(
        name_core=pl.when(pl.col("_core") == "").then(pl.col("name_clean")).otherwise(pl.col("_core")),
        legal_form=(toks.list.eval(el.replace_strict(legal_ranked, default=None, return_dtype=pl.String))
                    .list.drop_nulls().list.unique().list.sort().list.eval(el.str.slice(2)).list.join(" ")
                    if legal_ranked else pl.lit("")),
    ).drop("_core")
    core_t = pl.col("name_core").str.split(" ")
    df = df.with_columns(
        name_sorted=core_t.list.unique().list.sort().list.join(" "),
        name_latin=(core_t.list.eval(el.replace(list(tr_map.keys()), list(tr_map.values()))).list.join(" ")
                    if tr_map else pl.col("name_core")),
    )
    return df


# ====================================================================================================================
# Addresses
# ====================================================================================================================
def _addr_prestring(e: pl.Expr, off: frozenset) -> pl.Expr:
    e = _fold(_encoding_fix(e, off), off)
    if "pobox" not in off:
        e = e.str.replace_all(r"\b(?:pmb|p\s*\.?\s*o\s*\.?\s*box)\s*[#:.-]?\s*\d+", " ")
    return e


def _addr_comp_expr(e: pl.Expr, off: frozenset) -> pl.Expr:
    """Element-wise cleaning of one address component (used inside list.eval)."""
    e = e.str.strip_chars()
    if "fake_null" not in off:
        e = pl.when(e.is_in(_FAKE_NULLS)).then(pl.lit(None, pl.String)).otherwise(e)
    if "addr_prefix" not in off:
        e = (e.str.replace_all(r"\bh\s*\.?\s*no\b\s*[.:#-]*", " ")
             .str.replace_all(r"\bno\b\s*[.:#-]*\s*(\d)", " ${1}"))
    e = _apostrophes(e)  # before the letter/digit split: "b\x1a5" -> "b'5" -> "b5" -> "b 5"
    e = (e.str.replace_all(r"\b(\d+)(?:st|nd|rd|th)\b", "${1}")
         .str.replace_all(r"(\d)(\p{L})", "${1} ${2}").str.replace_all(r"(\p{L})(\d)", "${1} ${2}"))
    if "depad" not in off:
        e = e.str.replace_all(r"\b0+(\d)", "${1}")
    e = e.str.replace_all(r"[^\p{L}\p{N}\p{M}]+", " ").str.strip_chars()
    if "fake_null" not in off:  # catches "< NULL >"-style leftovers
        e = pl.when(e.is_in(["null", "n a", "na", "nan", "none", "nil"])).then(None).otherwise(e)
    return pl.when(e == "").then(None).otherwise(e)


def _tok_map(country: str, off: frozenset) -> dict[str, str]:
    m: dict[str, str] = {}
    if "street_types" not in off:
        m.update({"US": _US_TOK, "France": _FR_TOK}.get(country, {}))
        if country == "India":
            m.update({k: v for k, v in _IN_TOK.items() if k not in _CITY_ALIAS_KEYS})
        if country not in {"US", "India", "France"}:
            m.update(_US_TOK)
    if "city_alias" not in off and country == "India":
        m.update({k: _IN_TOK[k] for k in _CITY_ALIAS_KEYS})
    return m


def _addr_components(e: pl.Expr, country: str, off: frozenset) -> pl.Expr:
    """Full address string -> list of canonical components."""
    comps = _addr_prestring(e, off).str.split(",").list.eval(_addr_comp_expr(pl.element(), off)).list.drop_nulls()
    tm = _tok_map(country, off)
    if tm:
        toks = comps.list.join(" , ").str.split(" ").list.eval(pl.element().replace(tm)).list.join(" ")
        comps = toks.str.split(" , ")
        comps = comps.list.eval(pl.when(pl.element() == "").then(None).otherwise(pl.element())).list.drop_nulls()
    return comps


def _state_map(country: str, off: frozenset) -> dict[str, str]:
    key = ("state", country, off)
    if key in _CACHE:
        return _CACHE[key]
    raw: dict[str, str] = {}
    if country == "US":
        for c, n in _US_STATES.items():
            raw[c] = c
            raw[n] = c
        raw.update(_US_STATE_EXTRA)
    elif country == "India":
        for c, names in _IN_STATES.items():
            for n in names:
                raw[n] = c
        for c in _IN_CODES_AS_KEYS:
            raw[c] = c
    elif country == "France":
        for c, names in _FR_REGIONS.items():
            for n in names:
                raw[n] = c
        for c, names in _FR_DEPTS.items():
            for n in names:
                raw[n] = c
    if not raw:
        _CACHE[key] = {}
        return {}
    # pass keys through the same component pipeline so they match cleaned components exactly
    kdf = pl.DataFrame({"k": list(raw.keys()), "v": list(raw.values())}).with_columns(
        c=_addr_components(pl.col("k"), country, off)).filter(pl.col("c").list.len() == 1)
    out = {c[0]: v for c, v in zip(kdf["c"].to_list(), kdf["v"].to_list())}
    _CACHE[key] = out
    return out


def _addresses(df: pl.DataFrame, addr_col: str, country: str, off: frozenset, debug: bool) -> pl.DataFrame:
    el = pl.element()
    df = df.with_columns(_comps=_addr_components(pl.col(addr_col), country, off))
    smap = {} if "state" in off else _state_map(country, off)
    if smap:
        keys, vals = list(smap.keys()), list(smap.values())
        df = df.with_columns(
            state_code=pl.col("_comps").list.eval(el.replace_strict(keys, vals, default=None, return_dtype=pl.String))
            .list.drop_nulls().list.last(),
            _ns=pl.col("_comps").list.eval(pl.when(el.is_in(keys)).then(None).otherwise(el)).list.drop_nulls(),
            _st=pl.col("_comps").list.eval(pl.when(el.is_in(keys)).then(el).otherwise(None)).list.drop_nulls(),
            addr_clean=pl.col("_comps").list.eval(el.replace(keys, vals)).list.join(", "),
        )
    else:
        df = df.with_columns(state_code=pl.lit(None, pl.String), _ns=pl.col("_comps"),
                             _st=pl.lit([], pl.List(pl.String)), addr_clean=pl.col("_comps").list.join(", "))
    joined = pl.col("_ns").list.join(" ")
    nums = joined.str.extract_all(r"\d+").list.eval(el.cast(pl.Int64, strict=False)).list.drop_nulls()
    # house number: first number that is neither a unit/floor number ("unit 289", "ste 100", "4 fl") nor a numbered
    # street name at the end of its component ("4 ave", "61 st").
    hn_src = pl.col("_ns").list.eval(
        el.str.replace_all(_UNIT_NUM_RE, " ").str.replace(_STREET_NUM_RE, " ")).list.join(" , ")
    tok_drop = sorted(_ADDR_TOKEN_DROP.get(country, set()))
    # city candidates: digit-free, not street-like
    cand = pl.col("_ns").list.eval(
        pl.when(el.str.contains(r"\d") | el.str.contains(_NON_CITY_RE.get(country, _NON_CITY_RE["default"])))
        .then(None)
        .otherwise(el.str.replace(_CITY_SUFFIX_RE, ""))).list.drop_nulls()
    if country == "India":
        known = pl.col("_cand").list.eval(pl.when(el.is_in(sorted(_INDIA_CITIES))).then(el).otherwise(None)).list.drop_nulls()
        city = pl.coalesce(known.list.first(), pl.col("_cand").list.last())
    else:
        city = pl.col("_cand").list.last()
    city = pl.coalesce(city, pl.when(pl.col("_st").list.len() >= 2).then(pl.col("_st").list.first()))
    toks = joined.str.split(" ")
    if tok_drop:
        toks = toks.list.eval(pl.when(el.is_in(tok_drop)).then(None).otherwise(el)).list.drop_nulls()
    df = df.with_columns(
        addr_tokens=toks.list.unique().list.sort().list.join(" "),
        house_number=hn_src.str.extract(r"(\d+)", 1),
        addr_numbers=nums.list.unique().list.sort().list.eval(el.cast(pl.String)).list.join(" "),
        _cand=cand,
    )
    non_city = _NON_CITY_RE.get(country, _NON_CITY_RE["default"])
    n_street = pl.col("_ns").list.eval((el.str.contains(r"\d") | el.str.contains(non_city)).cast(pl.UInt32)).list.sum()
    df = df.with_columns(city=city).with_columns(
        # empty, or only city-like (digit-free, non-street) components naming at most one distinct place
        addr_empty=(n_street == 0) & (pl.col("_cand").list.unique().list.len() <= 1),
        house_number=pl.col("house_number").str.replace(r"^0+(\d)", "${1}"),
    )
    if country == "France" and "state" not in off:  # 36% of FR S2/S3 addresses carry no region/department
        df = df.with_columns(state_code=pl.coalesce(
            pl.col("state_code"), pl.col("city").replace_strict(_FR_CITY_REGION, default=None, return_dtype=pl.String)))
    drop = ["_ns", "_st", "_cand"] + ([] if debug else ["_comps"])
    return df.drop(drop)


# ====================================================================================================================
# Public entry point
# ====================================================================================================================
def _multi_chunk(df: pl.DataFrame) -> pl.DataFrame:
    """Eager polars evaluates string/list expressions chunk-parallel only: a single-chunk frame runs on ONE thread
    (measured 6.3 s vs 0.86 s on 600K addresses). Split into ~2x thread-count chunks."""
    n = max(2, 2 * pl.thread_pool_size())
    h = df.height
    if h < 20_000:
        return df
    bounds = [i * h // n for i in range(n + 1)]
    return pl.concat([df.slice(bounds[i], bounds[i + 1] - bounds[i]) for i in range(n)], rechunk=False)


def normalize_records(
    df: pl.DataFrame,
    country_col: str = "country",
    *,
    name_col: str = "business_name",
    addr_col: str = "business_address",
    translit: Callable[[list[str]], list[str]] | None = None,
    disable: Iterable[str] = (),
    chunk_size: int = 2_000_000,
    debug: bool = False,
    what: str = "all",
) -> pl.DataFrame:
    """Normalize names + addresses. Returns entity_id (if present), country and OUTPUT_COLUMNS, in input row order.

    translit : hook for Indic tokens (unique tokens in -> ASCII out); default = current global hook.
    disable  : step names from STEPS to switch off (ablation).
    debug    : also return `_comps` (list of canonical address components before state removal).
    what     : "all" | "names" (only NAME_COLUMNS) | "addresses" (only ADDR_COLUMNS).
    """
    if what not in ("all", "names", "addresses"):
        raise ValueError("what must be 'all', 'names' or 'addresses'")
    off = frozenset(disable)
    bad = off - set(STEPS)
    if bad:
        raise ValueError(f"unknown steps {sorted(bad)}")
    hook = translit or get_translit_hook()
    keep = [c for c in ("entity_id",) if c in df.columns]
    base = df.select(keep + [country_col, name_col, addr_col]).with_row_index("_rid")
    base = base.with_columns(pl.col(name_col).fill_null(""), pl.col(addr_col).fill_null(""))
    parts = []
    for start in range(0, max(base.height, 1), chunk_size):
        chunk = base.slice(start, chunk_size)
        for (ctry,), sub in chunk.group_by([country_col], maintain_order=True):
            sub = _multi_chunk(sub)
            if what != "addresses":
                sub = _names(sub, name_col, off, hook)
            if what != "names":
                sub = _addresses(sub, addr_col, str(ctry), off, debug)
            parts.append(sub.drop(name_col, addr_col))
    if not parts:  # empty input
        schema = {c: pl.String for c in keep + ["country"] + OUTPUT_COLUMNS}
        schema.update({"name_is_domain": pl.Boolean, "name_is_handle": pl.Boolean, "addr_empty": pl.Boolean})
        return pl.DataFrame(schema=schema)
    out = pl.concat(parts, how="vertical_relaxed").sort("_rid").drop("_rid")
    if country_col != "country":
        out = out.rename({country_col: "country"})
    body = {"all": OUTPUT_COLUMNS, "names": NAME_COLUMNS, "addresses": ADDR_COLUMNS}[what]
    cols = keep + ["country"] + body + (["_comps"] if debug and what != "names" else [])
    return out.select(cols)


if __name__ == "__main__":  # quick smoke test
    import os
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    demo = pl.DataFrame({
        "entity_id": ["a", "b", "c", "d", "e"],
        "business_name": ["Harb0r and Finch, Llc", "Zelmori a/k/a Harbor and Finch, LLC", "कावेरी ट्रेडर्स प्राइवेट लिमिटेड",
                          "Association du \"làvoir", "Mandovi  Papers-Private Limited"],
        "business_address": ["##2208 K, NULL, MOBILE, AL", "52 Orchard Drive, Peoria, IL",
                             "H.NO 12 G.NO 34/5, PUNE, MILL ROAD, Maharashtra",
                             "N°7 AVENUE DES ÉRABLES, NANTES, Loire-Atlantique",
                             "LAKE VIEW ROAD, KAVERI NAGAR TOWN, ASANSOL, পশ্চিমবঙ্গ"],
        "country": ["US", "US", "India", "France", "India"],
    })
    with pl.Config(tbl_cols=-1, tbl_width_chars=250, fmt_str_lengths=60):
        print(normalize_records(demo))
