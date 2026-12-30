"""P2 normalizer: names + addresses -> canonical fields used by blocking and features.

Build (writes data_cache/p2/indic_dict.parquet and norm_*.parquet):
    .venv/Scripts/python.exe -m p2.norm
"""
import polars as pl
from anyascii import anyascii

from p2.common import DATA, WORK, Timer

INDIC = r"[\p{Devanagari}\p{Bengali}\p{Gurmukhi}\p{Gujarati}\p{Oriya}\p{Tamil}\p{Telugu}\p{Kannada}\p{Malayalam}]"

NULL_TOKENS = ["null", "<null>", "n/a", "na", "none", "nan", "nil", "-", "--", "?", "n.a", "n.a.", "n a"]

LEGAL_MAP = {
    "pvt": "private", "private": "private", "prívate": "private", "ltd": "limited", "limited": "limited",
    "inc": "inc", "incorporated": "inc", "corp": "corp", "corporation": "corp", "co": "co", "company": "co",
    "llc": "llc", "llp": "llp", "plc": "plc", "lp": "lp", "pllc": "pllc", "sarl": "sarl", "sas": "sas",
    "sasu": "sasu", "eurl": "eurl", "sa": "sa", "sci": "sci", "snc": "snc", "gmbh": "gmbh", "public": "public",
    "cie": "co",
}
HONORIFIC = {"dr", "mr", "mrs", "ms", "shri", "sri", "shree", "sree", "smt", "m", "s", "messrs", "mess"}
STOP = {"the", "and", "of", "de", "du", "des", "la", "le", "les", "et", "l", "d", "a", "an", "en", "aux", "au"}
CANON = {"laxmi": "lakshmi", "jay": "jai", "shiv": "shiva", "ets": "etablissements", "etablissement": "etablissements"}

US_STATES = {
    "alabama": "al", "alaska": "ak", "arizona": "az", "arkansas": "ar", "california": "ca", "colorado": "co",
    "connecticut": "ct", "delaware": "de", "florida": "fl", "georgia": "ga", "hawaii": "hi", "idaho": "id",
    "illinois": "il", "indiana": "in", "iowa": "ia", "kansas": "ks", "kentucky": "ky", "louisiana": "la",
    "maine": "me", "maryland": "md", "massachusetts": "ma", "michigan": "mi", "minnesota": "mn",
    "mississippi": "ms", "missouri": "mo", "montana": "mt", "nebraska": "ne", "nevada": "nv",
    "new hampshire": "nh", "new jersey": "nj", "new mexico": "nm", "new york": "ny", "north carolina": "nc",
    "north dakota": "nd", "ohio": "oh", "oklahoma": "ok", "oregon": "or", "pennsylvania": "pa",
    "rhode island": "ri", "south carolina": "sc", "south dakota": "sd", "tennessee": "tn", "texas": "tx",
    "utah": "ut", "vermont": "vt", "virginia": "va", "washington": "wa", "west virginia": "wv",
    "wisconsin": "wi", "wyoming": "wy", "district of columbia": "dc", "puerto rico": "pr",
}
US_CODES = set(US_STATES.values())
IN_STATES = {
    "maharashtra": "mh", "delhi": "dl", "uttar pradesh": "up", "karnataka": "ka", "tamil nadu": "tn",
    "west bengal": "wb", "gujarat": "gj", "telangana": "tg", "haryana": "hr", "rajasthan": "rj",
    "kerala": "kl", "madhya pradesh": "mp", "bihar": "br", "andhra pradesh": "ap", "punjab": "pb",
    "orissa": "od", "odisha": "od",
}
IN_CODES = set(IN_STATES.values()) | {"or", "ts"}
IN_NATIVE = {
    "महाराष्ट्र": "maharashtra", "दिल्ली": "delhi", "उत्तर प्रदेश": "uttar pradesh", "ಕರ್ನಾಟಕ": "karnataka",
    "தமிழ்நாடு": "tamil nadu", "পশ্চিমবঙ্গ": "west bengal", "ગુજરાત": "gujarat", "తెలంగాణ": "telangana",
    "हरियाणा": "haryana", "राजस्थान": "rajasthan", "കേരളം": "kerala", "बिहार": "bihar",
    "मध्य प्रदेश": "madhya pradesh", "ఆంధ్రప్రదేశ్": "andhra pradesh", "ਪੰਜਾਬ": "punjab", "ଓଡ଼ିଶା": "orissa",
}
FR_STATES = {"hauts de france": "hdf", "nord": "hdf", "pas de calais": "hdf", "nouvelle aquitaine": "naq",
             "gironde": "naq", "pays de la loire": "pdl", "loire atlantique": "pdl"}

ADDR_MAP = {
    # street types (all countries)
    "street": "st", "st": "st", "saint": "st", "road": "rd", "rd": "rd", "avenue": "ave", "ave": "ave", "av": "ave",
    "drive": "dr", "dr": "dr", "lane": "ln", "ln": "ln", "court": "ct", "ct": "ct", "boulevard": "blvd",
    "blvd": "blvd", "bd": "blvd", "bld": "blvd", "place": "pl", "pl": "pl", "circle": "cir", "cir": "cir",
    "highway": "hwy", "hwy": "hwy", "parkway": "pkwy", "pkwy": "pkwy", "terrace": "ter", "trail": "trl",
    "trl": "trl", "square": "sq", "sq": "sq", "point": "pt", "mount": "mt", "fort": "ft",
    "north": "n", "south": "s", "east": "e", "west": "w", "northeast": "ne", "northwest": "nw",
    "southeast": "se", "southwest": "sw", "apartment": "apt", "apt": "apt", "suite": "ste", "ste": "ste",
    "building": "bldg", "bldg": "bldg", "floor": "fl", "fl": "fl", "flr": "fl", "near": "nr", "nr": "nr",
    "opposite": "opp", "opp": "opp", "sector": "sec", "sec": "sec", "colony": "col", "impasse": "imp",
    "imp": "imp", "chemin": "chemin", "cours": "crs", "crs": "crs", "route": "rte", "rte": "rte",
    "allee": "allee", "residence": "res", "res": "res", "quai": "quai",
    # city aliases
    "bombay": "mumbai", "calcutta": "kolkata", "madras": "chennai", "bengaluru": "bangalore",
    "gurugram": "gurgaon", "poona": "pune", "trivandrum": "thiruvananthapuram", "baroda": "vadodara",
}
FR_EXTRA = {"r": "rue", "rue": "rue", "all": "allee", "che": "chemin", "bis": "", "ter": "", "b": ""}
ADDR_DROP = {"no", "hno", "hn", "nos", "house", "pmb", "box", "po", "p", "o"}


def fold(e: pl.Expr) -> pl.Expr:
    """Mojibake/control repair + accent folding + lowercase (for Latin text)."""
    e = e.str.replace_all(r"[ÂâÃ]\x{80}[\x{98}\x{99}\x{9C}\x{9D}]", "")
    e = e.str.replace_all(r"[ÂâÃ][\x{80}-\x{BF}]{1,2}", " ")
    e = e.str.replace_all(r"[\x{00}-\x{1F}\x{7F}-\x{9F}]", "")
    e = e.str.replace_all(r"[’‘`´']", "")
    e = e.str.replace_all(r"[°º]", " ")
    e = e.str.replace_all("æ", "ae").str.replace_all("Æ", "ae").str.replace_all("œ", "oe").str.replace_all("Œ", "oe")
    e = e.str.normalize("NFKD").str.replace_all(r"\p{Mn}", "")
    return e.str.to_lowercase()


# ---------------------------------------------------------------- Indic dictionary
def clean_indic_token(e: pl.Expr) -> pl.Expr:
    return e.str.replace_all(r"[\.\,\(\)\-\"'\[\]]", "").str.replace_all("‌", "").str.replace_all("‍", "")


def latin_tokens_raw(e: pl.Expr) -> pl.Expr:
    """Latin name -> list of tokens (folded, punctuation split) incl. legal words; used for dictionary alignment."""
    x = fold(e).str.replace_all("&", " and ").str.replace_all(r"[^\p{L}\p{N}]+", " ").str.strip_chars()
    return x.str.split(" ")


def build_indic_dict(train_owner_ids: pl.Series, T: Timer) -> pl.DataFrame:
    """Align Indic-script S2/S3 names with their owner's S1 name, token by token."""
    gt = pl.read_parquet(DATA / "train_gt.parquet")
    pairs = (gt.select(pl.col("source1_entity_id").alias("owner"), pl.col("matched_entity_ids").str.split(",").alias("m"))
               .explode("m").filter(pl.col("m") != ""))
    pairs = pairs.filter(pl.col("owner").is_in(train_owner_ids.implode()))
    rec = pl.concat([pl.read_parquet(DATA / f"train_{s}.parquet", columns=["entity_id", "business_name"]) for s in ["s2", "s3"]])
    rec = rec.filter(pl.col("business_name").str.contains(INDIC))
    s1 = pl.read_parquet(DATA / "train_s1.parquet", columns=["entity_id", "business_name"])
    d = (pairs.join(rec, left_on="m", right_on="entity_id")
              .join(s1.rename({"business_name": "s1_name", "entity_id": "owner"}), on="owner"))
    d = d.with_columns(pl.col("business_name").str.strip_chars().str.split(" ").list.eval(
                           pl.element().filter(pl.element() != "")).alias("it"),
                       latin_tokens_raw(pl.col("s1_name")).alias("lt"))
    d = d.filter(pl.col("it").list.len() == pl.col("lt").list.len())
    T.log(f"indic dict: {d.height:,} aligned names")
    e = d.select(pl.int_range(pl.len()).alias("rid"), "it", "lt").explode(["it", "lt"])
    e = e.filter(pl.col("it").str.contains(INDIC)).with_columns(clean_indic_token(pl.col("it")).alias("it"))
    c = e.group_by("it", "lt").len()
    tot = c.group_by("it").agg(pl.col("len").sum().alias("tot"))
    best = c.sort("len", descending=True).group_by("it").head(1).join(tot, on="it").with_columns(
        (pl.col("len") / pl.col("tot")).alias("purity"))
    best = best.filter((pl.col("tot") >= 2) & (pl.col("purity") >= 0.5)).rename({"it": "indic", "lt": "latin"})
    T.log(f"indic dict: {best.height:,} tokens, purity>=0.999 share {(best['purity'] >= 0.999).mean():.3f}")
    return best.select("indic", "latin", "tot", "purity")


def translit_names(df: pl.DataFrame, col: str, dct: pl.DataFrame) -> pl.DataFrame:
    """Replace Indic tokens by dictionary Latin words (fallback anyascii). Adds n_indic, n_oov, and rewrites col."""
    df = df.with_row_index("_rid")
    has = df.filter(pl.col(col).str.contains(INDIC))
    if has.height == 0:
        return df.drop("_rid").with_columns(pl.lit(False).alias("n_indic"), pl.lit(0).cast(pl.Int32).alias("n_oov"))
    tok = (has.select("_rid", pl.col(col).str.split(" ").alias("tk")).explode("tk")
              .with_row_index("_pos").filter(pl.col("tk").is_not_null()))
    tok = tok.with_columns(pl.col("tk").str.contains(INDIC).alias("isind"), clean_indic_token(pl.col("tk")).alias("ct"))
    tok = tok.join(dct.select(pl.col("indic").alias("ct"), "latin"), on="ct", how="left")
    oov = tok.filter(pl.col("isind") & pl.col("latin").is_null())["ct"].unique().to_list()
    fb = pl.DataFrame({"ct": oov, "fb": [anyascii(x).lower() for x in oov]}, schema={"ct": pl.String, "fb": pl.String})
    tok = tok.join(fb, on="ct", how="left").with_columns(
        pl.when(~pl.col("isind")).then(pl.col("tk")).otherwise(pl.coalesce("latin", "fb")).alias("out"),
        (pl.col("isind") & pl.col("latin").is_null()).alias("is_oov"))
    agg = tok.sort("_pos").group_by("_rid").agg(pl.col("out").str.join(" ").alias("_new"), pl.col("is_oov").sum().cast(pl.Int32).alias("n_oov"))
    df = df.join(agg, on="_rid", how="left").with_columns(
        pl.col("_new").is_not_null().alias("n_indic"), pl.col("n_oov").fill_null(0),
        pl.coalesce("_new", pl.col(col)).alias(col)).drop("_new", "_rid")
    return df


# ---------------------------------------------------------------- names
def name_fields(df: pl.DataFrame, col: str = "business_name") -> pl.DataFrame:
    raw = pl.col(col)
    df = df.with_columns(
        raw.str.strip_chars().str.replace_all('"', "").str.contains(r"^[A-Z]{2,5}$").alias("n_acr"),
    )
    aka = r"(?i)\s(?:a/k/a|aka|a\.k\.a\.?|d/b/a|dba|t/a)\s+"
    df = df.with_columns(
        pl.when(raw.str.contains(aka)).then(raw.str.replace(r"(?i)^.*?\s(?:a/k/a|aka|a\.k\.a\.?|d/b/a|dba|t/a)\s+", "")).otherwise(raw).alias("_main"),
        pl.when(raw.str.contains(aka)).then(raw.str.extract(r"(?i)^(.*?)\s(?:a/k/a|aka|a\.k\.a\.?|d/b/a|dba|t/a)\s", 1)).otherwise(pl.lit("")).alias("_alt"),
    )

    def clean(e):
        e = e.str.replace_all(r"(?i)\(\s*id\s*:?\s*\d+\s*\)", " ").str.replace_all(r"\[[^\]]*\]", " ")
        e = e.str.replace_all(r"(?i)^www\.", "").str.replace_all(r"(?i)\.(?:com|net|org|co\.in|in|co|io|biz|info|fr|us)\b", " ")
        e = fold(e)
        e = e.str.replace_all(r"\bl\.?\s?l\.?\s?c\b\.?", " llc ").str.replace_all(r"\bl\.?\s?l\.?\s?p\b\.?", " llp ")
        e = e.str.replace_all(r"\bs\.a\.r\.l\b\.?", " sarl ").str.replace_all(r"\bs\.a\.s\b\.?", " sas ").str.replace_all(r"\bm\s?/\s?s\b\.?", " ")
        e = e.str.replace_all("&", " and ").str.replace_all("@", " ")
        e = e.str.replace_all(r"([a-z])0([a-z])", "${1}o${2}").str.replace_all(r"([a-z])0([a-z])", "${1}o${2}")
        e = e.str.replace_all(r"([a-z])1([a-z])", "${1}l${2}").str.replace_all(r"([a-z])1([a-z])", "${1}l${2}")
        e = e.str.replace_all(r"([a-z])0(\s|$)", "${1}o${2}")
        e = e.str.replace_all(r"[^\p{L}\p{N}]+", " ").str.strip_chars()
        return e

    df = df.with_columns(clean(pl.col("_main")).alias("n_lat"), clean(pl.col("_alt")).alias("_altl"))
    legal_keys = list(LEGAL_MAP.keys())
    drop = list(HONORIFIC | STOP)

    def core(e):
        t = e.str.split(" ").list.eval(pl.element().filter(pl.element() != ""))
        t = t.list.eval(pl.element().replace(CANON))
        return t.list.eval(pl.element().filter(~pl.element().is_in(legal_keys) & ~pl.element().is_in(drop)))

    df = df.with_columns(
        core(pl.col("n_lat")).alias("_ct"),
        core(pl.col("_altl")).list.join(" ").alias("n_alt"),
        pl.col("n_lat").str.split(" ").list.eval(pl.element().filter(pl.element().is_in(legal_keys)).replace(LEGAL_MAP))
          .list.unique().list.sort().list.join(" ").alias("n_legal"),
    )
    df = df.with_columns(
        pl.col("_ct").list.join(" ").alias("n_core"),
        pl.col("_ct").list.sort().list.join(" ").alias("n_key"),
        pl.col("_ct").list.join("").alias("n_nospace"),
        pl.col("_ct").list.eval(pl.element().str.slice(0, 1)).list.join("").alias("n_init"),
        pl.col("n_lat").str.split(" ").list.eval(pl.element().filter(~pl.element().is_in(drop) & (pl.element() != "")).str.slice(0, 1)).list.join("").alias("n_init_all"),
    )
    return df.drop("_main", "_alt", "_altl", "_ct")


# ---------------------------------------------------------------- addresses
def addr_fields(df: pl.DataFrame, col: str = "business_address") -> pl.DataFrame:
    a = pl.col(col)
    for k, v in IN_NATIVE.items():
        a = a.str.replace_all(k, v, literal=True)
    a = a.str.replace_all(r"(?i)(^|[^a-z])n\s*[°º]\s*", "${1} ")
    a = fold(a)
    df = df.with_columns(a.alias("_a"))
    comps = pl.col("_a").str.split(",").list.eval(pl.element().str.strip_chars())
    comps = comps.list.eval(pl.element().filter((pl.element() != "") & ~pl.element().is_in(NULL_TOKENS)))
    df = df.with_columns(comps.alias("_c"))
    # canonical state: any component (hyphens->spaces) matching the country's state vocabulary
    cnorm = pl.col("_c").list.eval(pl.element().str.replace_all(r"[\-\.]", " ").str.replace_all(r"\s+", " ").str.strip_chars())
    us_map = {**US_STATES, **{c: c for c in US_CODES}}
    in_map = {**IN_STATES, **{c: ("od" if c == "or" else "tg" if c == "ts" else c) for c in IN_CODES}}
    df = df.with_columns(cnorm.alias("_cn"))
    st_us = pl.col("_cn").list.eval(pl.element().replace_strict(us_map, default=None)).list.drop_nulls().list.last()
    st_in = pl.col("_cn").list.eval(pl.element().replace_strict(in_map, default=None)).list.drop_nulls().list.last()
    st_fr = pl.col("_cn").list.eval(pl.element().replace_strict(FR_STATES, default=None)).list.drop_nulls().list.last()
    df = df.with_columns(pl.when(pl.col("country") == "US").then(st_us)
                         .when(pl.col("country") == "India").then(st_in)
                         .when(pl.col("country") == "France").then(st_fr).otherwise(None).fill_null("").alias("a_state"))
    # remove state components from the token text
    state_vocab = list(us_map.keys()) + list(in_map.keys()) + list(FR_STATES.keys())
    keep = pl.col("_cn").list.eval(pl.element().filter(~pl.element().is_in(state_vocab)))
    txt = keep.list.join(" ")
    txt = txt.str.replace_all("#", " ").str.replace_all(r"(\d)(st|nd|rd|th)\b", "${1}")
    txt = txt.str.replace_all(r"(\d)([a-z])", "${1} ${2}").str.replace_all(r"([a-z])(\d)", "${1} ${2}")
    txt = txt.str.replace_all(r"[^\p{L}\p{N}]+", " ").str.strip_chars()
    toks = txt.str.split(" ").list.eval(pl.element().filter(pl.element() != ""))
    toks = toks.list.eval(pl.element().replace(ADDR_MAP))
    fr = pl.col("country") == "France"
    toks = pl.when(fr).then(toks.list.eval(pl.element().replace(FR_EXTRA)).list.eval(pl.element().filter(pl.element() != ""))).otherwise(toks)
    toks = toks.list.eval(pl.element().filter(~pl.element().is_in(list(ADDR_DROP))))
    toks = toks.list.eval(pl.when(pl.element().str.contains(r"^\d+$")).then(pl.element().str.strip_chars_start("0").replace("", "0")).otherwise(pl.element()))
    df = df.with_columns(toks.alias("_t"))
    df = df.with_columns(
        pl.col("_t").list.join(" ").alias("a_text"),
        pl.col("_t").list.eval(pl.element().filter(~pl.element().str.contains(r"^\d+$"))).list.join(" ").alias("a_words"),
        pl.col("_t").list.eval(pl.element().filter(pl.element().str.contains(r"^\d+$"))).alias("_nums"),
        (pl.col(col).str.strip_chars() == "").alias("a_empty"),
    )
    df = df.with_columns(
        pl.col("_nums").list.first().fill_null("").alias("a_house"),
        pl.col("_nums").list.unique().list.sort().list.join(" ").alias("a_nums"),
    )
    # street core: first alphabetic token (len>=3, not a street type/direction) after the house number
    stype = set(ADDR_MAP.values()) | set(FR_EXTRA.values()) | {"rue", "marg", "nagar", "unit", "blk", "block", "plot", "flat", "shop", "road"}
    words = pl.col("_t").list.eval(pl.element().filter(~pl.element().str.contains(r"\d") & (pl.element().str.len_chars() >= 3) & ~pl.element().is_in(list(stype))))
    df = df.with_columns(words.list.first().fill_null("").alias("a_street"))
    return df.drop("_a", "_c", "_cn", "_t", "_nums")


_US_MAP = {**US_STATES, **{c: c for c in US_CODES}}
_IN_MAP = {**IN_STATES, **{c: ("od" if c == "or" else "tg" if c == "ts" else c) for c in IN_CODES}}
STATE_TABLE = pl.DataFrame(
    [("US", k, v) for k, v in _US_MAP.items()] + [("India", k, v) for k, v in _IN_MAP.items()] +
    [("France", k, v) for k, v in FR_STATES.items()], schema=["country", "cn", "st"], orient="row")
STATE_VOCAB = pl.DataFrame({"cn": sorted(set(_US_MAP) | set(_IN_MAP) | set(FR_STATES))})
ADDR_TABLE = pl.DataFrame({"tk": list(ADDR_MAP.keys()), "m1": list(ADDR_MAP.values())})
FR_TABLE = pl.DataFrame({"m1": list(FR_EXTRA.keys()), "m2": list(FR_EXTRA.values())})
STYPE = sorted(set(ADDR_MAP.values()) | set(FR_EXTRA.values()) | {"rue", "marg", "nagar", "unit", "blk", "block", "plot", "flat", "shop", "road"})


def addr_fields_fast(df: pl.DataFrame, col: str = "business_address") -> pl.DataFrame:
    """Same output as addr_fields, but via explode/join/aggregate (much faster than list.eval+replace)."""
    a = pl.col(col)
    for k, v in IN_NATIVE.items():
        a = a.str.replace_all(k, v, literal=True)
    a = a.str.replace_all(r"(?i)(^|[^a-z])n\s*[°º]\s*", "${1} ")
    a = fold(a)
    base = df.with_row_index("_rid").select("_rid", "country", a.alias("_a"), (pl.col(col).str.strip_chars() == "").alias("a_empty"))
    comps = (base.select("_rid", "country", pl.col("_a").str.split(",").alias("c")).explode("c")
                 .with_columns(pl.int_range(pl.len()).over("_rid").alias("_ci"), pl.col("c").str.strip_chars())
                 .filter(pl.col("c").is_not_null() & (pl.col("c") != "") & ~pl.col("c").is_in(NULL_TOKENS))
                 .with_columns(pl.col("c").str.replace_all(r"[\-\.]", " ").str.replace_all(r"\s+", " ").str.strip_chars().alias("cn")))
    st = (comps.join(STATE_TABLE, on=["country", "cn"]).sort("_ci").group_by("_rid").agg(pl.col("st").last().alias("a_state")))
    keep = comps.join(STATE_VOCAB, on="cn", how="anti").sort("_rid", "_ci").group_by("_rid", maintain_order=True).agg(pl.col("cn").str.join(" ").alias("txt"))
    txt = pl.col("txt").str.replace_all("#", " ").str.replace_all(r"(\d)(st|nd|rd|th)\b", "${1}")
    txt = txt.str.replace_all(r"(\d)([a-z])", "${1} ${2}").str.replace_all(r"([a-z])(\d)", "${1} ${2}")
    txt = txt.str.replace_all(r"[^\p{L}\p{N}]+", " ").str.strip_chars()
    tk = (keep.select("_rid", txt.str.split(" ").alias("tk")).explode("tk")
              .with_columns(pl.int_range(pl.len()).over("_rid").alias("_ti"))
              .filter(pl.col("tk").is_not_null() & (pl.col("tk") != "")))
    tk = tk.join(base.select("_rid", "country"), on="_rid").join(ADDR_TABLE, on="tk", how="left").with_columns(pl.coalesce("m1", "tk").alias("m1"))
    tk = tk.join(FR_TABLE, on="m1", how="left").with_columns(
        pl.when((pl.col("country") == "France") & pl.col("m2").is_not_null()).then(pl.col("m2")).otherwise(pl.col("m1")).alias("t"))
    tk = tk.filter((pl.col("t") != "") & ~pl.col("t").is_in(list(ADDR_DROP)))
    isnum = pl.col("t").str.contains(r"^\d+$")
    tk = tk.with_columns(pl.when(isnum).then(pl.col("t").str.strip_chars_start("0").replace("", "0")).otherwise(pl.col("t")).alias("t"), isnum.alias("isnum"))
    tk = tk.sort("_rid", "_ti")
    agg = tk.group_by("_rid", maintain_order=True).agg(
        pl.col("t").str.join(" ").alias("a_text"),
        pl.col("t").filter(~pl.col("isnum")).str.join(" ").alias("a_words"),
        pl.col("t").filter(pl.col("isnum")).first().alias("a_house"),
        pl.col("t").filter(pl.col("isnum")).unique().sort().str.join(" ").alias("a_nums"),
        pl.col("t").filter(~pl.col("t").str.contains(r"\d") & (pl.col("t").str.len_chars() >= 3) & ~pl.col("t").is_in(STYPE)).first().alias("a_street"),
    )
    out = base.select("_rid", "a_empty").join(st, on="_rid", how="left").join(agg, on="_rid", how="left")
    out = out.with_columns([pl.col(c).fill_null("") for c in ["a_state", "a_text", "a_words", "a_house", "a_nums", "a_street"]])
    return pl.concat([df, out.sort("_rid").drop("_rid")], how="horizontal")


def normalize_frame(df: pl.DataFrame, dct: pl.DataFrame) -> pl.DataFrame:
    df = translit_names(df, "business_name", dct)
    df = name_fields(df)
    df = addr_fields_fast(df)
    return df


KEEP = ["entity_id", "country", "n_indic", "n_oov", "n_acr", "n_lat", "n_core", "n_key", "n_nospace", "n_alt",
        "n_legal", "n_init", "n_init_all", "a_text", "a_words", "a_nums", "a_house", "a_street", "a_state", "a_empty"]


def main():
    T = Timer(log_path=str(WORK.parent.parent / "logs" / "p2_norm.log"))
    split = pl.read_parquet(WORK / "split_s1.parquet")
    train_owner = split.filter(pl.col("fold") >= 1)["entity_id"]
    dct = build_indic_dict(train_owner, T)
    dct.write_parquet(WORK / "indic_dict.parquet")
    for part in ["train", "test"]:
        for s in ["s1", "s2", "s3"]:
            df = pl.read_parquet(DATA / f"{part}_{s}.parquet", columns=["entity_id", "business_name", "business_address", "country"])
            out = normalize_frame(df, dct).select(KEEP)
            out.write_parquet(WORK / f"norm_{part}_{s}.parquet")
            T.log(f"{part}_{s}: {out.height:,} rows | indic {out['n_indic'].sum():,} oov-names {(out['n_oov'] > 0).sum():,} "
                  f"| empty core {(out['n_core'] == '').sum():,} | state found {(out['a_state'] != '').mean():.4f}")


if __name__ == "__main__":
    main()
