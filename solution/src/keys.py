"""Cheap, label-free blocking keys as polars expressions (used by diagnostics and the v0 baseline).

name_key   : NFKD accent-strip, casefold, punctuation -> space, drop legal/stop tokens, token-sort
digits_key : sorted unique digit runs of the address, leading zeros stripped
street_key : first house number + the first 3+ letter word after it ("161 redmond")
"""
import polars as pl

# Legal forms + filler tokens that carry no identity (US, India, France). Kept deliberately small and generic.
LEGAL = [
    "the", "and", "of", "de", "des", "du", "la", "le", "les", "et",
    "inc", "incorporated", "corp", "corporation", "co", "company", "llc", "l", "c", "lc", "llp", "lp", "ltd", "limited",
    "plc", "pllc", "pc", "pa", "pvt", "private", "pte", "public", "group",
    "sarl", "sas", "sasu", "eurl", "sa", "sci", "snc", "scop", "scm", "selarl",
    "m", "s", "ms", "mr", "mrs", "dr", "shri", "smt", "sri",
]


def _strip_accents_lower(e: pl.Expr) -> pl.Expr:
    return e.str.normalize("NFKD").str.replace_all(r"\p{M}", "").str.to_lowercase()


def name_key(col: str = "business_name") -> pl.Expr:
    s = _strip_accents_lower(pl.col(col)).str.replace_all(r"[^\p{L}\p{N}]+", " ")
    return (
        s.str.split(" ")
        .list.eval(pl.element().filter((pl.element() != "") & ~pl.element().is_in(LEGAL)))
        .list.sort()
        .list.join(" ")
    )


def digits_key(col: str = "business_address") -> pl.Expr:
    return (
        pl.col(col).str.extract_all(r"\d+")
        .list.eval(pl.element().str.strip_chars_start("0"))
        .list.eval(pl.when(pl.element() == "").then(pl.lit("0")).otherwise(pl.element()))
        .list.unique()
        .list.sort()
        .list.join(" ")
    )


def street_key(col: str = "business_address") -> pl.Expr:
    s = _strip_accents_lower(pl.col(col)).str.replace_all(r"[#°º]", " ")
    num = s.str.extract(r"(\d+)[a-z]?\s+([a-z]{3,})", 1).str.strip_chars_start("0")
    word = s.str.extract(r"(\d+)[a-z]?\s+([a-z]{3,})", 2)
    return pl.when(num.is_not_null() & (num != "")).then(num + " " + word).otherwise(None)
