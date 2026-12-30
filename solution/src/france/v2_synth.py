"""France v2, step 2: synthetic France universe syn_FR_v2 = FR_b1 + co-located SIBLING-SWAP decoys ("sibsub").

New orphan type `sibsub` (a hook on src/france/ovh_synth._gen_chunk; the ovh_* modules are not edited): for a share
of the orphan pool, an orphan record at the S1's OWN address (usual orphan-role address noise) whose name = the S1
name with ONE content token (not a legal form, not a France decoy suffix) replaced by a token drawn from the in-token
distribution of the unrelated band measured on test France (data_cache/fr/v2/vocab_sub1.json, step 1, label-free).
Everything else is FR_b1: the A-noise France overlay, the sizes (pool = real France pool), the +K rates measured
label-free for France (`equal`, `suffix` unchanged); the sibsub share is taken proportionally from the UNMEASURED
orphan types (rname / free / coloc / variant / vrepl).

  python -m src.france.v2_synth overlay [--share S]      # data_cache/fr/v2/overlay_FR_v2.json (+ profile diff check)
  python -m src.france.v2_synth smoke                    # 3,000 S1, single process: examples + share estimate
  python -m src.france.v2_synth build [--jobs 8]         # ovh_synth_pipe.stage_build("FR", "FR_v2") with the hook
  python -m src.france.v2_synth measure                  # achieved share of unrelated one-substitution pairs among
                                                         # same-address kept candidates (vs the target), by kind
Work dir data_cache/fr/ovh/syn_FR_v2/ (created by stage_build; existing universes are not modified).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from src.france import ovh_synth as G  # noqa: I001

TAG = "FR_v2"
_ORIG_GEN_CHUNK = G._gen_chunk          # captured before any patch (also in spawned workers: unpatched module)
DECOY_SUFFIX = {"france", "groupe", "developpement", "participations", "distribution", "holding", "international"}


def _case_like(new: str, like: str) -> str:
    if like.isupper() and len(like) > 1:
        return new.upper()
    if like[:1].isupper():
        return new[:1].upper() + new[1:]
    return new


def sibsub_name(rng: random.Random, toks: list[str], vocab) -> list[str] | None:
    """S1 name tokens with one eligible content token replaced by a vocabulary token; None when no token is eligible."""
    ci = [i for i, t in enumerate(toks)
          if G._is_content(t) and t.isalpha() and G.SR.fold(t).lower() not in DECOY_SUFFIX]
    if not ci:
        return None
    i = rng.choice(ci)
    have = {G.SR.fold(t).lower() for t in toks}
    new = None
    for _ in range(6):
        cand = G._choice_w(rng, vocab)
        if cand not in have:
            new = cand
            break
    if new is None:
        return None
    out = list(toks)
    out[i] = _case_like(new, toks[i])
    return out


def v2_gen_chunk(args):
    """ovh_synth._gen_chunk with the extra kind 'sibsub'; every other job is delegated to the original function."""
    chunk_id, seed, jobs = args
    mine = [j for j in jobs if j[0] == "sibsub"]
    rest = [j for j in jobs if j[0] != "sibsub"]
    out = _ORIG_GEN_CHUNK((chunk_id, seed, rest)) if rest else []
    if not mine:
        return out
    rng = random.Random(seed * 1_000_003 + chunk_id + 7_919)
    W = G._W
    nn, an, prof, cities, pool = W["nn"], W["an"], W["prof"], W["cities"], W["pool"]
    op = prof["orphan"]
    vocab = op["sibsub_vocab"]
    for job in mine:
        _, owner, name, addr, state, src = job
        parsed = an.parse(addr)
        toks = sibsub_name(rng, name.split(), vocab)
        if toks is None:                       # no eligible content token: fall back to the FR_b1 'coloc' orphan
            toks = G.self_rname(rng, pool, op)
            kind = "orphan_a"
        else:
            kind = "sibsub"
        p = prof["src"][src]["orphan"]
        out.append((src, None, kind, nn.noise(rng, " ".join(toks), state, p), an.noise(rng, parsed, p, src, cities)))
    return out


def install():
    """Route ovh_synth.generate_universe's worker function to v2_gen_chunk (pickled by reference for spawn workers)."""
    G._gen_chunk = v2_gen_chunk


# ---------------------------------------------------------------------------------------------------------------------
def write_overlay(share: float | None = None) -> Path:
    from src.france import v2_common as VC
    voc = json.loads((VC.V2 / "vocab_sub1.json").read_text(encoding="utf-8"))
    s = float(share) if share is not None else float(voc["sizing"]["sibsub_share_of_orphans"])
    ov = G.overlay_from_fr_noise(json.loads(G.FR_RATES.read_text(encoding="utf-8")))
    base = G.load_profile("France")
    types = dict(base["orphan"]["types"])
    measured = {"equal", "suffix"}                       # label-free France rates (03e / 06b): unchanged
    free_mass = sum(v for k, v in types.items() if k not in measured)
    new = {k: (v if k in measured else v * (free_mass - s) / free_mass) for k, v in types.items()}
    new["sibsub"] = s
    assert abs(sum(new.values()) - 1.0) < 1e-9
    vocab = [[t, c] for t, c in voc["in_tokens_unrelated"]]
    ov["orphan"] = {"types": new, "sibsub_vocab": vocab}
    ov["note"] = (f"France v2 syn_FR_v2: FR_b1 profile + orphan type 'sibsub' (share {s:.4f} of the orphan pool, "
                  f"taken proportionally from rname/free/coloc/variant/vrepl; equal/suffix unchanged); vocabulary = "
                  f"in-token distribution of the unrelated (<50) one-substitution band on test France "
                  f"({len(vocab)} tokens, {sum(c for _, c in vocab):,} pairs); target share of unrelated "
                  f"one-substitution pairs among same-address candidates {voc['sizing']['target_share']:.4f}")
    out = VC.V2 / "overlay_FR_v2.json"
    out.write_text(json.dumps({"synth_profile_overlay": ov}, indent=1, ensure_ascii=False), encoding="utf-8")
    # check: the resulting profile differs from FR_b1's saved profile only in orphan.types / orphan.sibsub_vocab
    p2 = G.load_profile("France", overlay=str(out))
    p1 = json.loads((VC.syn_dir("FR_b1") / "profile.json").read_text(encoding="utf-8"))
    p2j = json.loads(json.dumps(p2, default=float))
    diffs = _diff(p1, p2j, "")
    allowed = ("orphan.types", "orphan.sibsub_vocab", "overlay_source", "orphan.foreign_share", "note")
    bad = [d for d in diffs if not d.startswith(allowed)]
    print("profile diffs vs syn_FR_b1/profile.json:", diffs[:10], "... unexpected:", bad)
    assert not bad, f"profile differs from FR_b1 beyond the orphan types: {bad}"
    print("FR_v2 orphan types:", {k: round(v, 4) for k, v in p2["orphan"]["types"].items()})
    VC.log_line(f"v2 overlay written (sibsub share {s:.4f}, vocab {len(vocab)} tokens); profile == FR_b1 except "
                f"orphan.types/sibsub_vocab", nums=f"types={ {k: round(v, 4) for k, v in new.items()} }", outs=VC.rel(out))
    return out


def _diff(a, b, path):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path + '.' if path else ''}{k} (one side only)")
            else:
                out += _diff(a[k], b[k], f"{path + '.' if path else ''}{k}")
    elif a != b:
        out.append(f"{path} {str(a)[:40]!r} != {str(b)[:40]!r}")
    return out


def smoke(n: int = 3000):
    import polars as pl
    from src.france import v2_common as VC
    from src.france import v2_feat as VF
    install()
    s1, _, n_orph, _, _ = VC.SP.universe_inputs_fr()
    frac = n / s1.height
    x = s1.sample(n=n, seed=3).sort("entity_id")
    prof = G.load_profile("France", overlay=str(VC.V2 / "overlay_FR_v2.json"))
    df, st = G.generate_universe(x, "France", prof, n_orphans={k: int(v * frac) for k, v in n_orph.items()},
                                 decoys_per_s1=0.0, seed=0, n_jobs=1)
    print("stats", st)
    sib = df.filter(pl.col("kind") == "sibsub")
    for r in sib.head(12).iter_rows(named=True):
        print("   sibsub", r["src"], "|", r["business_name"], "|", r["business_address"])
    print("-- FR_b1 kinds still present:", df["kind"].value_counts().sort("kind"))


def build(jobs: int = 8, seed: int = 0):
    from src.france import v2_common as VC
    install()
    VC.SP.stage_build("FR", TAG, seed=seed, n_jobs=jobs, profile_overlay=str(VC.V2 / "overlay_FR_v2.json"))


def measure():
    import polars as pl
    from src.france import v2_common as VC
    from src.france import v2_vocab as VV
    voc = json.loads((VC.V2 / "vocab_sub1.json").read_text(encoding="utf-8"))
    with VC.Run(f"v2 step 2 measure [{TAG}]: share of unrelated one-substitution pairs among same-address kept "
                f"candidates vs target; by record kind; sibsub orphans kept as candidates of their S1") as r:
        K = ["s1_id", "rec_id"]
        S = pl.read_parquet(VC.syn_dir(TAG) / "rows.parquet", columns=K + ["y", "hn", "street_eq", "x_nkey_eq"])
        meta = pl.read_parquet(VC.syn_dir(TAG) / "records_meta.parquet")
        ns = S.filter((pl.col("hn") == 1) & (pl.col("street_eq") == 1)).height
        XS = VV.sub1_table(S, TAG).join(meta.select(pl.col("entity_id").alias("rec_id"), "kind"), on="rec_id",
                                        how="left")
        res = VV.summary(XS, ns, S.height)
        res["by_kind"] = {f"{k}|{b}": int(c) for k, b, c in XS.group_by("kind", "band").len().sort("kind", "band")
                          .iter_rows()}
        res["unrelated_true_rate"] = float(XS.filter(pl.col("sim") < 50)["y"].mean())
        kinds = {k: int(c) for k, c in meta.group_by("kind").len().iter_rows()}
        res["records_by_kind"] = kinds
        n_sib = kinds.get("sibsub", 0)
        # sibsub orphans that appear as kept candidates of the S1 whose name/address they were built from: the
        # generator does not store the base S1 of an orphan; use "same house number + street" as the proxy
        sib_rows = S.join(meta.filter(pl.col("kind") == "sibsub").select(pl.col("entity_id").alias("rec_id")),
                          on="rec_id", how="semi")
        res["sibsub"] = dict(records=n_sib, kept_pairs=sib_rows.height,
                             kept_same_addr=sib_rows.filter((pl.col("hn") == 1) & (pl.col("street_eq") == 1)).height,
                             kept_same_addr_sub1_unrelated=int(XS.filter((pl.col("kind") == "sibsub") &
                                                                         (pl.col("sim") < 50)).height),
                             kept_same_addr_sub1_related=int(XS.filter((pl.col("kind") == "sibsub") &
                                                                       (pl.col("sim") >= 50)).height))
        res["target_share"] = voc["sizing"]["target_share"]
        res["achieved_share"] = res["unrelated_share_of_same_addr"]
        res["France_candidates"] = voc["France_candidates"]
        VC.res_set(["measure", TAG], res)
        (VC.V2 / f"measure_{TAG}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        r.nums.update(same_addr=ns, sub1=XS.height, sub1_unrelated=res["sub1_unrelated"],
                      achieved_share=round(res["achieved_share"], 4), target_share=round(res["target_share"], 4),
                      sibsub_records=n_sib, sibsub_kept_same_addr=res["sibsub"]["kept_same_addr"],
                      unrelated_true_rate=round(res["unrelated_true_rate"], 4))
        r.outs.append(VC.rel(VC.V2 / f"measure_{TAG}.json"))
        print(json.dumps(res, indent=1))


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--share", type=float, default=None)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.stage == "overlay":
        write_overlay(a.share)
    elif a.stage == "smoke":
        smoke()
    elif a.stage == "build":
        build(a.jobs, a.seed)
    elif a.stage == "measure":
        measure()
    else:
        raise SystemExit(f"unknown stage {a.stage}")


if __name__ == "__main__":
    main()
