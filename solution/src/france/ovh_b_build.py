"""France overhaul B, step 1: synthetic France universe from the 259,452 TEST France S1 (label-free use of test S1).

    python -m src.france.ovh_b_build smoke            # 2,000 France S1, single process: print clusters + stats
    python -m src.france.ovh_b_build build --tag FR_b1 [--seed 0] [--jobs 8] [--overlay json]
    python -m src.france.ovh_b_build overlay_b2       # writes data_cache/fr/ovh/b/overlay_FR_b2.json
    ablation FR_b2 = same, --overlay data_cache/fr/ovh/b/overlay_FR_b2.json (A-noise overlay + no same-address
    orphan decoys: coloc / variant / vrepl shares moved to 'free')

`build` = ovh_synth_pipe.stage_build("FR", tag): generator with the France profile (ovh_synth.load_profile("France"):
US name/address model + France operations + the A-noise France overlay data_cache/fr/ovh/fr_noise_rates.json) ->
src/normalize -> normx -> DEFAULT_CONFIG blocking -> blocking-time context -> REAL v1.1 pruner (t03) -> v1 pair
features of the kept pairs -> real v1.1 scores (mirror).  Folds: hash(s1_id, seed 7) % 5; fold 0 = synthetic-France-
val (20 %), folds 1-4 = synthetic-France-train (80 %).  Work dir data_cache/fr/ovh/syn_<tag>/.
"""
from __future__ import annotations

from src.france import ovh_b_common as BC  # noqa: I001  (re-points the A-synth log/results first)

import argparse  # noqa: E402
import sys  # noqa: E402

import polars as pl  # noqa: E402


def smoke(n: int = 2000):
    from src.france import ovh_synth as G
    s1, _, n_orph, _, _ = BC.SP.universe_inputs_fr()
    frac = n / s1.height
    x = s1.sample(n=n, seed=3).sort("entity_id")
    prof = G.load_profile("France")
    df, st = G.generate_universe(x, "France", prof, n_orphans={k: int(v * frac) for k, v in n_orph.items()},
                                 decoys_per_s1=0.0, seed=0, n_jobs=1)
    print("stats", st, "orphans full-size", n_orph)
    print("profile overlay:", prof.get("overlay_source"), "orphan types:", prof["orphan"]["types"])
    for e in x.head(8).iter_rows(named=True):
        print("S1 |", e["business_name"], "|", e["business_address"])
        for r in df.filter(pl.col("owner_s1") == e["entity_id"]).iter_rows(named=True):
            print("    ", r["src"], "|", r["business_name"], "|", r["business_address"])
    for k in df["kind"].unique().to_list():
        if k == "match":
            continue
        print("--", k)
        for r in df.filter(pl.col("kind") == k).head(5).iter_rows(named=True):
            print("    ", r["src"], "|", r["business_name"], "|", r["business_address"])


def write_overlay_b2(path: str = "data_cache/fr/ovh/b/overlay_FR_b2.json"):
    """Ablation profile: the default France profile's A-noise overlay + orphan types WITHOUT the same-address decoys
    (coloc / variant / vrepl shares moved to 'free'); every MATCH-role noise rate is unchanged."""
    import json
    from src.france import ovh_synth as G
    ov = G.overlay_from_fr_noise(json.loads(G.FR_RATES.read_text(encoding="utf-8")))
    types = dict(G.load_profile("France")["orphan"]["types"])
    moved = types["coloc"] + types["variant"] + types["vrepl"]
    ov["orphan"] = {"types": dict(types, coloc=0.0, variant=0.0, vrepl=0.0, free=types["free"] + moved)}
    ov["note"] = ("B ablation FR_b2: A-noise France overlay + orphan types without same-address decoys "
                  "(coloc/variant/vrepl -> free)")
    out = BC.SP.ROOT / path
    out.write_text(json.dumps({"synth_profile_overlay": ov}, indent=1, ensure_ascii=False), encoding="utf-8")
    p2 = G.load_profile("France", overlay=str(out))
    print("FR_b2 orphan types:", p2["orphan"]["types"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--tag", default="FR_b1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--overlay", default=None, help="profile overlay JSON (replaces the default A-noise overlay; "
                    "must contain it, e.g. data_cache/fr/ovh/b/overlay_FR_b2.json)")
    a = ap.parse_args(argv)
    if a.stage == "smoke":
        smoke()
    elif a.stage == "overlay_b2":
        write_overlay_b2()
    elif a.stage == "build":
        BC.SP.stage_build("FR", a.tag, seed=a.seed, n_jobs=a.jobs, profile_overlay=a.overlay)
    else:
        sys.exit(f"unknown stage {a.stage}")


if __name__ == "__main__":
    main()
