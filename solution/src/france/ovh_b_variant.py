"""France overhaul B: France-only submission variants on base B0 via src/france/make_variant.py.

make_variant is imported and called in-process with its log re-pointed to B's log (b_retrain.log), so the 06c log of
the FC agent is not modified.  Every non-France row stays byte-identical to B0; France rows come from the given score
file with the two-tau policy + one-owner; the France matches are checked to be a subset of output_v11/candidate_pairs.tsv
(the France candidate set of every B score file is the v1.1 kept set) and the official validator runs.

  python -m src.france.ovh_b_variant --name <variant> --scores <parquet> --tau1 t1 --tau2 t2 [--label text]
Output: data_cache/fr/ovh/sub/<variant>/ (matching_results.tsv, manifest.json, validator.out).
"""
from __future__ import annotations

from src.france import ovh_b_common as BC  # noqa: I001

import argparse  # noqa: E402

from src.france import make_variant as MV  # noqa: E402

MV.LOG = BC.LOG
BASE = BC.SP.ROOT / "data_cache" / "fr" / "sub" / "B0" / "matching_results.tsv"
CANDS = BC.SP.ROOT / "output_v11" / "candidate_pairs.tsv"
SUB = BC.OVH / "sub"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--tau1", type=float, required=True)
    ap.add_argument("--tau2", type=float, required=True)
    ap.add_argument("--label", default="")
    a = ap.parse_args(argv)
    out = SUB / a.name
    rc = MV.main(["--base", str(BASE), "--out-dir", str(out), "--scores", a.scores, "--score-col", "p",
                  "--tau1", str(a.tau1), "--tau2", str(a.tau2), "--one-owner", "--candidates", str(CANDS),
                  "--label", a.label or f"France overhaul B variant {a.name}"])
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
