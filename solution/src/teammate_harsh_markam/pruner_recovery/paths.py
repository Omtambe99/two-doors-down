"""All locations, relative to this package folder (works on any machine / OS)."""
import os  # package-relative paths (teammate machine paths rewritten; see src/teammate_harsh_markam/README.md)
_TM_ROOT = os.environ.get("TEAMMATE_ROOT", "work/teammate")   # was C:/Users/<teammate>/Desktop/amznml
_TM_P2 = os.environ.get("TEAMMATE_P2", "work/teammate/p2")     # was D:/AMZN_ML/data_cache/p2
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OP = DATA / "op_t03full_ce"                              # teammate's best US/India matcher: val + test scores
SPLIT = DATA / "val_split_s1_ids.parquet"                # folds / val halves (sub) / universes of every train S1
GT = DATA / "train_gt_pairs.parquet"                     # ground-truth (s1_id, rec_id) pairs
RESULTS_JSON = DATA / "08_full_v11res.json"              # teammate's eval results (their taus)
BASE_FILE = DATA / "base_0984_matching_results.tsv"      # 14_FC_B1 = LB 0.984391 (current best)
CAND_FILE = DATA / "candidate_pairs.tsv"                 # output_v11 candidate set (every submission must stay inside)
S1_COUNTRY = DATA / "s1_country.parquet"                 # test S1 entity_id -> country
ABBR = DATA / "france_readd_abbreviations.tsv"           # 1,068 France pairs b1 wrongly removed (Cie/Compagnie, ...)
TRAIN_PAIRS = DATA / "train_pairs.parquet"               # 8.07M kept training pairs (s1_id, rec_id, y, fold)
VALIDATOR = DATA / "validator" / "validate_submission.py"
TEST_DIR = DATA / "test"                                 # official test_source1.tsv (what the validator needs)
TEAM_SRC = ROOT / "teammate_src"                         # their src/ (make_variant.two_tau / one_owner)
INCOMING = ROOT / "xl_incoming"                          # put the teammate's results_<model>_<group>.zip files here
P2_NORM = Path(_TM_P2 + "")                  # P2 normalised text (norm_{train,test}_s{1,2,3}.parquet, p2/norm.py)
WORK = ROOT / "work"
CE_DIR = WORK / "ce_score"                               # imported cross-encoder scores (<tag>_val / <tag>_test)
SUBS = WORK / "subs"                                     # built submissions

for d in (WORK, CE_DIR, SUBS, INCOMING):
    d.mkdir(parents=True, exist_ok=True)
if str(TEAM_SRC) not in sys.path:
    sys.path.insert(0, str(TEAM_SRC))
