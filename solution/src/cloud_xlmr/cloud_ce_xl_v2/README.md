# cloud_ce_xl_v2: xlm-roberta cross-encoder, v1 recipe, scored on the wider t01 candidate set (team HPC!!)

**What v2 is.** The same code and the same training recipe as `cloud_ce_xl` (v1: `FacebookAI/xlm-roberta-large`,
tag `xlmr`, 2-way cross-fitting A/B), with `data/` = **v1's 22,378,107 pairs unchanged + 3,944,684 extra candidate
pairs** of the t01 operating point (pruner `pp >= 0.01` instead of `0.03`; `eda_outputs/13_recall_t01.md`) that are
**scored only, never trained on** (column `extra = True`, `train_ok = False`). The two models are therefore the v1
models retrained from scratch (same rows, same held-out slice, same seeds; the weights differ only by GPU
non-determinism), and every pair the local t01 pipeline needs gets a score: 26,322,791 pairs in total, about
20.3M scored per account. Only `xlmr` is needed (`MODELS = "xlmr"`); e5 is still available but not used.

## QUICK START

1. **Upload** 2 files into one folder on each box: `cloud_ce_xl_v2.zip` (1.04 GB) and `RUN_ME.ipynb` (also inside the
   zip, at `cloud_ce_xl_v2/RUN_ME.ipynb`).
2. **Account 1** (1x H200 141 GB): open `RUN_ME.ipynb`, keep `GROUP = "A"`, `MODELS = "xlmr"`, `HOURS_LEFT = 4.5` in
   cell 0, run cells 0 to 6 in order. Cell 6 starts the run in the background (**about 1.6 h**: ~50 min training,
   ~40 min scoring of 20.3M pairs, plus setup and the check).
3. **Account 2** (1x H200 141 GB): the same, with `GROUP = "B"` in cell 0.
4. **Watch:** re-run cell 7 at any time. It shows the model, stage, % done, ETA and GPU use. The zip is written as
   soon as the model finishes scoring.
5. **Bring back** (cell 8 lists them with sha256, about 95 MB each): `results_xlmr_A.zip` from account 1 and
   `results_xlmr_B.zip` from account 2.
6. **Locally:** drop the 2 zips into `data_cache/cexl/t01/incoming/` and run `python -m src.v1.cexl_import_v2`
   (about 1 min). This writes `data_cache/cexl/t01/ce_extra_cexl_t01.parquet` (the `V12_EXTRA` file of the
   t01full_ce2x build, exact key set of `data_cache/t01/ce_extra_t01.parquet`), the test-extras file for the t01 test
   path and the France tables (section 3).
7. **Crash or restart:** re-run cells 0, 1 and 6. The run resumes (at most 10 min of training is lost).
   **Terminal instead of Jupyter:** `mkdir -p logs && nohup bash run_account.sh A >> logs/run_A.log 2>&1 &` (or `B`;
   detached, survives the terminal closing). Download the result zip only after your last re-run of cell 6 (a re-pack
   changes the sha256, not the contents).
8. **Account 3** (standby A100 40 GB, only if an H200 run fails). In cell 0 set `GROUP` = the failed group,
   `MODELS = "xlmr"` and `HOURS_LEFT = 9.5`. Cell 9 moves checkpoints over from the failed box. One job takes about
   3.5 h from zero on the A100.
9. **Time guard:** `HOURS_LEFT` in cell 0 (default 4.5) keeps the job inside the rented time. At the observed H200
   speed (1.6 h per account) it never binds.
10. **Notebook cells:**

| cell | what it does | re-run |
|---|---|---|
| 0 | parameters: `GROUP`, `MODELS = "xlmr"`, `HOURS_LEFT`, `WORK` (default: the notebook's folder) | yes |
| 1 | unzips `cloud_ce_xl_v2.zip` next to the notebook (Python `zipfile`), then checks the data sizes against the manifest | skips if already done |
| 2 | GPU and disk check: `nvidia-smi`, what torch sees, at least 60 GB free, RAM | yes |
| 3 | setup: pinned packages, keeps a working CUDA torch, prints the versions | yes (no-op) |
| 4 | model download with progress: xlm-roberta-large (2.2 GB) | yes (cached) |
| 5 | sanity check: data (incl. the extras), tokenizer, benchmark and **ETA** (`run_account.sh <G> --check-only`) | yes |
| 6 | **START** `run_account.sh <G> --models <M>` detached; log in `logs/run_<G>.log` | never starts twice; resumes |
| 7 | **monitor**: process alive?, model, stage, progress, ETA, last eval, GPU, last 25 log lines | any time |
| 8 | **results**: `results_xlmr_<G>.zip` with size, sha256, completeness and download links | yes |
| 9 | recovery: status of the job, hand over or restore a job for the standby A100 | yes |

---

## 1. What runs where

| account | GPU | command (what cell 6 runs) | returns |
|---|---|---|---|
| 1 | H200 141 GB, 24 vCPU | `bash run_account.sh A` (= `--models xlmr`) | `results_xlmr_A.zip` |
| 2 | H200 141 GB | `bash run_account.sh B` | `results_xlmr_B.zip` |
| 3 (standby) | A100 40 GB, 10 h credits | `bash run_account.sh <G> --models xlmr` | the missing zip |

**Model:** `xlmr` = `FacebookAI/xlm-roberta-large` (MIT, 560M parameters), fine-tuned as
`AutoModelForSequenceClassification(num_labels=1)` with the recipe of the local `ce` feature (`src/v1/ce_features.py`):

- input: the pair (S1 `name | address`, record `name | address`);
- max length 128, BCE loss, bf16;
- AdamW, learning rate 1e-5, 5% warmup then linear decay, 1 epoch, **effective batch 128**;
- best checkpoint chosen on held-out log-loss over 3% of the training queries.

`e5` (`intfloat/multilingual-e5-large`) still runs with `--models xlmr,e5` but is not needed: locally the e5 feature
(`ce5`) was below the gate in v1.

**`run_account.sh <A|B> [--models xlmr]`** runs these steps:

1. **setup check:** python, GPU, disk and presets;
2. for the model:
   1. `ce_train.py check`: data vs manifest (incl. the extras and that none of them is a training row), pair encoding
      equals the tokenizer, a 20-step training benchmark and a scoring benchmark, **ETA**; saved in
      `runs/<tag>/check.json` and reused;
   2. `plan`: ETA and time-guard decision;
   3. `train`: resumable; the training frame is `train_ok & group` (extras excluded, asserted);
   4. `score` of all 4 splits (oof, val, test, synval; the extras are inside them): resumable in 1M-pair parts;
   5. `pack` → `results_xlmr_<G>.zip`, **written right away**.
3. **final line:** `BRING BACK: <zip>`.

Every step can be rerun: a finished model is skipped, and training resumes from `ckpt/last.pt`, written every
10 minutes. A lock file stops two runs of the same group at once.

**GPU presets** (picked by GPU memory; `TRAIN_ARGS`, `SCORE_ARGS` and `CHECK_ARGS` placed after them win):

| GPU memory | train | scoring batch | notes |
|---|---|---|---|
| ≥ 100 GB (H200) | `--batch 128 --grad-accum 1`, eval batch 1024 | 2048 | bf16 |
| ≥ 70 GB (H100, A100-80) | `--batch 128`, eval 512 | 1024 | |
| ≥ 30 GB (A100-40, L40S) | `--batch 64 --grad-accum 2`, eval 256 | 512 | same steps as 128 × 1 |
| < 30 GB | `--batch 32 --grad-accum 4` | 256 | use `--models xlmr-base` |

The effective batch stays 128 everywhere (the learning rate was set for it); gradient accumulation builds each
optimizer step's batch first and splits it into micro-batches, so a checkpoint from an H200 resumes on the A100.

**Time guard (`HOURS_LEFT`, default 4.5; `0` turns it off).** The account's clock starts at the first
`run_account.sh` start (`logs/account_start_<G>.txt`); all work must end `RESERVE_MIN` (15) minutes before
`start + HOURS_LEFT`. If training would not leave time to score, the schedule is compressed (`--max-steps`, full LR
decay) and `--deadline` stops training at the latest safe moment (best checkpoint kept). With one model of 1.6 h and
4.5 h of credit it binds only below about 40% of the planned speed.

## 2. Runtime (from the v1 run on the H200, Sat 26 Sep)

**Work per (model, group) job** (`data/manifest.json`, `work_per_group`):

| step | group A | group B | made up of |
|---|---|---|---|
| train rows | 5,282,047 | 5,283,511 | **= v1** (US/India t03 pairs + synthetic France + pseudo-labelled test France of the group); 3% of the queries held out |
| scoring | **20,268,026** | **20,274,499** | oof 6,048,292 / 6,054,765 (v1 5.16M + the other group's train extras 884,930 / 892,139) + val 2,459,929 (2,016,699 + 443,230 extras) + test 11,199,064 (9,474,679 + 1,724,385 extras) + synval 560,741 |
| of which extras | 3,052,545 | 3,059,754 | |

**Observed v1 rates on the H200** (`data_cache/cexl/runs/xlmr`): training 2,028 pairs/s (model A) / 2,066 (B),
wall 48 min per model including 10 evals; scoring 8,900–10,000 pairs/s (test / oof splits, batch 2048).

| step | v2 time per account |
|---|---|
| setup, package install, model download, check | ~15 min |
| training (as v1: 5.12M pairs at ~2,000 pairs/s + evals + prep) | **~50 min** |
| scoring 20.3M pairs at ~9,000 pairs/s + 3 min prep | **~40 min** (v1: 17.2M, 32 min) |
| pack + download (~95 MB) | ~2 min |
| **total** | **≈ 1.6–1.8 h** of the 4.5 h |

On the standby A100 40 GB (about 900 train / 3,600 score pairs/s): training ~1.8 h + scoring ~1.6 h ≈ 3.5 h per job.

**GPU memory:** 18.6 GB peak allocated in training (v1 check), so any 40 GB GPU fits the same effective batch.
**Disk:** model cache 2.2 GB; while training `ckpt/last.pt` 6.7 GB + its temporary copy + `best/` 2.2 GB (about
16 GB peak, `ckpt/` deleted when done); scores ~0.12 GB; packages ~5 GB. At least **60 GB free** is comfortable
(cell 2 checks it). **RAM:** about 10–15 GB per process.

## 3. What to bring back, and where it goes locally

`results_xlmr_<G>.zip` (about 95 MB) holds:

```
xlmr/scores/scores_<G>_{oof,val,test,synval}.parquet   pair_id, logit   (20.3M rows per zip, extras included)
xlmr/scores/metrics_<G>_*.json                         AUC per split / source (labels + pseudo labels)
xlmr/model_<G>/train_stats.json, train_log.jsonl, run_meta.json, best/best.json, DONE
xlmr/check.json, xlmr/logs/*.log, xlmr/results_<G>.json   (complete flag, data version 2, data built, train summary)
```

The model weights are not included. `python ce_train.py pack --model xlmr --group A --with-weights` adds them
(+2.24 GB per group); bring them back too if a later pair set may need scoring without another rental.

**Locally** (project root): put both zips into `data_cache/cexl/t01/incoming/`, then run:

```bash
python -m src.v1.cexl_import_v2      # [--root data_cache/cexl/t01] [--pairs cloud_ce_xl_v2/data] [--allow-partial]
```

The import checks each zip (complete, built from the same `cloud_ce_xl_v2/data`), extracts it to
`data_cache/cexl/t01/runs/xlmr/`, applies the v1 score-assignment rules (`src/v1/cexl_import.add_model`, reused)
and writes, in `data_cache/cexl/t01/`:

| file | rows | content |
|---|---|---|
| `ce_extra_cexl_t01.parquet` | 21,778,212 | `s1_id, rec_id, cexl, cexl_gap_q` for **exactly** the key set of `data_cache/t01/ce_extra_t01.parquet` (v1's 19,557,913 t03 pairs incl. test France + 1,777,069 train extras + 443,230 val extras; test rows at t03), gap over that set. The `V12_EXTRA` file of the t01full_ce2x build: `--extra data_cache/t01/ce_extra_t01.parquet,data_cache/cexl/t01/ce_extra_cexl_t01.parquet`. Same schema as the weights-scorer output. |
| `ce_extra_cexl_t01_testx.parquet` | 1,724,385 | the test extras (US 484,522, India 1,022,832, France 217,031), gap over the t01 **test** set (t03 test pairs + extras): for the test path at thr 0.01 |
| `ce_extra_cexl_t01all.parquet` | 23,502,597 | every t01 pair (the two above), gap over the full t01 set |
| `ce_extra_cexl_v2_t03.parquet` | 19,557,913 | v1's keys with the v2 models' scores, gap over the t03 set (drop-in for `data_cache/cexl/ce_extra_cexl.parquet`; the results json compares v2 with v1: correlation, val AUC) |
| `france_cexl.parquet`, `cexl_syn_FR_v2.parquet`, `cexl_syn_FR_b1.parquet`, `cexl_test_France.parquet` | 4,304,889 (France table); 1,484,695 test France | the v1 France tables (t03 France pairs, formats of `cexl_import.py`) from the v2 models |
| `france_cexl_test_extras.parquet` | 217,031 | the France test extras: `source, s1_id, rec_id, fold, group, y, y_pseudo, cexl_A, cexl_B, cexl, cexl_gap_q` over the t01 France test set |
| `cexl_test_France_t01.parquet` | 1,701,726 | all t01 France test pairs (t03 + extras): `s1_id, rec_id, cexl, cexl_gap_q` over the t01 set |
| `cexl_import_v2_results.json`, `cexl_import_v2.log` | | coverage per split / country / extra, AUC of cexl vs ce2 on the same rows, v2-vs-v1 on the t03 keys, training summaries |

Score assignment (the v1 rules, `src/v1/cexl_import.py`):

| rows | score used |
|---|---|
| training rows, t03 pairs **and train extras** | the other group's model (out of fold: fold 1-2 rows by model B, 3-4 by A) |
| val (t03 pairs and val extras), test US/India (t03 and extras) | mean of A and B |
| synthetic France folds 1-4 / fold 0 | the other group's model / mean of A and B |
| test France, t03 pairs and extras: S1 in group A / B / fold 0 | model B / model A / mean of A and B |

`cexl_gap_q` = max `cexl` among the query's pairs **in that file** − `cexl`, so a test query's gap differs between the
t03-test and the t01-test files exactly where an extra is the query's maximum.

## 4. Data and the cross-fitting protocol

`data/` (1.04 GB, sha256 values in `manifest.json`; `tools/build_data.py` shows how it was built from
`cloud_ce_xl/data` + `data_cache/t01/extra_pairs_{train,val,test}.parquet`):

- `texts.parquet`: `text_id → text`; 24,643,698 unique `name | address` strings = v1's 23,781,596 (ids unchanged)
  + 862,102 new texts of records that only the extras use (ids continue after 23,781,595; deduplicated across the
  train and test namespaces; wherever an entity already appears in a v1 pair its id is v1's, checked for 2.27M
  entities, 0 mismatches).
- `pairs_{train,val,test,syn}.parquet`: v1's columns `pair_id, s1_id, rec_id, a_text_id, b_text_id, qid, y, y_pseudo,
  train_ok, group, fold, split, source, country` + **`extra`** (Boolean). The v1 rows come first, unchanged (verified
  file by file), then the extras with `pair_id` 22,378,107 … 26,322,790 (order: train, val, test).

| file | rows | v1 rows | extras |
|---|---|---|---|
| `pairs_train.parquet` | 9,843,604 | 8,066,535 | 1,777,069 (fold 1: 447,334, 2: 444,805, 3: 443,677, 4: 441,253; group A 892,139, B 884,930; 30,954 positive = 1.74%) |
| `pairs_val.parquet` | 2,459,929 | 2,016,699 | 443,230 (7,783 positive) |
| `pairs_test.parquet` | 11,199,064 | 9,474,679 | 1,724,385 (US 484,522, India 1,022,832, France 217,031: group A 87,416, B 86,822, fold 0 42,793) |
| `pairs_syn.parquet` | 2,820,194 | 2,820,194 | 0 |

**Extras are score-only:** `train_ok = False` for every extra (asserted at build time, in `check` and in `train`);
`train_frame()` also filters `~extra`. Every extra S1 already has v1 pairs (the pruner's top-1 rule keeps every query
at t03), so `qid`, `fold`, `country` and `group` are those of v1 and no new query exists; `queries` = 3,939,365 as v1.
The train extras carry the v1 group of their fold, which is what routes them into the other group's `oof` split
(`split_filter("oof", G)` = `split in (train, syn) & group == other(G)`, unchanged).

**Groups** (as v1): A = US/India training queries of folds 1-2 and France S1 of synthetic folds 1-2; B = folds 3-4;
`-` = val fold 0, synthetic fold 0, test US/India (never trained on). Training rows (`train_ok`) per group are v1's:
all US/India kept t03 pairs of the group's queries, syn_FR_v2 folds 1-4, syn_FR_b1 folds 1-4 not duplicating a v2
pair, pseudo-labelled real test-France pairs (B1 p ≥ 0.98 and in B1's prediction → 1, p ≤ 0.02 → 0) of fold 1-4 S1;
668 label-conflict pairs dropped. Pseudo counts: 631,471 positive / 387,246 negative trained (rate 0.620).

**Each model scores:** `oof` = the other group's training, synthetic and **train-extra** rows; `val` = fold 0 incl.
the val extras; `test` = all test pairs incl. the test extras; `synval` = synthetic fold 0.

## 5. Manual commands

```bash
python tools/setup_env.py                                  # packages (keeps a working CUDA torch)
bash setup.sh xlmr                                         # the same + model download
bash run_account.sh A --check-only                         # checks + ETA
mkdir -p logs && nohup bash run_account.sh A >> logs/run_A.log 2>&1 &   # the full account run, detached
python ce_train.py check --model xlmr --batch 128 --infer-batch 2048   # one model's check / benchmark
python ce_train.py train --model xlmr --group A --batch 128          # resumable
python ce_train.py score --model xlmr --group A --splits all --infer-batch 2048
python ce_train.py pack  --model xlmr --group A [--with-weights]     # -> results_xlmr_A.zip
MODEL=xlmr DEVICE=cuda bash tools/smoke.sh                 # 2-minute end-to-end test on tiny subsets
python tools/make_notebook.py                              # rebuilds RUN_ME.ipynb
python tools/build_data.py                                 # (locally, from the project root) rebuilds data/ from v1 + t01
```

## 6. Tested locally (Sun 27 Sep, CPU, `paraphrase-multilingual-MiniLM-L12-v2`, the XLM-R tokenizer)

- **Data:** built in 40 s (`tools/build_data.py`); independently re-verified: v1 rows identical in all 4 pair files
  and in `texts.parquet`, extras' keys equal `data_cache/t01/extra_pairs_*`, labels / folds / countries / France
  groups agree, the `train_ok & group` frames of both groups are identical to v1's, 3 × 3,000 sampled extras' texts
  re-derived from `data_cache` match, manifest sha256 OK.
- **`tools/smoke.sh`** (check → train A stopped at step 20 and resumed with another micro-batch split → train B →
  score A (test in 2 shards) / B, 1,000 pairs per split → plan → pack): passed on the v2 data; `check` reports the
  extras and 0 of them marked `train_ok`; the hash subsets scored by both groups contain extras of every split.
- **Import** `python -m src.v1.cexl_import_v2 --allow-partial` on the smoke zips (into a scratch root): every output
  file written with the production names; the t01 file's keys are a subset of `ce_extra_t01.parquet`; the
  assignment rule is v1's code.
- `xlm-roberta-large` was **not** run locally. Cell 5 (`check`: tokenizer equality and a 20-step benchmark) is its
  first real test, on the box, before the long run starts, exactly as in v1 (which then ran as planned).
