# cloud_ce_xl: two cross-encoders on two rented H200s (team HPC!!)

## QUICK START

1. **Upload** 2 files into one folder on each box: `cloud_ce_xl.zip` (0.94 GB) and `RUN_ME.ipynb` (also inside the zip, at `cloud_ce_xl/RUN_ME.ipynb`).
2. **Account 1** (1x H200 141 GB): open `RUN_ME.ipynb`, keep `GROUP = "A"` in cell 0, run cells 0 to 6 in order. Cell 6 starts xlmr and then e5 in the background (about 3 h).
3. **Account 2** (1x H200 141 GB): the same, with `GROUP = "B"` in cell 0.
4. **Watch:** re-run cell 7 at any time. It shows the model, stage, % done, ETA and GPU use. Each model's zip is written as soon as that model finishes.
5. **Bring back** (cell 8 lists them with sha256, about 80 MB each): `results_xlmr_A.zip` and `results_e5_A.zip` from account 1, `results_xlmr_B.zip` and `results_e5_B.zip` from account 2.
6. **Locally:** drop the 4 zips into `data_cache/cexl/incoming/` and run `python -m src.v1.cexl_import`. This writes `data_cache/cexl/ce_extra_cexl_ce5.parquet` (for `V12_EXTRA`) and the France tables.
7. **Crash or restart:** re-run cells 0, 1 and 6. The run resumes (at most 10 min of training is lost). **Terminal instead of Jupyter:** `mkdir -p logs && nohup bash run_account.sh A >> logs/run_A.log 2>&1 &` (or `B`; detached, survives the terminal closing). Download result zips only after your last re-run of cell 6 (a re-pack changes the sha256, not the contents).
8. **Account 3** (standby A100 40 GB, only if an H200 run fails). In cell 0 set `GROUP` = the failed group, `MODELS` = the failed model and `HOURS_LEFT = 9.5`. Cell 9 moves checkpoints over from the failed box. One job takes about 3.4 h.
9. **Time guard:** `HOURS_LEFT` in cell 0 (default 4.5) keeps both models inside the 5 h. At the planned speed it never binds.
10. **Notebook cells:**

| cell | what it does | re-run |
|---|---|---|
| 0 | parameters: `GROUP`, `MODELS = "xlmr,e5"`, `HOURS_LEFT`, `WORK` (default: the notebook's folder) | yes |
| 1 | unzips `cloud_ce_xl.zip` next to the notebook (Python `zipfile`), then checks the data sizes | skips if already done |
| 2 | GPU and disk check: `nvidia-smi`, what torch sees, at least 60 GB free, RAM | yes |
| 3 | setup: pinned packages, keeps a working CUDA torch, prints the versions | yes (no-op) |
| 4 | model download with progress: xlm-roberta-large, multilingual-e5-large (optional) | yes (cached) |
| 5 | sanity check: data, tokenizer, benchmark and **ETA** (`run_account.sh <G> --check-only`) | yes |
| 6 | **START** `run_account.sh <G> --models <M>` detached; log in `logs/run_<G>.log` | never starts twice; resumes |
| 7 | **monitor**: process alive?, model, stage, progress, ETA, last eval, GPU, last 25 log lines | any time |
| 8 | **results**: `results_*.zip` with size, sha256, completeness and download links | yes |
| 9 | recovery: status of each job, hand over or restore a job for the standby A100 | yes |

---

## 1. What runs where

| account | GPU | command (what cell 6 runs) | returns |
|---|---|---|---|
| 1 | H200 141 GB, 24 vCPU | `bash run_account.sh A --models xlmr,e5` | `results_xlmr_A.zip`, `results_e5_A.zip` |
| 2 | H200 141 GB | `bash run_account.sh B --models xlmr,e5` | `results_xlmr_B.zip`, `results_e5_B.zip` |
| 3 (standby) | A100 40 GB, 10 h credits | `bash run_account.sh <G> --models <failed model>` | the missing zip |

**Models:**

- `xlmr` = `FacebookAI/xlm-roberta-large` (MIT, 560M parameters).
- `e5` = `intfloat/multilingual-e5-large` (MIT). It has the same XLM-R-large architecture and tokenizer, with retrieval-tuned weights, so the two models are diverse for the ensemble.

Both are fine-tuned as `AutoModelForSequenceClassification(num_labels=1)` with the recipe of the local `ce` feature (`src/v1/ce_features.py`):

- input: the pair (S1 `name | address`, record `name | address`);
- max length 128, BCE loss, bf16;
- AdamW, learning rate 1e-5, 5% warmup then linear decay, 1 epoch, **effective batch 128**;
- best checkpoint chosen on held-out log-loss over 3% of the training queries.

Every output path carries the model tag, so the two models never collide: `runs/<tag>/model_<G>/`,
`runs/<tag>/scores/`, `logs/<tag>_<G>_*.log`, `results_<tag>_<G>.zip`.

**`run_account.sh <A|B> [--models xlmr,e5]`** runs these steps:

1. **setup check:** python, GPU, disk and presets;
2. then, for each model in order:
   1. `ce_train.py check`: data vs manifest, pair encoding equals the tokenizer, a 20-step training benchmark and a scoring benchmark, **ETA**; the result is saved in `runs/<tag>/check.json` and reused;
   2. `plan`: ETA and time-guard decision;
   3. `train`: resumable;
   4. `score` of all 4 splits: resumable in 1M-pair parts;
   5. `pack` → `results_<tag>_<G>.zip`, **written right away**.
3. **final line:** `BRING BACK: <zip> <zip>`.

Every step can be rerun: a finished model is skipped, and training resumes from `ckpt/last.pt`, written every
10 minutes. A lock file stops two runs of the same group at once.

**GPU presets** (picked by GPU memory; `TRAIN_ARGS`, `SCORE_ARGS` and `CHECK_ARGS` placed after them win):

| GPU memory | train | scoring batch | notes |
|---|---|---|---|
| ≥ 100 GB (H200) | `--batch 128 --grad-accum 1`, eval batch 1024 | 2048 | bf16 |
| ≥ 70 GB (H100, A100-80) | `--batch 128`, eval 512 | 1024 | |
| ≥ 30 GB (A100-40, L40S) | `--batch 64 --grad-accum 2`, eval 256 | 512 | same steps as 128 × 1 |
| < 30 GB | `--batch 32 --grad-accum 4` | 256 | use `--models xlmr-base` |

**Why the effective batch stays 128 on the H200.** The learning rate (1e-5) and schedule were set for 128, and a
larger batch would need a learning-rate retune that we cannot test before the paid run. The H200's 141 GB goes to
large scoring batches (2048), which make up half of the GPU time.

Gradient accumulation builds each optimizer step's batch first and then splits it into micro-batches. So
`--batch 64 --grad-accum 2` trains on exactly the same steps as `--batch 128`, and a checkpoint from an H200 resumes
on the A100 40 GB. Tested: a run interrupted and resumed with a different micro-batch split matches an uninterrupted one to within 5e-4 in held-out log-loss;
with the same micro-batch it is identical.

**Time guard (`HOURS_LEFT`, default 4.5; `0` turns it off).**

- The account's clock starts at the first `run_account.sh` start (`logs/account_start_<G>.txt`).
- All work must end `RESERVE_MIN` (15) minutes before `start + HOURS_LEFT`.
- Each remaining model gets an equal share of the time left.
- If a model's training would not leave time to score it:
  - the schedule is compressed with `--max-steps` (fewer steps, full learning-rate decay);
  - `--deadline` stops training at the latest safe moment and keeps the best checkpoint.
- If not all models fit, the earlier model gets the time and the later one is skipped.

Simulated with H200-plan rates:

| speed vs plan | effect |
|---|---|
| 100% | not binding |
| 50% | xlmr compressed to 39% of an epoch |
| 25% | xlmr alone, 48% of an epoch |

## 2. Runtime (arithmetic)

**Work per (model, group) job** (from `data/manifest.json`, group A; B within 0.1%):

| step | pairs | made up of |
|---|---|---|
| train | 5.12M | group A rows 5,282,047 (US/India 4,034,932 + syn_FR_v2 569,407 + syn_FR_b1 169,505 + pseudo-labelled test France 508,203) minus the 3% held-out queries |
| held-out evals | 1.74M | 11 evals × 3% of the rows |
| scoring | 17.2M | oof 5,163,362 + val 2,016,699 + test 9,474,679 + synval 560,741 |

**FLOPs:** the large models have 24 layers × (4·1024² + 2·1024·4096) = 302M matmul parameters. The mean pair length
is 56 tokens.

- Training: 6 × 302M × 56 ≈ 101 GFLOP per pair, about 105 with attention and the head.
- Scoring: 2 × 302M × 56 ≈ 35 GFLOP per pair.

**Utilization (MFU):** this pipeline with MiniLM on the local RTX 4070 reached 22% MFU in training and 37% in
scoring. The plan assumes 25% / 30% of the dense bf16 peak on H100/H200-class GPUs and 30% / 40% on the A100.

| GPU (bf16 dense peak) | train pairs/s | score pairs/s | train (+ evals + 5 min prep) | score (+ 3 min) | per job |
|---|---|---|---|---|---|
| **H200** (989 TFLOPS, same compute as H100 SXM) | 989e12·0.25/105e9 ≈ **2,350** | 989e12·0.30/35e9 ≈ **8,480** | 5.12M/2,350 = 36 min + 3.4 + 5 = **45 min** | 17.2M/8,480 = 34 + 3 = **37 min** | **≈ 85 min** incl. check |
| A100 40 GB (312 TFLOPS) | 312e12·0.30/105e9 ≈ 890 | 312e12·0.40/35e9 ≈ 3,570 | 96 + 8 + 5 = 109 min | 80 + 3 = 83 min | ≈ 3.2 h (≈ 3.4 h with 64 × 2 micro-batches) |

**Per H200 account:**

- setup and model downloads: about 15 min;
- xlmr: 85 min;
- e5: 85 min.

Total: **≈ 3.1 h of the 5 h**. The 1.9 h buffer means the time guard binds only if the real speed is below about
~70% of the plan (earlier if the clock has already run for a while). Cell 5 (`check`) measures the real speed on the box and prints the ETA before you start.

The **standby A100** (10 h) fits one job, or two back to back (6.8 h).

**GPU memory** (large model, micro-batch 128):

- about 9 GB for weights, gradients and AdamW state;
- up to about 15 GB for activations on the longest batches.

That is about 25 GB, so the 40 GB A100 would also fit 128. The 64 × 2 preset there is a safety margin.

**Disk:**

- model cache: 2.24 GB per model;
- while one model trains: `ckpt/last.pt` 6.7 GB + its temporary copy + `best/` 2.24 GB, about 16 GB peak. `ckpt/` is deleted when the model is done;
- scores: 0.1 GB per model;
- packages: about 5 GB.

At least **60 GB free** is comfortable, and cell 2 checks it.

**RAM:** about 10-15 GB per process.

## 3. What to bring back, and where it goes locally

`results_<tag>_<G>.zip` (about 80 MB) holds:

```
<tag>/scores/scores_<G>_{oof,val,test,synval}.parquet   pair_id, logit   (17.2M rows per zip)
<tag>/scores/metrics_<G>_*.json                         AUC per split / source (labels + pseudo labels)
<tag>/model_<G>/train_stats.json, train_log.jsonl, run_meta.json, best/best.json, DONE
<tag>/check.json, <tag>/logs/*.log, <tag>/results_<G>.json   (complete flag, data version, train summary)
```

The model weights are not included. `python ce_train.py pack --model xlmr --group A --with-weights` adds them
(+2.24 GB), which is only needed if the final submission should ship a fine-tuned cross-encoder.

**Locally** (project root): put all zips into `data_cache/cexl/incoming/`, then run:

```bash
python -m src.v1.cexl_import        # [--root data_cache/cexl] [--tags xlmr,e5] [--allow-partial]
```

The import:

- checks each zip: it must be complete and built from the same `cloud_ce_xl/data`;
- extracts it to `data_cache/cexl/runs/<tag>/`;
- imports each model whose A **and** B zips are present.

**Feature names:** `xlmr` → `cexl`, `e5` → `ce5`. Outputs:

| file | content |
|---|---|
| `ce_extra_cexl.parquet`, `ce_extra_ce5.parquet` | `s1_id, rec_id, <col>, <col>_gap_q` for exactly the 19,557,913 pairs of `data_cache/ce/ce_extra_full.parquet` |
| `ce_extra_cexl_ce5.parquet` | both models in one file, for the V12_EXTRA hook: `python -m src.baseline_v12full --variant cexl --extra data_cache/ce/ce_extra_full.parquet,data_cache/cexl/ce_extra_cexl_ce5.parquet ...` |
| `france_cexl.parquet`, `france_ce5.parquet` | all France pairs (syn_FR_v2, syn_FR_b1, test France): `source, s1_id, rec_id, fold, group, y, y_pseudo, <col>_A, <col>_B, <col>, <col>_gap_q` |
| `france_cexl_ce5.parquet` | both models' `<col>, <col>_gap_q` on the France keys |
| `<col>_syn_FR_v2/_syn_FR_b1/_test_France.parquet` | `s1_id, rec_id, <col>, <col>_gap_q` (format of `data_cache/fr/v3/ce_syn_*.parquet`) |
| `cexl_import_results.json`, `cexl_import.log` | coverage, training summary, AUC of each model vs the existing `ce` on the same rows |

Tested at full size with fake scores: 42 s, 12.2 GB peak RAM.

## 4. Data and the cross-fitting protocol

Both universes (`syn_FR_v2`, `syn_FR_b1`) use the same 259,452 real test-France S1, with the same strings and the
same fold per S1. So each France S1 gets one group for all France sources.

**Groups:**

| group | US/India training queries | France S1 (synthetic fold) |
|---|---|---|
| A | folds 1-2 | 1-2 |
| B | folds 3-4 | 3-4 |
| `-` (never trained on) | val fold 0 | 0 (the synthetic val) |

**Training rows (`train_ok`)**, per group:

- all US/India kept pairs of that group's queries;
- syn_FR_v2 folds 1-4;
- syn_FR_b1 folds 1-4 when the (S1 text, record text) pair is not already a syn_FR_v2 pair (b1 repeats 69% of v2);
- pseudo-labelled real test-France pairs:
  - label 1 when the B1 France model's p ≥ 0.98 **and** the pair is in B1's submitted prediction;
  - label 0 when p ≤ 0.02;
  - everything else is dropped.
- 668 France pairs whose text pair carries both labels are dropped.

**Pseudo-label counts:**

| | positive | negative | positive rate | S1 |
|---|---|---|---|---|
| all confident pairs | 787,903 | 483,495 | 0.620 | 258,512 |
| **trained** (S1 in folds 1-4) | **631,471** | **387,246** | **0.620** | **207,177** |

- 213,297 pairs between the two thresholds are dropped.
- 36 pairs have p ≥ 0.98 but are not in B1's prediction; they are dropped too.
- The 252,677 confident pairs of fold-0 S1 are not trained on, so the synthetic val stays unseen by both models.
- `--no-pseudo` (via `TRAIN_ARGS`) excludes the pseudo-labelled pairs; `--no-syn` excludes the synthetic ones.

**Each model scores:**

- `oof`: the other group's training and synthetic rows;
- `val`: fold 0;
- `test`: all test pairs;
- `synval`: synthetic fold 0.

**Score assignment** (done by `src/v1/cexl_import.py`):

| rows | score used |
|---|---|
| training rows | the other group's model (out of fold) |
| val, test US/India | mean of A and B |
| synthetic France folds 1-4 | the other group's model |
| synthetic France fold 0 | mean of A and B |
| test France, S1 in group A | model B |
| test France, S1 in group B | model A |
| test France, fold-0 S1 | mean of A and B |

For test France, the model of the S1's own group has seen that S1 string (its synthetic records and its pseudo
labels), so the other model's score is the one comparable with the synthetic training rows.

**Files in `data/`** (937 MB, sha256 values in `manifest.json`):

- `texts.parquet`: `text_id → text`; 23,781,596 unique `name | address` strings.
- `pairs_{train,val,test,syn}.parquet`: `pair_id, s1_id, rec_id, a_text_id, b_text_id, qid, y, y_pseudo, train_ok,
  group, fold, split, source, country`; 22,378,107 pairs.

`tools/build_data.py` shows how `data/` was built locally.

## 5. Manual commands

```bash
python tools/setup_env.py                                  # packages (keeps a working CUDA torch)
bash setup.sh                                              # the same + model downloads
bash run_account.sh A --check-only                         # checks + ETA
mkdir -p logs && nohup bash run_account.sh A >> logs/run_A.log 2>&1 &   # the full account run, detached
python ce_train.py check --model e5 --batch 128 --infer-batch 2048   # one model's check / benchmark
python ce_train.py train --model xlmr --group A --batch 128          # resumable
python ce_train.py score --model xlmr --group A --splits all --infer-batch 2048
python ce_train.py pack  --model xlmr --group A                      # -> results_xlmr_A.zip
MODEL=xlmr DEVICE=cuda bash tools/smoke.sh                 # 2-minute end-to-end test on tiny subsets
python tools/make_notebook.py                              # rebuilds RUN_ME.ipynb
```

## 6. Tested locally

The local GPU was busy, so everything ran on the CPU with the cached `paraphrase-multilingual-MiniLM-L12-v2`, which
uses the XLM-R tokenizer. The same code runs under the tags `xlmr` and `e5`, with different seeds, so the two tags
give different scores.

- **Data:** sha256 of all 5 files = manifest; 38/38 protocol checks re-derived from the source tables.
- **`tools/smoke.sh`:**
  - check; train interrupted at step 20 and resumed with a different micro-batch split;
  - score (test in 2 shards); plan; pack.
- **`run_account.sh A`, then `B`, both models:**
  - 4 complete zips, and the `BRING BACK` line;
  - the check result is reused for the second group.
- **`RUN_ME.ipynb`**, all cells run in order:
  - cell 1 unzips from `cloud_ce_xl.zip`;
  - cells 6 and 7 start and monitor the detached run;
  - cell 9 hands over a half-trained job and restores it in a second folder, where it resumed at step 20 with `--batch 4 --grad-accum 2`.
- **Time guard:**
  - `train --deadline` stops after the first eval and keeps the best checkpoint;
  - `plan` was simulated at 100%, 50%, 25% and 10% of the planned speed.
- **Import:**
  - every assignment rule re-derived independently for both tags (max difference 0.0);
  - combined files equal the per-model files;
  - the full-size strict path gives exactly the key set of `ce_extra_full`.

`xlm-roberta-large` and `multilingual-e5-large` were **not** downloaded or run locally. Cell 5 (`check`: tokenizer
equality and a 20-step benchmark) is their first real test, on the box, before the long run starts.
