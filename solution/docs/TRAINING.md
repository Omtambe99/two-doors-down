# How everything was trained

This is the training guide from our submission, lightly edited for this repository. It lists every learned file in the order it was made, with the command, the hardware and the measured time.

The submission carried those files in `artifacts/`. Most are not in this repository, because they are built from the competition data ([what is missing and why](../README.md#what-isnt-here)). Where this page says "shipped", it means shipped with the submission.

Run every command from the `solution/` folder with `PYTHONIOENCODING=utf-8`. Logs and reports go to `eda_outputs/` and intermediate data to `data_cache/`. Scratch folders default to `work/scratch/…` and are overridable with `FRV2/4/5/6_SCRATCH`, `CF2_SCRATCH` and `T01_SCRATCH`.

## What can and cannot be regenerated bit-exactly

**Deterministic on CPU.** Given the same inputs, library versions (`requirements.txt`) and thread settings (fixed seeds), these reproduce exactly:
- caches, split and normalisation;
- blocking;
- pruner training;
- LightGBM training;
- record-competition features;
- synthetic-France generation (seeded).

**GPU cross-encoders, not bit-exact:**
- **MiniLM `ce2`:** fine-tuned locally on an RTX 4070. Retraining it gives logits that agree to about 1e-5.
- **xlm-roberta-large `cexl`:** fine-tuned on 2× H200 in the cloud. Its fine-tuned weights were **not kept**; only the scores were brought back. The same recipe run twice gave identical held-out metrics, and the two runs' scores correlate at 0.99999999.

Every downstream LightGBM model was trained on these scores. A from-scratch rebuild therefore reproduces the pipeline, but not necessarily every borderline decision. `artifacts/` ships the models and scores that built the final file.

**Rescue passes.** Harsh Markam built these on a separate machine, from local data tables. The [README in that folder](../src/teammate_harsh_markam/README.md) says why they can't be re-run from here. The submission shipped their output files instead.

**Data used for training:**
- the organizers' training data (US, India);
- synthetic France (§5): the names and addresses of the French businesses in the unlabelled test file, copied and damaged at rates measured on the training data;
- pseudo-labelled test-France pairs, in two places: the xlm-roberta fine-tuning (§3.2) and the France v6 LightGBM (§5).

Both pseudo-label tables were part of the submission (`artifacts/disclosure/`). No external data was used. The only external models are the two pretrained cross-encoder bases, `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (Apache-2.0) and `FacebookAI/xlm-roberta-large` (MIT).

**Validation design** (every choice below follows it):
- The training S1 were split into three test-matched universes (US_A, US_B, IN) with 5 folds each. Fold 0 is validation.
- Models train on folds 1–4 only, with cross-fitting inside them: out-of-fold stage-1 scores, fold models for the cross-encoders, and A/B groups for xlm-roberta.
- Only thresholds are chosen on fold 0, and each choice is checked on held-out halves.

---

## 0. Data preparation and validation blocking

```
python reproduce.py --data <dataset zip or folder> --stages prep,block   # caches, split, normalisation, normx, test blocking (≈ 1 h)
python -u -m src.v1.candidates universe US_A      # blocking unions of the validation universes (same code as test)
python -u -m src.v1.candidates universe US_B
python -u -m src.v1.candidates universe IN
python -m src.baseline_v1 --mode val --stages features    # 72 pair features of every union pair of the universes
```

- `src/prep/03_make_split.py` writes the universes and folds: `eda_outputs/val_split_s1_ids.parquet` and `data_cache/train_record_universe.parquet`.
- The blocking configuration is `src/blocking.py` `DEFAULT_CONFIG`, with four inverted-index passes partitioned by country/state.

## 1. Transliteration maps: `artifacts/learned_maps/`

```
python src/prep/03b_01_census.py      # census of Indic-script S2/S3 India records (train + test; counts only)
python src/prep/03b_02_learn_dict.py  # Indic -> Latin token alignment from TRAINING-role owner pairs only
python src/prep/03b_03_build_maps.py  # -> eda_outputs/03b_{indic_token_dict,latin_canon,state_map,legal_map}.parquet
```

- Only training-split S2/S3 records owned by training-role S1 (folds 1–4) are aligned. Test records are only counted in the census.
- Minutes on CPU.
- Re-running today flips one tied token (majority `latin_token` vs `alt_latin`). That would change normalisation for the records containing it, so the maps used for the final file are shipped. The `prep` stage copies them into `eda_outputs/`.

## 2. Learned pruner: `artifacts/models/pruner_full.txt`

```
python -u -m src.baseline_v11 --mode val --stages prune,rows     # ≈ 11 min, 16 threads
```

- LightGBM on blocking-time features: ranks, score gaps, in-degree and cheap equality flags.
- Trained on v1's 400K training queries (folds 1–4, 22.26M union pairs).
- It is cross-fitted: model k prunes fold k for the downstream training rows. The model trained on all of folds 1–4 (`data_cache/v1/p/pruner_full.txt`) prunes fold 0 and test.
- Operating points: top-1 + pp ≥ 0.03 with at most 10 per S1 (`t03`), used for France; top-1 + pp ≥ 0.01 with at most 10 (`t01`), used for US/India. Both were chosen on the validation F0.5 of the full pipeline.

```
python -m src.baseline_v12full --stages repro_t03,train_rows    # t03 kept rows of ALL 1.76M training queries (OOF pruner)
python -m src.v1.t01_rows train_rows ; python -m src.v1.t01_rows val ; python -m src.v1.t01_rows test
```

- `baseline_v12full` builds the kept training rows at t03 for every training query (`data_cache/v1/p/op_t03full/`). The cross-encoders (§3) and the cloud data builder read them.
- `t01_rows` adds the t01 "extras" (0.01 ≤ pp < 0.03) for training, validation and test.

## 3. Cross-encoders: `artifacts/ce_scores/`

### 3.1 MiniLM `ce2`: the `ce` column (US/India)

Base model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (Apache-2.0, 118M parameters), revision `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`. The code runs with the Hugging Face hub offline, so fetch the base once into `work/hf_cache` (the default `HF_HOME` of `src/v1/ce_features.py`):

```
python -c "import os; os.environ['HF_HOME']='work/hf_cache'; from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', revision='e8f8c211226b894fcb81acc59f3b34ba3efd5f42')"
python -m src.v1.ce_full folds      # 4 fold models (model k on folds != k): out-of-fold ce for training rows
python -m src.v1.ce_full full       # full model on folds 1-4: ce of val (fold 0) and test
python -m src.v1.ce_full extra      # -> data_cache/ce2/ce_extra_full.parquet
python -m src.v1.t01_ce val ; python -m src.v1.t01_ce train ; python -m src.v1.t01_ce build   # the t01 extras
python -m src.v1.t01_x_features ce2test                                                    # US/India test extras
```

- Hardware: RTX 4070 12 GB, bf16, about 7 h in total (`ce2test` took 3 min).
- Training data: US/India training labels only; no France, no test data.
- **Shipped:** `artifacts/ce_scores/usin_test_ce_{US,India}.parquet`, column `ce`. These are the full model's scores of exactly the US/India filter survivors, i.e. the matcher's input.
  - During the competition the scores were computed for the whole pruner-kept set, because the cheap filter (§4) came later.
  - The filter uses no cross-encoder input, so only the survivors' scores are needed. The reproduction computes the gap feature `ce_gap_q` over the survivors.

### 3.2 xlm-roberta-large `cexl`: the `cexl` column (US/India and France)

Base model: `FacebookAI/xlm-roberta-large` (MIT, 560M parameters). Code: `src/cloud_xlmr/cloud_ce_xl/`, used for the Saturday run whose scores feed the t03 pairs and France, and `src/cloud_xlmr/cloud_ce_xl_v2/`, the same recipe plus scoring of the t01 extras.

```
python src/cloud_xlmr/cloud_ce_xl/tools/build_data.py        # LOCAL: packs the pairs + texts -> src/cloud_xlmr/cloud_ce_xl/data/
#   on 2 GPU boxes: RUN_ME.ipynb with GROUP = "A" / "B" (cloud_ce_xl/README.md; environment: requirements_cloud.txt)
#   bring back results_xlmr_A.zip / results_xlmr_B.zip -> data_cache/cexl/incoming/ (v1) or data_cache/cexl/t01/incoming/ (v2)
python -m src.v1.cexl_import --tags xlmr --pairs src/cloud_xlmr/cloud_ce_xl/data     # -> data_cache/cexl/ce_extra_cexl.parquet, ...
python src/cloud_xlmr/cloud_ce_xl_v2/tools/build_data.py                           # v2 package data (t01 extras)
python -m src.v1.cexl_import_v2 --pairs src/cloud_xlmr/cloud_ce_xl_v2/data          # -> data_cache/cexl/t01/ce_extra_cexl_t01*.parquet
python -m src.v1.t01_x_features cexl           # -> the t01 cexl feature table
```

**Hardware and time:** 2× NVIDIA H200 (Lightning AI, one box per group), bf16, batch 128, max_len 128, lr 1e-5, 1 epoch. About 1.6 h per box including scoring (group A training: 2,447 s).

**Cross-fitting:**
- Group A = training folds 1–2 (US/India) and France S1 of synthetic folds 1–2. Group B = folds 3–4.
- Training rows of group A are scored by model B, and vice versa.
- Validation and test US/India are scored by the mean of A and B.
- Test France: S1 of group A get model B's score, group B get model A's, and fold 0 gets the mean.

**Training data per group (about 5.28M rows each; `cloud_ce_xl/data/manifest.json`):**
- Real US/India training pairs: 4,034,932 (A) + 4,031,603 (B).
- Synthetic France (§5): FR_v2, 569,407 + 571,641 rows; FR_b1, 169,505 + 169,753 rows (mostly negatives, since FR_b1 rows that duplicate FR_v2 were left out).
- **Pseudo-labelled test-France pairs: 508,203 (A) + 510,514 (B) = 1,018,717 pairs of 207,177 test S1.**
  - The labels come from the b1 France model (§5): y = 1 if the b1 score p ≥ 0.98 **and** the pair is among b1's France predictions (`ovh_b_variant`); y = 0 if p ≤ 0.02; pairs in between are not used.
  - Test S1 of France fold 0 (51,515 S1, 294,871 pairs) were never used for training.
  - The exact rows are in `artifacts/disclosure/cexl_pseudo_labels_test_France.parquet`, where `train_ok` marks the 1,018,717 training rows.

**Shipped:**
- `usin_test_ce_{US,India}.parquet`, column `cexl` (survivors, mean of A and B);
- `france_test_cexl.parquet`: every France pruner-kept test pair, cross-fitted as above, plus `cexl_gap_q` over the kept set.

The fine-tuned weights were not downloaded from the boxes (`with_weights: false`), so the scores are the only record of these models.

## 4. US/India matcher: `usin_stage1_full.txt`, `usin_filter_full.txt`, `usin_stage2_rc_s0.txt`, `usin_stage2_base_features.json`

Stage 1 and stage 2 on the t01 set, called "op t01full_ce2x" (≈ 47 min on CPU in total):

```
python -u -m src.v1.t01_x_train train_s1,s2,evaluate,compare   # 10 min: stage 1 (76 features = 72 + ce, ce_gap_q, cexl,
                                                                #   cexl_gap_q) on all 1.76M training queries + 4 OOF fold
                                                                #   models; stage 2 on the OOF p
python -u -m src.v1.t01_x_rc feats,train,eval,gate              # 8 min: record-competition features + rc stage 2
python -u -m src.v1.t01_x_test predict ; python -u -m src.v1.t01_x_test testfeats,test,testcheck   # 24 min: test path
```

`data_cache/t01/op_t01full_ce2x/s1_full.txt` is **`usin_stage1_full.txt`**. Its stage-2 feature list is `usin_stage2_base_features.json`.

Cheap filter and matcher on the survivors (`src/cf/`; ≈ 30 min on CPU):

```
python -m src.cf.testdump US ; python -m src.cf.testdump India     # 5 + 9 min: test rows of the t01 kept set
python -m src.cf.filt train ; python -m src.cf.filt test           # 9 min: filter = LightGBM on 86 cheap features
                                                                   #   (72 pair features without any cross-encoder,
                                                                   #   pp, rk_pp, 12 query-context features); full model
                                                                   #   + 4 fold models (OOF for the training rows)
python -m src.cf.frontier                                          # theta frontier on validation
python -m src.cf.cf2 frontier                                      # finer grid; pick = smallest survivor set with
                                                                   #   validation F0.5 loss <= 1e-5 -> theta US 0.008, India 0.006
python -m src.cf.cf2 match                                         # survivors -> stage 1 p (gaps over survivors) ->
                                                                   #   stage-2 features + rc over survivor pools ->
                                                                   #   rc stage 2 RETRAINED on survivors (s0, 129 features,
                                                                   #   2.4 min) -> taus -> test scores
```

- `data_cache/t01/cf/filt_full.txt` is **`usin_filter_full.txt`**, and `data_cache/t01/cf/cf2/s2rc_model_s0.txt` is **`usin_stage2_rc_s0.txt`**.
- The thresholds (US 0.52/0.76, India 0.50/0.74) were tuned on validation fold 0 for the final one-owner metric.

## 5. France: `france_v6_stage1_full.txt`, `france_v6_stage2.txt`, France thresholds

France has no labels. The chain is below.

1. **Synthetic France universes.** They start from the 259,452 French businesses in the unlabelled test file (`universe_inputs_fr` in `src/france/ovh_synth_pipe.py`). The generator gives each one damaged copies, lookalikes and ownerless records, so the right answers are known. Cluster sizes and most noise rates were measured on US/India training pairs. French habits (street abbreviations, departments in place of regions, bis/ter) were measured on the test records without labels. FR_v2 adds sibling-swap decoys.
   - `python -m src.france.ovh_b_build build --tag FR_b1`
   - `python -m src.france.v2_vocab ; python -m src.france.v2_synth overlay ; python -m src.france.v2_synth build` (FR_v2)
   - Folds: hash(s1_id, seed 7) % 5.
2. **b1 model** (`python -m src.france.ovh_b_train train --name b1 --tags FR_b1`, then `ovh_b_test features` / `score --model b1` and `ovh_b_variant`): the first synthetic-France model. It is the source of the xlm-roberta pseudo-labels (§3.2).
3. **v2 → v4 → v5:**
   - v2 adds the vocabulary-free `sub1_sim` feature (`src.france.v2_train`).
   - v4 adds `cexl` (`src.france.v4_train`).
   - v5 adds record competition (`src.france.v5_rc`, `v5_train`).
   - Scores of each version: [docs/experiments.md](../../docs/experiments.md#france-from-a-blank-to-a-model).
4. **v6 (final): v5 plus pseudo-label self-training on test France:**

   ```
   python -m src.france.v6_data all                       # pseudo labels, rows, stage 1 (8 min, 12 threads, 14 GB), s2 features
   python -m src.france.v6_rc all --seeds 0,1,2           # p1, density, rc features (training / val / test)
   python -m src.france.v6_train train --name v6 --seed 0 # 4.5 min
   python -m src.france.v6_train eval --name v6 ; python -m src.france.v6_train score --name v6 ; python -m src.france.v6_train taus --name v6
   ```

   - Pseudo labels: y = 1 if v5's final p ≥ 0.98 **and** the pair is one of v5's final France predictions; y = 0 if p ≤ 0.02; otherwise unused.
   - Pairs of France folds 1–4 are training rows: 1,109,617 pairs of 207,768 S1. Fold 0 (51,515 S1) is never trained on and serves as the held-out pseudo-fold.
   - The rows are in `artifacts/disclosure/france_v6_pseudo_labels_test_France.parquet`.
   - `data_cache/fr/v6/s1/s1_full.txt` is **`france_v6_stage1_full.txt`**, and `data_cache/fr/v6/model_v6/s2_model.txt` is **`france_v6_stage2.txt`**. The thresholds 0.39/0.80 come from `taus_v6.json`.

## 6. Harsh's rescue passes: `artifacts/teammate/`

[Their README](../src/teammate_harsh_markam/README.md) covers what each pass does and what is missing to re-run it.

Files 24, 29 and 36 are complete result files. The build stage takes from them **only the pairs the passes add**:
- the recovery band = 29's US/India additions over 24 that lie outside our t01 set;
- the recovery candidates = 29's candidates outside the t03 set;
- the blocking-miss pairs = 36 minus 29.

It uses the unchanged stacking scripts `src/stack_recovery_band.py` and `src/stack_bm.py`. The France rows of these files are never used in the output.

## 7. Using retrained models

`python -m src.repro.run` reads only `artifacts/`. To run it with retrained models:
1. copy them over the files of the same name in `artifacts/models/`, and the new scores into `artifacts/ce_scores/` (same columns);
2. update `artifacts/config.json` (thresholds, and `expected_sha256` if you want `verify` to compare against your own output).
