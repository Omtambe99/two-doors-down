# The submitted code

This is the code we handed in, apart from [a few small changes](#what-changed-since-the-submission). It was written over one weekend and looks like it: about 150 Python files, long docstrings, and names like `t01_x_rc.py` that made sense at the time. This page points at the parts worth opening.

If you want the ideas first, read [how it works](../docs/how-it-works.md).

## Where to look

| To see | Open |
|:---|:---|
| the competition metric, written out | [`src/scorer.py`](src/scorer.py) |
| how 10 million records become 55 candidates per business | [`src/blocking.py`](src/blocking.py) |
| how names in Indian scripts are turned into Latin letters | [`src/translit.py`](src/translit.py), learned by [`src/prep/03b_02_learn_dict.py`](src/prep/03b_02_learn_dict.py) |
| the pruner, 55 candidates down to about 6 | [`src/v1/pruner.py`](src/v1/pruner.py) |
| the cheap filter that runs before the language models | [`src/cf/filt.py`](src/cf/filt.py) |
| "who else wants this record?" | [`src/v1/rc_features.py`](src/v1/rc_features.py) |
| the made-up France | [`src/france/ovh_synth.py`](src/france/ovh_synth.py), [`src/france/v2_synth.py`](src/france/v2_synth.py) |
| cross-encoder training | [`src/v1/ce_full.py`](src/v1/ce_full.py) (small), [`src/cloud_xlmr/cloud_ce_xl_v2/`](src/cloud_xlmr/cloud_ce_xl_v2) (large) |
| Harsh's two rescue passes | [`src/teammate_harsh_markam/`](src/teammate_harsh_markam) |
| the whole final run in one file | [`src/repro/run.py`](src/repro/run.py) |
| every training command, in order | [`docs/TRAINING.md`](docs/TRAINING.md) |

Some words you'll meet in the code: **S1** is the clean list of businesses, **S2** and **S3** the two messy ones. A **singleton** is a business with no matches and an **orphan** is a record that belongs to nobody. **rc** is record competition, **ce** the small cross-encoder, **cexl** the large one. "File 43" is the final output. We numbered the files we built, and many of them were never uploaded.

## What isn't here

| left out | why |
|:---|:---|
| the dataset | it belongs to the organisers and isn't ours to share |
| everything computed from it: our output files, cross-encoder scores, pseudo-labels, the learned name dictionary | same reason, and it's over 800 MB |
| the trained LightGBM models (about 107 MB) | they take the cross-encoder scores as input, so they do nothing without the files above |
| the fine-tuned xlm-roberta weights | we never copied them off the rented GPUs, only their scores |
| our internal reports and logs | the numbers that matter are in [experiments](../docs/experiments.md) and the [worklog](../docs/worklog.md) |

## Running it

**You can't rebuild our exact score from this repository alone.** The final run needs the left-out files.

With them in place, one command rebuilt both submission files byte for byte: `python reproduce.py --data <dataset zip>`. It took 73 minutes on a Ryzen 9 7950X with 16 threads, peaked at 17.6 GB of memory, wrote about 12 GB to disk and used no GPU. Three quarters of that time is blocking.

| step | minutes |
|:---|:---|
| clean and normalise the data | 3.5 |
| blocking: US, India, France | 54.4 |
| US and India: prune, filter, match, decide | 11.6 |
| France: prune, match, decide | 1.8 |
| add the rescue passes, write the files | 1.0 |
| check the result against the submission | 0.4 |

We only ever ran it end to end on Windows 11. It should give the same result on Linux, but we never tested that.

**If you took part and still have the dataset**, you can train your own version. [`docs/TRAINING.md`](docs/TRAINING.md) has the commands. Budget roughly:

- blocking, the pruner and the first LightGBM matcher: a few hours of CPU. This version scored 0.975 on the public leaderboard;
- the small cross-encoder: about 7 hours on an RTX 4070;
- the large one: about 1.6 hours on each of two H200s.

Use Python 3.11 to 3.13 and a fresh virtual environment. `requirements-repro.txt` has the 12 packages the final run needs, `requirements.txt` adds PyTorch and Transformers for training, and `requirements_cloud.txt` is the GPU machine. Don't skip `pyarrow`: without it the name dictionary silently fails to load and every later step changes.

## What changed since the submission

- In `src/normalize.py`, the ten sample names and addresses in the smoke test at the bottom are now invented ones. The code that runs in the pipeline is untouched.
- `docs/TRAINING.md` and Harsh's README were edited for readers outside the contest. The training guide's description of the synthetic French data was corrected to match the code: it starts from the French businesses in the unlabelled test file.
- This page replaces the README we submitted.
- Every other file is identical to the one we submitted. Some comments still mention reports that aren't here.
