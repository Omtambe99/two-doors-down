# How it works

This page follows the final pipeline from the raw files to the answer, one step at a time. Numbers are for the test set unless they say validation. For what we tried along the way, see [experiments](experiments.md).

1. [The task and the score](#the-task-and-the-score)
2. [Clean the text](#clean-the-text)
3. [Search](#search)
4. [Prune](#prune)
5. [Filter again, still cheaply](#filter-again-still-cheaply)
6. [Read the text](#read-the-text)
7. [Decide twice, with the rivals in between](#decide-twice-with-the-rivals-in-between)
8. [Turn scores into matches](#turn-scores-into-matches)
9. [Go back for lost pairs](#go-back-for-lost-pairs)
10. [France](#france)
11. [How we measured](#how-we-measured)
12. [What was trained on what](#what-was-trained-on-what)
13. [Where it's still weak](#where-its-still-weak)

## The task and the score

Source 1 is a clean list of businesses. Sources 2 and 3 are messy. Every record has a name, an address and a country, and any of them may be damaged. For each Source 1 business, return the records that belong to it, or nothing.

| | US | India | France | all |
|:---|---:|---:|---:|---:|
| businesses to match | 663,106 | 809,986 | 259,452 | 1,732,544 |
| share | 38.3% | 46.8% | 15.0% | |
| labels to train on | yes | yes | none | |

There are 9,969,589 records to match them against.

With `t` true records, `p` predicted and `k` of those right, a business scores **F0.5 = 5k / (t + 4p)**. The final score is the plain average over businesses. The 4 in front of `p` is what makes wrong matches expensive:

| a business with three true records | score |
|:---|---:|
| all three found | 1.00 |
| one missed | 0.91 |
| all three found, one wrong one added | 0.79 |
| only one found | 0.71 |
| one swapped for a wrong one | 0.67 |

A business with no records scores 1 if you return nothing and 0 if you return anything.

Code: [`src/scorer.py`](../solution/src/scorer.py)

## Clean the text

Names are lowercased, stripped of accents, and have their legal forms and short forms unified (`Pvt` and `Private`, `Ltd` and `Limited`). Before this step 4.7% of true pairs had equal names. After it, 60% did.

Many Indian records are written in Devanagari, Tamil, Kannada or another Indian script. A standard transliteration library follows the spelling rules and gives `adity propartij` for what should be `aditya properties`. So we learned a word dictionary from the training pairs: when a record in Devanagari belongs to a business with a Latin name, the two names show how each word is really spelled. Equal names among those pairs went from 3.4% to 95%. Words that aren't in the dictionary go through a small rule-based romaniser.

Code: [`src/normalize.py`](../solution/src/normalize.py), [`src/translit.py`](../solution/src/translit.py)

## Search

Comparing every business with every record would mean 17 trillion pairs. Four cheap searches propose candidates instead, each good at something the others miss.

| search | keeps | finds |
|:---|:---|:---|
| name and address together, by three-letter pieces (TF-IDF) | best 25 in the same state, plus 10 records with no address | typos, reordered words |
| rare words, by summed IDF | best 25 in the whole country | records filed under the wrong state |
| address alone, by three-letter pieces | best 10 in the same state | records where the name was replaced |
| exact house number, street and state | all, unless more than 50 share the address | everything at one door |

Together they return 94.95 million pairs, 54.8 per business. If every later step were perfect, these candidates would allow a score of 0.997 on validation. That number is a ceiling: a pair that isn't found here can only come back through the [rescue passes](#go-back-for-lost-pairs).

Code: [`src/blocking.py`](../solution/src/blocking.py)

## Prune

55 candidates per business is too many to compare carefully. A LightGBM model with 34 features throws most of them away, using only what the search already knows:

- the search scores and ranks, and how far each candidate is behind the best one;
- the same from the record's side: among all businesses that found this record, where does this one rank?
- how common each name is;
- seven exact checks: whether the house number, street, city and so on are equal, different or missing.

There's no fuzzy text comparison here, so it can run on all 95 million pairs. It always keeps a business's best candidate, then everything above a probability of 0.01, up to ten.

That leaves 6.08 candidates per business in the US and 6.75 in India. France keeps a stricter cut at 0.03 and has 5.72. When we first added the pruner it removed 92% of the candidates on validation and cost 0.00012.

Code: [`src/v1/pruner.py`](../solution/src/v1/pruner.py)

## Filter again, still cheaply

Next come 72 proper comparisons for each remaining pair: several kinds of name similarity, address overlap, house number equal or in conflict, acronyms, legal form and so on. A second LightGBM model uses those, the pruner's score and some context about the business's other candidates (86 features in all) to drop pairs that aren't worth a language model's time.

We set the cut-off at the smallest set that lost no more than 0.00001 on validation. It leaves 4.36 candidates per business in the US and 5.08 in India, and keeps 99.98% and 99.95% of the true pairs that reach it. France skips this step.

Everything after this point runs only on the survivors. We added this step late, when the language models had already scored the longer list. The filter doesn't use those scores, so the code we submitted runs it first and gets the same answer.

Code: [`src/cf/filt.py`](../solution/src/cf/filt.py)

## Read the text

Two cross-encoders read each pair as raw text, `name | address` against `name | address`, and return one score.

| | MiniLM | xlm-roberta-large |
|:---|:---|:---|
| parameters | 118 million | 560 million |
| used for | US, India | US, India, France |
| trained on | our RTX 4070, about 7 hours | two rented H200s, about 1.6 hours each |
| validation AUC, US and India | 0.9986 | 0.9990 |

Both start from public checkpoints ([MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2), Apache-2.0, and [xlm-roberta-large](https://huggingface.co/FacebookAI/xlm-roberta-large), MIT) and are fine-tuned for one pass over the training pairs.

A model that scores its own training pairs looks better than it is, and the next model would learn to trust it too much. So no training pair is ever scored by a model that saw its business. MiniLM is trained four times, each time leaving out one fold, and once more on all of them for the test set. xlm-roberta is trained twice, on halves that score each other.

Code: [`src/v1/ce_full.py`](../solution/src/v1/ce_full.py), [`src/cloud_xlmr/`](../solution/src/cloud_xlmr)

## Decide twice, with the rivals in between

**The first LightGBM** gets the 72 comparisons and the two cross-encoder scores (76 features, counting each score's gap to the business's best) and gives every pair a probability. 85% of its split gain comes from xlm-roberta's score.

**Then we look at each record from the other side.** A record belongs to one business at most, so the question isn't only whether this pair looks good. For every record we collect the first model's probabilities from all the businesses that have it as a candidate, and add five numbers to each pair:

| feature | meaning |
|:---|:---|
| `rc_max_oth` | the best probability among the other businesses |
| `rc_gap` | this pair's probability minus that |
| `rc_n_oth` | how many other businesses have the record as a candidate |
| `rc_n05_oth` | how many of them are above 0.5 |
| `rc_n001_oth` | how many of them are above 0.01 |

**The second LightGBM** scores the pair again with those five and everything else known by now (129 features): the rank among the business's candidates, the gap to the next one, and how much the record resembles the business's best match. That last group matters because many records of one business are near copies of each other.

`rc_gap` takes 83% of the second model's split gain. Don't read too much into that. When a record has no rival, `rc_gap` is simply the first model's probability, so it carries that signal too. The fairer test is to leave the five features out: they were worth 0.00056 on validation and 0.00069 on the leaderboard.

One detail cost us some thought. Records in the training data have 30 to 40% more rivals than records in the test set. If the second model learned from those, it would expect fights that never happen. So we hid 30% of the businesses while computing the training features, which matches the test set.

Code: [`src/v1/rc_features.py`](../solution/src/v1/rc_features.py), [`src/cf/cf2.py`](../solution/src/cf/cf2.py)

## Turn scores into matches

Two thresholds per country. The first decides whether a business gets any match at all. The second is stricter, because each extra record can only be right or cost 21 points.

| | best candidate | every other candidate |
|:---|---:|---:|
| US | 0.52 | 0.76 |
| India | 0.50 | 0.74 |
| France | 0.39 | 0.80 |

Then one owner per record: if two businesses still claim the same record, the higher score keeps it.

We also tried replacing the thresholds with a rule that picks the set with the best expected F0.5. It didn't beat them on held-out data, on either of the two days we tried.

## Go back for lost pairs

A pair that the searches missed or the pruner dropped can't be saved by a better matcher. Harsh Markam built two passes that go back for them. They run beside the main pipeline and add 16,205 matches at the end. The second one was worth 0.00067 on the leaderboard, about as much as the rival features.

[How they work, by pass](../solution/src/teammate_harsh_markam/README.md)

| where the final matches come from | US | India | France |
|:---|---:|---:|---:|
| our matcher | 2,244,044 | 2,720,724 | 859,744 |
| pairs the pruner had dropped | 245 | 1,500 | |
| pairs the searches never found | 2,519 | 11,941 | |
| **total** | **2,246,808** | **2,734,165** | **859,744** |

## France

The model for France has the same shape, but there was nothing to train it on. So we made training data.

1. Start from the 259,452 French businesses in the unlabelled test file, names and addresses only.
2. Give each one a set of damaged records. How many, and how badly damaged, follows what we measured on the US and Indian training pairs.
3. Add French habits measured on the test records, again without labels: `R` for rue and `BD` for boulevard, the department in place of the region, `bis` and `ter` in house numbers.
4. Add records that belong to nobody: copies a few doors down, strangers at the same address, names with one word swapped for another.

Every pair in this made-up France has a known answer. The French models are trained on it together with the real US and Indian pairs.

The last version also learns from its own confident answers on the real French test records. A pair counts as a match if the previous version gave it at least 0.98 and predicted it, and as a non-match at 0.02 or less. Everything in between is left out. One French business in five was held out of this, to check that nothing drifted.

In the final run France uses the pruner, xlm-roberta, both LightGBM rounds and the rival features. It skips the cheap filter, MiniLM (which never learned to read French well) and the rescue passes.

Code: [`src/france/ovh_synth.py`](../solution/src/france/ovh_synth.py) (the generator), [`src/france/v2_synth.py`](../solution/src/france/v2_synth.py) (swapped-word lookalikes), [`src/france/v6_train.py`](../solution/src/france/v6_train.py) (the final model)

## How we measured

A random slice of the training data would have misled us. The test set has a different mix of records that belong to nobody, and more or fewer of them per business. So we rebuilt that mix.

- The US training data became two separate worlds. Each has half of the businesses, 79.3% of the ownerless records, and the records of 11.1% of the other half's businesses. Those last ones belong to somebody, just not to anyone in this world.
- India's training data was already close to the test mix and stayed whole.
- Each world is split into five folds. Fold 0, 441,372 businesses, is only used for measuring.
- Models train on folds 1 to 4. Inside those, every model that feeds another one is cross-fitted.
- Thresholds are tuned on fold 0, so each choice is repeated on two halves of it: tune on one, score on the other, then swap.

A classifier asked to tell training records from test records within the US or within India got an AUC of 0.4997, which is a coin flip. For France it got 1.000.

For the US and India, what helped on validation helped on the leaderboard too, by half to twice as much. We treated public differences under 0.00005 as noise.

Code: [`src/prep/03_make_split.py`](../solution/src/prep/03_make_split.py)

## What was trained on what

| model | real labels (US, India) | made-up France | our own confident answers on test France |
|:---|:---:|:---:|:---:|
| name dictionary, pruner, cheap filter, rescue passes | yes | | |
| MiniLM | yes | | |
| US and India LightGBM, both rounds | yes | | |
| xlm-roberta-large | yes, 8.07 million pairs | yes, 1.48 million | yes, 1.02 million |
| France LightGBM, both rounds | yes | yes | yes, 1.11 million |

Unlabelled test data went into training in three ways: the French names and addresses that the made-up records start from, the French writing habits, and the confident answers in the last column. We also used counts from the test set to build the validation mix. No outside data was used, only the two public checkpoints.

## Where it's still weak

- **Extra records of a business we did match.** This is the largest loss, 0.7 to 0.8 points per country on validation. The first record is easy. The fourth, with a mangled name and no address, isn't.
- **Same name, no address.** When two businesses share a name and the record has no address, nothing in the data says whose it is. We estimated that about half of the remaining US and India loss is of this kind.
- **Pairs the searches never find.** Even after the rescue passes, most of the 12,204 we counted on validation stay lost.
- **France is a guess.** Our last model scored 0.9876 on the harder of our two made-up Frances, and every French model we uploaded moved the leaderboard up. We still don't know the real French score.
