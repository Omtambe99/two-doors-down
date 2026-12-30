# Experiments

What we tried, what it scored and what we made of it. The steps of the final pipeline are explained in [how it works](how-it-works.md).

- **Validation** is macro F0.5 on 441,372 US and Indian businesses that no model trained on, weighted 45% US and 55% India.
- **Public** is the contest leaderboard, copied from [our worklog](worklog.md). We only wrote the first few scores down to three decimals. Public differences under 0.00005 are noise.

1. [US and India, step by step](#us-and-india-step-by-step)
2. [France, from a blank to a model](#france-from-a-blank-to-a-model)
3. [How short can the candidate list get?](#how-short-can-the-candidate-list-get)
4. [Our predictions against the leaderboard](#our-predictions-against-the-leaderboard)
5. [What didn't work](#what-didnt-work)
6. [Things that broke](#things-that-broke)

## US and India, step by step

The public column is what each step did to the leaderboard score. Up to the pruner, the changes covered France too. From MiniLM on, the French part of the file was the same before and after.

| step | validation | public change |
|:---|---:|---:|
| baseline: four searches, 42 features, one LightGBM | 0.9608 | (scored 0.951) |
| better searches, names in Indian scripts read properly | 0.9775 | |
| 72 features instead of 42 | 0.9810 | |
| a second model that sees all of a business's candidates | 0.9842 | +0.024 for these three |
| the pruner: 55 candidates down to about 5 | 0.9841 | no change to three decimals |
| MiniLM reads each pair | 0.9877 | about +0.006 |
| train on all 1.76 million businesses, not 400,000 | 0.9883 | +0.00027 |
| MiniLM trained again on all 8.07 million pairs | 0.9894 | |
| xlm-roberta-large reads each pair too | 0.9899 | +0.0019 for these two |
| who else wants the record? | 0.9906 * | +0.00069 |
| Harsh's first rescue pass, for pairs the pruner dropped | about +0.0003 | about +0.00028 |
| a wider candidate set, 5.5 to 6.3 per business | 0.99102 * | +0.00017 |
| Harsh's second rescue pass, for pairs the searches never found | +0.0008 | +0.00067 |
| a cheap filter before the language models | 0.99105 * | −0.00001 |

\* These three also give each record a single owner, with 30% of the rival businesses hidden to match the test set. That changes the ruler by about 0.0001. The rival features themselves were worth 0.00056.

The two rescue passes were measured on their own, so they show a gain and no total. The other scores don't include them.

MiniLM was worth 0.0037 on our validation and about 0.006 on the leaderboard, the widest gap between the two that we saw. The other steps landed much closer together. On Sunday, tuning LightGBM gave nothing we could trust. The gains that day came from lost pairs and a wider candidate set.

## France, from a blank to a model

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/dark/blank.png">
  <img src="../assets/light/blank.png" width="640" alt="Two grids of 100 dots, one dot per 100 test businesses: 38 US, 47 India and 15 France. With everything answered the score is 0.975. With the 15 French dots left empty it is 0.842.">
</picture>

**The blank.** With no French labels, the leaderboard was the only thing that could tell us how we were doing there. The same file with every French row emptied went from 0.975 to 0.842. That is 0.133 lost on 15% of the businesses, so 0.887 per French business, give or take 0.007 because we only had three decimals. A blank row is the right answer for the roughly 5% that have no records. Adding those back put our French score at about 0.935.

**What didn't fix it.** Searching deeper, cleaning French text differently and tuning thresholds for France all came out flat. A stricter cut for extra French matches took the score from 0.975 to 0.974, because it removed true pairs.

**Why the US and India model struggled.** We trained it without one country at a time and tested it on that country. It lost 1.2 to 5.1 points. The model needed to see the kind of data it would be scored on, so on Friday night we wrote a generator that makes French records with known answers ([how](how-it-works.md#france)).

We kept two made-up Frances for testing. The first is the simpler one. The second adds lookalikes at the same address with one word of the name swapped, which is where the real mistakes were.

| French model | simple | with swapped words | public change |
|:---|---:|---:|---:|
| the US and India model, as it was | 0.9705 | 0.9450 | |
| 1. trained on made-up France as well | 0.9827 | 0.9722 | 0.975 to 0.978 |
| 2. swapped-word lookalikes added to the training data | 0.9830 | 0.9827 | not uploaded |
| 3. MiniLM's score added | 0.9829 | 0.9823 | not uploaded |
| 4. xlm-roberta's score instead of MiniLM's | 0.9861 | 0.9859 | +0.00252 |
| 5. rival features | 0.9878 | 0.9874 | about +0.00025 |
| 6. its own confident answers on real French records | 0.9880 | 0.9876 | +0.00005 |

The four we uploaded added about 0.006 between them. Everything we did after the 0.975 added 0.016.

Version 3 is the interesting failure. MiniLM had been fine-tuned on US and Indian pairs only, and it simply didn't read French well enough to help (AUC 0.95 to 0.97 on made-up French pairs, against 0.9991 for xlm-roberta, which had trained on some).

**Two ideas that looked right and weren't.** Same address, one different word: that looks like two shops sharing a building, so we removed such pairs with a rule. It lost 0.00004, because about 76% of them were the same business after all. Then on Sunday we searched for French pairs that the first searches had missed. On US and Indian validation data the method was right 98% of the time, and a sample of 60 French pairs looked about 95% right. On the leaderboard it lost about 0.00007.

## How short can the candidate list get?

On the last evening the organisers said shorter candidate lists would rank higher, so this became a second score to work on.

| candidate list | per business | public change |
|:---|---:|---:|
| everything the four searches find | 54.8 | |
| pruner, keeping probabilities from 0.03 | 5.47 | none to three decimals |
| pruner, keeping probabilities from 0.01, with the first rescue pass | 6.34 | +0.00017 |
| the same, with the second rescue pass | 6.35 | +0.00067 |
| strict filter before the language models | 4.65 | −0.00005 |
| **gentle filter before the language models (final)** | **4.91** | **−0.00001** |

Both filters are compared with the 6.35 list.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/dark/frontier.png">
  <img src="../assets/light/frontier.png" width="640" alt="Validation score lost against candidates left per test business, for the US and India. Both curves are flat down to about 5 candidates and then fall away steeply. The chosen points are 4.36 candidates for the US and 5.08 for India, each losing about 0.00001.">
</picture>

**The 3.99 list we didn't use.** One version kept only the pairs that our first LightGBM had scored at 0.001 or more. Pairs below that can never become matches, so the answers were identical and the list was 37% shorter. But the first LightGBM and both language models had already scored all 6.35, and the dropped pairs still counted as rivals. Without them the number of rivals changes for 5% of the US and French pairs and 13% of the Indian ones, and a pipeline that really started from the short list would have lost 0.0003 to 0.0005 on validation.

## Our predictions against the leaderboard

From Saturday evening we wrote down what a change should do before uploading it. For the US and India the guess came from validation. For France it came from the made-up data.

| change | we said | our range | it did |
|:---|---:|:---:|---:|
| France with xlm-roberta | +0.0009 | −0.0008 to +0.0021 | +0.002522 |
| rival features for France | +0.00025 | +0.00016 to +0.0004 | about +0.00025 |
| pairs the pruner dropped | +0.00032 | +0.00015 to +0.00045 | about +0.00028 |
| wider candidate set | +0.00018 | +0.00004 to +0.0003 | +0.000174 |
| pairs the searches never found | +0.00063 | +0.0004 to +0.00072 | +0.000669 |
| the same for France, plus the strict filter | +0.00015 | none given | **−0.000125** |
| the gentle filter | +0.00001 | −0.00002 to +0.00005 | −0.000012 |
| France learning from its own answers | +0.00003 | −0.00006 to +0.00005 | +0.000050 |

Both big misses are French, one in each direction.

## What didn't work

On Sunday each experiment had a pass mark before it started. Tuning LightGBM had to gain 0.0001 with both halves of the held-out data agreeing. The wider name search had to find a quarter of the lost pairs for at most two extra candidates per business. Writing that down first made it easy to stop: the name search was dropped after 17 minutes.

| idea | result | our reading of it |
|:---|:---|:---|
| a third cross-encoder, e5-large | +0.00001 on validation | it had learned what xlm-roberta already knew |
| reading each pair in both orders | −0.00003 as a feature, −0.0017 averaged | the model had only ever seen one order. Reversed, its AUC fell to 0.80 |
| choosing matches by expected F0.5 | +0.00007 on Saturday. On Sunday +0.00003 on one half and −0.00003 on the other | thresholds tuned on the real score already capture this |
| slower learning rates, bigger trees, averaging seeds | +0.00005 at best | the spread between random seeds was as large as the gain |
| comparing a business's records with each other in the cross-encoder | +0.00003 | the second LightGBM already compares them |
| wider name search for lost pairs | 8.8% found for one extra candidate per business, 25.6% only with 38 | the lost US records have no address and sit among dozens of near-identical names |
| French thresholds, search depth, text cleaning | flat or worse | the model was the problem |
| the swapped-word rule for France | −0.000044 | three in four were real matches |
| MiniLM for France | no gain | it never trained on French |
| lost pairs for France | about −0.00007 | our precision estimate came from other countries |

## Things that broke

- **The portal refused our first file.** Windows had no file type registered for `.tsv`, so the browser couldn't say what it was sending.
- **We stopped our own jobs** by accident on Saturday morning.
- **The disk filled up** on Saturday afternoon, with 0.22 GB left, after a 14 GB copy made for a teammate. One MiniLM fold finished training and couldn't save. That was an hour gone. After that, every long job ran on its own and could resume from what it had saved.
- **A polars trap.** With `K = ["s1_id", "rec_id"]`, `df.select(K, "y")` in polars 1.44 turns the list into a column called `literal`. Write `df.select(*K, "y")`.
- **Two runs in one folder** deleted each other's temporary files a quarter of an hour in. The final script takes a lock.
- **Ties sort differently on Windows and Linux.** The search library sorts with the C++ standard library, and the two platforms order equal scores differently. In one US search 14.7 million of 16.6 million rows were tied with another, so a Linux run would have ranked them differently and drifted from our file. The submission carried the order of the ties.
