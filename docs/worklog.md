# Worklog

The log we kept during the contest, shortened and reworded so that someone else can follow it. The times, numbers and failures are the original ones. File hashes, folder paths, links to our own storage, tool logs and upload numbers have been taken out, and each file is called by what was in it instead of its number. Times are IST, September 2026.

"Public" is the leaderboard score. "Validation" is our own score on 441,372 held-out US and Indian businesses. A **gate** is the result an experiment had to reach, fixed before it ran.

- [First night to Friday](#first-night-to-friday)
- [Friday night](#friday-night)
- [Saturday](#saturday)
- [Saturday evening](#saturday-evening)
- [Sunday, after midnight](#sunday-after-midnight)
- [Sunday morning](#sunday-morning)
- [Sunday afternoon](#sunday-afternoon)
- [Sunday evening](#sunday-evening)
- [Monday and Tuesday: packing up](#monday-and-tuesday-packing-up)
- [Decisions we kept to](#decisions-we-kept-to)
- [Loose ends](#loose-ends)

## First night to Friday

**Rules we set ourselves:** no external data, no downloads, no new packages, and only MIT, BSD or Apache licensed libraries.

**Data.** Parsed all seven files into a cache and checked every cell against a second parser. 7,638,365 true pairs. 5.585% of businesses have no match. 26% of records belong to nobody. No true pair crosses a country border.

**Validation split.** Built three worlds that match the test set: two US halves with borrowed records from the other half, and India as it is. Five folds, fold 0 for measuring. Rejected a plain hold-out (too few records per business), copies without the density fix, and folds grouped by name (harder than the test).

**Train against test.** Within the US and within India a classifier can't tell them apart (AUC 0.4997). France is completely different (1.000). Decision: the matcher never sees the country.

**First parts.**
- Normaliser: equal names among true pairs go from 4.7% to 60%.
- Learned dictionary for Indian scripts: recall@1 of 0.9994. Unidecode left out because it's GPL.
- Search: four passes, split by state. Ceiling 0.9984 for the US and 0.9963 for India.

**Baseline.** 42 features, one LightGBM, two thresholds per country. Validation 0.9608.

**First upload failed.** The portal refused the `.tsv` because Windows had no file type for it. After a registry fix it uploaded and failed again with no error. The file was clean, so the fault was on the portal's side. The same file then scored **0.951**.

**Second version.** Better search 0.9775, 72 features 0.9810, a second model that sees all of a business's candidates **0.9842**. Public **0.975**. Validation and leaderboard moved by almost the same amount (2.34 and 2.4 points).

**The pruner.** A small model on 34 search-time features cuts 55 candidates per business to 5.47. Validation 0.98407. Public 0.975, the same to three decimals with a tenth of the candidates.

**France, first tries.** Deeper search: no. Different text cleaning: no. Thresholds just for France: flat. One owner per record: yes, kept.

**France left blank, on purpose.** Public **0.842**. So our French score is about 0.935.

**Guard.** Never strip words like *france*, *groupe*, *développement*, *participations*, *distribution*, *holding* or *international* from French names. The decoys are made with them.

## Friday night

Trained without one country at a time, the model loses 1.2 to 5.1 points on the missing country. So France's problem is that nothing French was in the training data, and thresholds won't fix that.

Wrote a generator for French records with known answers and trained the first France model on it.

## Saturday

**07:30** Where is the ceiling? No leak in ids or row order. About half of what we still lose in the US and India can't be solved: two businesses with the same name and a record with no address. In those cases the raw text points to the right owner 21% of the time, to the wrong one 26%, and ties 52%. Realistic ceiling for the US and India: about 0.99.

**08:45** Dropped our own rule against downloads. From here only the contest's rules apply.

**09:18** Stopped our running jobs by accident.

**Scores through the day**

| change | validation | public | |
|:---|---:|---:|:---|
| cut extra French matches harder | | 0.974 | worse, it removes true pairs |
| first model trained on made-up France | | 0.978 | works |
| MiniLM reads each pair | 0.98773 | 0.984121 | works |
| rule against swapped-word French names | | 0.984077 | worse by 0.000044, about 76% of what it cut was right |
| train on all 1.76 million businesses | 0.98829 | 0.984391 | works |

**Expected F0.5 instead of thresholds:** +0.00007. The decision step has nothing left to give.

**France, looked at closely.** What's left is mostly one kind of mistake: same address, one word of the name different. Added such lookalikes to the made-up data, and a feature that compares just the two different words. 0.9828 and 0.9831 on our two made-up test sets.

**Lost some time to polars.** In version 1.44, `select(K, "y")` with a list `K` turns the list into a column named `literal`. Use `select(*K, "y")`.

**15:05** Agreed on three things for the evening: bigger pretrained models, rented GPUs, and learning from unlabelled test data.

**15:37** Disk full. A 14 GB copy for a teammate plus our own outputs left 0.22 GB. One MiniLM fold couldn't save. One hour lost. From now on long jobs run detached and resume from saved files.

**Didn't help:** cross-encoder scores between a business's own records (+0.00003), MiniLM for France (it doesn't read French, AUC 0.952), bigger trees and three seeds in LightGBM (+0.00022, on the model without MiniLM).

**Next ideas, ranked:** retrain MiniLM on everything, xlm-roberta on rented GPUs, rivals for each record, one more probe for France. Our guess for where that ends: about 0.987.

## Saturday evening

**Who else wants the record?** For each record, take the first model's scores from the other businesses that have it as a candidate: the best one, the gap, the counts. The training data has more rivals per record than the test set, so hide 30% of the businesses when building the training features.
- Validation +0.00058 with 30% hidden, +0.00080 with none, +0.00041 with half.
- On the newer models it failed our strictest gate: the two US halves gained by different amounts (0.00011 to 0.00017 apart), though both gained. Took it anyway.
- Public **+0.000693**.

**MiniLM again, on all 8.07 million pairs.** Validation 0.98939.

**xlm-roberta-large on two rented H200s.** About 2,000 training pairs a second, 50 minutes to train and 30 to score. Each GPU trains on half the data and scores the other half.

| AUC | xlm-roberta-large | first MiniLM |
|:---|---:|---:|
| validation, US | 0.99872 | 0.99575 |
| validation, India | 0.99934 | 0.99734 |
| made-up France | 0.9991 | 0.95 to 0.97 |

Validation with both readers 0.98990. Public **0.986294**.

**e5-large as a third reader:** 0.98991. Our gate was +0.0001. Not used.

**Reading pairs in both orders:** −0.00003 as a feature, −0.0017 averaged. The model never saw reversed pairs in training.

**France with xlm-roberta.** 0.98590 and 0.98609 on the made-up sets. We predicted +0.0009, somewhere between −0.0008 and +0.0021. Public **0.988816**, so **+0.002522**.

**With the rival features on top:** public **0.989509**. That's where Saturday ended.

## Sunday, after midnight

**00:05** Two jobs started, each with a gate and an independent check afterwards: rival features for France, and a round of LightGBM tuning for the US and India.

**00:33** Counted what we lose before matching starts. On validation 24,705 true pairs aren't among the pruned candidates. The searches had found 12,501 of them and the pruner dropped them. The other 12,204 were never found. Packed up the data for a rescue pass.

**00:42** France with rival features passes: 0.98743 and 0.98783, about +0.0015 and +0.0017. Real French records have more rivals than any of our made-up sets (0.483 against 0.42 and 0.45 per pair), so nothing is hidden for France. Expected +0.00025.

**01:33** LightGBM tuning fails its gate. Slower learning rates, bigger trees and averaged seeds, best +0.000047, and the two halves disagree (−0.000015 and +0.000080). Nothing built. The settings have nothing left in them. The rest of the way to 0.99 has to come from France or from information the model doesn't have yet.

**About 01:55** France with rival features is up: about 0.98975, as expected. We never wrote down the exact score.

**02:05** Two more jobs: does a wider candidate set help, and can the France model learn from its own confident answers?

**03:00 to 03:40** France self-training passes both gates, barely. +0.00018 on both made-up sets, which is about the spread between random seeds. The pairs it learns from are the easy ones, so it can't move much. Expected +0.00003, between −0.00006 and +0.00005. Set aside.

**03:55** Wider candidate set, keeping pruner probabilities from 0.01 instead of 0.03: one more candidate per business brings back 62% of the true pairs the pruner had dropped. Validation +0.00036, and +0.00045 with the rival features. The model retrained on the old, narrower set gains only +0.00002, so it's the candidates that help. xlm-roberta still has to score 3.9 million new pairs, and its weights are on the rented machines.

## Sunday morning

**About 07:30** Harsh's first rescue pass arrives. It brings back pairs the pruner dropped, for only 19,931 new candidates. Held-out validation +0.00031 and +0.00033. Checked it, put it on top of the best file.

**09:26** Wider candidate set without xlm-roberta scores for the new pairs: validation +0.000405, passes.

**By 11:30** Public **0.990032**. Past 0.99.

**12:12** Went after the 12,204 pairs that the searches never found. 60% have no address on the messy side (91% in the US). Plan: search wider, on names only. Gate: find a quarter of them for at most two new candidates per business.

**12:18** Decided to rent the two H200s again, so that xlm-roberta can score the new pairs.

**12:29** Failed, stopped after 17 minutes. 8.8% found for 0.99 new candidates per business, 10.0% for 1.98, 25.6% only at 38. The US ones are records with no address, 11th to 40th in line among names that are nearly the same. The Indian ones have names too garbled to match.

## Sunday afternoon

**13:14 to 14:52** Second xlm-roberta run. Same held-out AUC as the first to five decimals. The scores of the two runs correlate at 0.99999999.

**13:44** Harsh's second rescue pass is built. It starts from the messy record and looks for its business, instead of the other way round, with a second search for records with no address and a third for rare Indian house numbers. Each keeps only what its own model scores at 0.8 or more. Held-out validation +0.00079 and +0.00081. Of 3,607 pairs it adds on validation, 97.4% are right.

**15:40** Wider candidate set with xlm-roberta: validation 0.991023. Only 0.000039 better than without it, and the interval includes zero. It's ahead on every seed and every quarter of the data, so we take it.

**About 16:20** Public **0.990206**. We had said +0.00018. It was +0.000174.

**About 16:40** Harsh's second pass on top: public **0.990875**. We had said +0.00063. It was +0.000669.

**About 17:15** The organisers post an update: the candidate file is part of the final judging, and approaches with fewer candidates per business will rank higher. We're at 6.35. New rule for ourselves: nothing gets added unless it costs less than half a percent more candidates.

## Sunday evening

**17:33 to 17:43** Our own search for lost French pairs is ready. 98.1% right on US and Indian validation data. In a sample of 60 French pairs about 95% looked right. Expected +0.00017.

**18:15** A shorter candidate file for the best answers: 3.99 per business instead of 6.35, same matches.

**18:31** Checked it, and we can't use it. The pairs it drops never become matches, but they are scored by both language models and they count as rivals in the final model. If the pipeline really started from the short list, validation would drop by 0.00031 to 0.00046. The honest number for that pipeline is 6.35. If we want fewer candidates, the cut has to come before the language models and everything after it has to be retrained.

**18:45** Started on exactly that. Gate: lose no more than 0.00005.

**19:26** Done. A cheap filter on 86 features, no language model. The matcher is retrained on what survives. Validation 0.990998 against 0.991023. 4.68 candidates per business with the French extras.

**About 20:00** Filter and French pairs together: public **0.99075**. We had said +0.00015. It was **−0.000125**. Either the filter or the French pairs did it.

**About 20:20** The same file without the French pairs: **0.990824**. So the filter costs 0.000051 and the French pairs cost about 0.00007. The French pairs are out for good. A sample of 60 and a validation set from other countries weren't enough to judge them.

**21:02** Expected F0.5 again, properly this time, with calibrated probabilities. +0.000033 on one half, −0.000032 on the other. Failed. Don't try it a third time.

**About 21:05** A gentler filter, 4.91 candidates per business: public **0.990863**. That's 0.000012 below the best with 23% fewer candidates.

**21:10** One thing left on the shelf that might help: the France model from 03:40 this morning, the one that learned from its own answers. Expected +0.00003 and slightly better than a coin flip. If it works, the short list is also our best score. If it doesn't, we lose nothing.

**About 21:15** Public **0.990913**. Final.

**23:59** Leaderboard closes.

## Monday and Tuesday: packing up

**Mon 21:25** First version of the final zip. Reviewed it and started again. The build script needed three files that weren't in the zip. There were about 506 files, many of them logs and dead experiments, and about 109 had paths that only existed on one computer. And it didn't say that we had trained on unlabelled test data.

**Tue 02:35** The whole final run works in an empty folder, from the organisers' raw files plus our saved models and scores. Both output files come out identical to what we uploaded, byte for byte.

**Tue 03:01** Reordered it so that the filter runs before the language models' scores are read. The candidate file is now exactly what the matcher scores. Same bytes out.

**Tue 07:40** Unpacked the zip somewhere else and ran it from there. 70 minutes, identical.

**Tue 08:00** A review for Linux finds a real problem. The search library sorts ties differently there, 14.7 million of 16.6 million US rows in one search are ties, and the run would stop after an hour. Fixed by shipping the order of the ties.

**Tue about 08:10** A test run on a rented machine died after 15 minutes. Two runs were going in the same folder, and the second had deleted the first one's temporary files. Added a lock.

**Tue 10:50** Final zip. One more complete run from a fresh copy: 73 minutes and 7 seconds, 17.6 GB of memory at the peak, identical. Never tested end to end on Linux.

## Decisions we kept to

1. Train on folds 1 to 4 only. Fold 0 is for measuring, and only thresholds may look at it.
2. A change is adopted when the leaderboard confirms it.
3. Changes to France and changes to the US and India add up, so change one at a time and the leaderboard tells you which did what.
4. Public differences under 0.00005 mean nothing. The final ranking uses another part of the test set.
5. The candidate file lists every pair the matcher scored.

## Loose ends

- The reverse search in Harsh's second pass scored 190,721 pairs with a model that uses MiniLM, and only the pairs it kept are in the candidate file. We don't have the full list. The submission says so.
- About 800 French acronym matches fall outside the pruned candidates.
- xlm-roberta's fine-tuned weights stayed on the rented machines. Only its scores came back.
