<p><img src="assets/sign.png" width="720" alt="A blue enamel street sign: Same name, two doors down. Matching 1.7 million businesses to 10 million messy records."></p>

This is what team HPC!! from IIIT Allahabad built for the [Amazon ML Challenge 2026](https://unstop.com/hackathons/crp-amazon-ml-challenge-2026-amazon-1743604), a 72-hour contest on working out which business records belong together.

| Public score | 0.9909 (macro F0.5), 22nd on the public leaderboard |
|:---|:---|
| Final result | Top 100 ([official list](https://docs.google.com/spreadsheets/d/e/2PACX-1vQDMSduegekOef-4HZUTZcV-OVzn-3jymCVab6Xeuw5W934u25dSbetTJ65ikoWUxmIPraEakUYZ8QH/pubhtml), published without ranks) |
| Shortlist | 4.9 candidate records per business, out of 10 million |
| Final run | 73 minutes on one desktop CPU, once the language models have scored the pairs |

In a hurry? Look at the next picture, then read [why we uploaded a 0.842](#the-0842-was-on-purpose). For everything else there's [how it works](docs/how-it-works.md), [experiments](docs/experiments.md), [the worklog](docs/worklog.md) and [the code](solution/README.md).

## The problem

You get a clean list of 1.7 million businesses and 10 million messy records from two other sources. For each business, find its records. On average there are three or four. About one business in eighteen has none.

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/dark/puzzle.png">
  <img src="assets/light/puzzle.png" width="640" alt="Which of these records are the same business as Kaveri Traders, 14 Mill Road, Pune? Kaveri Traders at number 16: not the same. KAVERI TRADRES PVT LTD at 14 MILL RD: same. The name in Devanagari at number 14: same. Kaveri Traders Group at number 19: not the same. kaveritraders.com with no address: same.">
</picture></p>

Three of those five are the same shop, and they are the three that look wrong.

The real data is like that too. A business's own records come with typos, short forms, other scripts and missing addresses. The records that belong to nobody are often tidy copies. In the US training data, 52% of them carry a real business's name, or that name plus one extra word, at a house number 1 to 21 higher on the same street.

Two more things shaped what we built:

- **A wrong match costs more than a missed one.** The score is F0.5, worked out for each business and then averaged. For a business with three records, missing one costs 9 points out of 100. Adding one that isn't theirs costs 21.
- **France has no answers.** It is 15% of the test set, and the training data has no French businesses at all.

## How the score moved

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/dark/journey.png">
  <img src="assets/light/journey.png" width="640" alt="Public score after each step. First baseline 0.951. Better search and a two-stage model 0.975. France left blank on purpose 0.842. A model trained on synthetic France 0.978. MiniLM reads every pair 0.9841. xlm-roberta-large reads them too 0.9863. The same reader on France 0.9888. Ask who else claims the record 0.9895. Wider candidates and two rescue passes 0.9909. Fewer candidates and France self-training 0.9909.">
</picture></p>

### The 0.842 was on purpose

On Friday we were at 0.975 and couldn't tell how much of the missing 2.5 points came from France, because we had no French answers to check against. So we took the same file, emptied every French row and uploaded that.

It scored 0.842. The 13.3 points it lost are what our French answers had been earning. Allowing for the few French businesses that really have no records, that put France at about 0.935. Our own validation said 0.984 for the US and India.

Now we knew where to work. Stricter thresholds for France made things slightly worse. What helped was building a France we knew the answers to. We took the names and addresses of the French businesses in the unlabelled test file and gave each one damaged copies, lookalikes and strangers, at rates measured on the US and Indian training data. A model trained on that took us to 0.978. Later, once our larger language model had read French pairs too, France alone moved us from 0.9863 to 0.9888. Altogether, about a third of everything we gained after that Friday came from France.

The rest of that story is in [experiments](docs/experiments.md#france-from-a-blank-to-a-model).

## How it works

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/dark/road.png">
  <img src="assets/light/road.png" width="640" alt="The pipeline drawn as a road that narrows. Four searches leave 55 candidates per business. A pruner leaves 6.3. A cheap filter, for the US and India only, leaves 4.9. Two cross-encoders read the text, a first LightGBM scores each pair, then each record is checked for rival claims, a second LightGBM scores the pair again, and thresholds decide. 3.4 matches per business remain, 5,840,717 in total. Two side streets rescue pairs that the pruner dropped and pairs that the searches never found.">
</picture></p>

Each step costs more per pair than the one before and has fewer pairs to look at. By the time the language models read anything, about five candidates are left per business.

[How it works](docs/how-it-works.md) goes through every step. [The guide to the code](solution/README.md) says which file does what.

## Ideas we'd use again

### Ask who else wants the record

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/dark/claims.png">
  <img src="assets/light/claims.png" width="640" alt="A record reads KAVERI TRADE HSE, MILL RD, PUNE, with no house number. Kaveri Traders at number 14 scores 0.62 for it, good enough on its own. Kaveri Trade House at number 16 scores 0.97. Number 14's best rival is 0.35 ahead, so it lets the record go. Number 16 keeps it.">
</picture></p>

A record belongs to one business at most, but a matcher usually judges one pair at a time. Ours scores every pair, then goes back to each record and looks at who else claims it. The second model gets the best rival's score and the gap to it.

The gap became the feature that the second model uses most. The public score went from 0.9888 to 0.9895, which removed about 6% of what we were still getting wrong.

### Write your guess down before you upload

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/dark/forecast.png">
  <img src="assets/light/forecast.png" width="640" alt="Six changes on the last day, predicted and actual effect on the public score. Recover pairs the pruner dropped: said +0.00032, got about +0.00028. Keep a wider candidate set: said +0.00018, got +0.000174. Recover pairs the search never found: said +0.00063, got +0.000669. The same for France plus a filter: said +0.00015, got -0.000125. A gentler filter: said +0.00001, got -0.000012. Self-training on France: said +0.00003, got +0.000050.">
</picture></p>

On Sunday we wrote down what each change should do to the score before uploading it. Five came out about where we said.

The red one didn't. Finding lost pairs had just worked for the US and India, so we did the same for France and added a new filter in the same file. It should have gained 0.00015 and it lost 0.000125. Scores for different countries simply add up, so uploading the filter without the French pairs told us which part was to blame. The French pairs went.

### Count every pair you score

Around five on Sunday evening the organisers announced that smaller candidate lists would rank higher. An hour later we had a list with 3.99 candidates per business instead of 6.35, and exactly the same matches.

We didn't use it. The pairs it left out had still been scored, and those scores fed the "who else wants it" numbers, so the list would have claimed less work than the pipeline did. We trained a cheap filter that runs before the language models instead, and retrained the matcher on whatever survives. That gave 4.9 candidates per business for a loss of 0.00001. With the last French update on top, that smaller file was also our best score.

## What didn't work

| We tried | What happened |
|:---|:---|
| Thresholds, search depth and text cleaning just for France | no gain. A stricter cut for extra French matches took us from 0.975 to 0.974 |
| A rule against lookalike French names at the same address | lost 0.00004. About three quarters of the pairs it removed were right |
| A third cross-encoder, e5-large | gained 0.00001. It had learned the same things as xlm-roberta |
| Letting the cross-encoder read each pair in both orders | lost 0.00003 |
| Picking matches by expected F0.5 instead of thresholds | tried on Saturday and again on Sunday, no gain either time |
| Tuning LightGBM harder | 0.00005 at best, and the two halves of the held-out data disagreed |
| Searching wider on names to find lost pairs | found 8.8% of them for one extra candidate per business. Harsh's narrower searches later did what this couldn't |

There are more, with the numbers, in [experiments](docs/experiments.md).

## Try the trap yourself

We can't share the competition data, so this repo can't rebuild our score on its own ([what's missing and why](solution/README.md#what-isnt-here)). You can still see the problem happen. This makes up a small town with the same habits as the real data and tries three ways of matching it. It needs Python and nothing else, and takes a few seconds.

```bash
python demo/two_doors.py
```

```
How alike do they look, from 0 to 1?
  0.81  a business and its own records
  0.83  a business and a copy a few doors down

   F0.5  wrong  missed
  0.709    458     221  match whatever looks alike
  0.874    161     156  ... unless the house numbers disagree
  0.911    159      32  ... and nobody else fits the record better
```

## What's in here

| Page | What it's for |
|:---|:---|
| [How it works](docs/how-it-works.md) | the final pipeline, step by step |
| [Experiments](docs/experiments.md) | what we tried and what it scored, failures included |
| [Worklog](docs/worklog.md) | the log we kept during the contest |
| [solution/](solution/README.md) | the code we submitted, with a guide to it |
| [demo/two_doors.py](demo/two_doors.py) | the made-up town above, in one file |

## Team

Vishal Pandey, Sahil Kumar, Harsh Markam and Hridyesh Kumar, team HPC!!, IIIT Allahabad.

We used Claude Code as a coding tool during the contest.

The code is under the [MIT licence](LICENSE). The dataset belongs to the organisers and isn't included. This is our own write-up and isn't connected to Amazon.
