# TailSFT on nanochat d24: the filter made GSM8K worse

> These runs predate the change to weight gradients by retained target tokens.
> The trainer gave each microbatch equal weight even when target counts differed.
> The scores below describe the original runs. A new training run is needed to
> measure the effect of the change.

Dropping the 25% most improved examples in each micro-batch lowered GSM8K pass@16 from 22.9% to 19.3%. That is 3.6 points down, with a 95% interval of 2.0 to 5.3 points. All three seeds moved the same way.

Follow-up runs, described below, compared other ways of dropping examples. None of them beat plain SFT. Dropping a random 25% also hurt, by 1.6 points over six seeds, but less than the filter did.

The idea comes from TailSFT (arXiv 2608.25756). The paper reports a gain of about 2.1 points in pass@16 on MBPP+ with OLMo-3 7B and the same 25% drop.

## Setup

- Model: nanochat d24, 910M parameters, base step 820230.
- Data: GSM8K main train, 7,473 examples, 934 steps of 32 conversations (4 epochs).
- Filter: record each example's loss before training. In each micro-batch of 16, drop the 4 examples whose loss has fallen furthest from that start.
- Control: the same code path with the drop fraction set to 0.
- Seeds: 42, 43 and 44 in both arms.
- Test: all 1,319 GSM8K test problems, 16 samples each, temperature 1.0.
- Rule set before the results: call it a gain only if the 95% interval for the pass@16 difference is above zero and all three seed pairs improve.

## Results

| Metric | Plain SFT | 25% filter | Difference (95% interval) |
|---|---|---|---|
| pass@1 | 2.03% | 1.53% | -0.50 points (-0.67 to -0.34) |
| pass@16 | 22.87% | 19.26% | -3.61 points (-5.26 to -2.02) |
| Mean loss on correct answers | 0.970 | 0.968 | -0.002 (-0.005 to +0.001) |

| Seed | Plain pass@16 | Filter pass@16 | Difference |
|---|---|---|---|
| 42 | 22.74% | 18.95% | -3.79 points |
| 43 | 23.12% | 18.73% | -4.40 points |
| 44 | 22.74% | 20.09% | -2.65 points |

The intervals resample test problems and do not cover the spread between training seeds. A separate t interval over the three seed differences gives -5.8 to -1.4 points, so the sign holds there too.

## What the filter dropped

The filter kept hitting the same examples. About 59% of the training set was never dropped, and about 11% was dropped in all four epochs. In every seed, the same 1,129 examples (15%) were dropped at least three times out of four. In practice the model trained on a smaller set.

That may explain the loss, because this model is weak at GSM8K and could still have been learning from those examples. These six runs do not test that explanation. The random control at the end of this note was run to check it.

## Limits

- One model, one dataset, one drop fraction and one learning rate. This is not a replication of the paper, which used a 7B model and code problems.
- pass@1 is about 2%, so the model solves few problems on a single try.
- The filtered arm took the same number of steps on 25% fewer examples per step.
- The original d24 tokenizer was missing. A rebuilt one was used in both arms. It scores 0.94 bits per byte against 0.92 for the original.

## Reproduce

`tools/tail_sft_modal.py` runs the trainings on Modal. Its `control` entrypoint runs the random arm. `tools/tail_compare.py <folder>` prints the tables from the score files, and `--baseline` and `--treatment` pick the two arms.

## Random control: rule set before the runs

A third arm drops a random 25% of each micro-batch, with the same seeds, steps and test. It was planned after the result above and this section was written before the control runs started.

- If random beats the filter (95% interval for pass@16 above zero, all three seeds up), the filter's choice of examples did some of the harm.
- If random also loses to plain SFT (interval below zero, all three seeds down), training on fewer examples per step did some of the harm.
- Both can be true. If neither holds, the control does not settle the question.

The random arm picks new rows every time, while the filter kept dropping the same ones. So a win for random would not separate a bad choice of examples from never seeing some of them.

## Random control: result

Random dropping beat the filter by 2.3 points of pass@16, and all three seeds moved the same way. By the rule above, the filter's choice of examples did some of the harm.

| Comparison, pass@16 | Difference (95% interval) | Seeds 42, 43, 44 | Rule |
|---|---|---|---|
| Random (21.53%) minus filter (19.26%) | +2.27 points (+0.61 to +3.89) | +1.36, +2.73, +2.73 | Met |
| Random (21.53%) minus plain (22.87%) | -1.34 points (-2.96 to +0.28) | -2.43, -1.67, +0.08 | Not met |

The second row does not settle whether fewer examples per step also hurt. Random dropping scored lower on average, but the interval includes zero and seed 44 did not fall. On pass@1, which the rule does not use, random scored 1.79% against 2.03% for plain SFT (difference -0.24 points, interval -0.39 to -0.09).

A t interval over the three seed differences gives +0.3 to +4.2 points for random against the filter, and -4.5 to +1.9 points for random against plain.

Mean loss on correct answers was lowest in the random arm, at 0.929 against 0.970 for plain SFT and 0.968 for the filter. That lower loss did not turn into more solved problems.

Both arms dropped 25% of examples overall. No example was dropped three or more times in all three random seeds, against 1,129 for the filter. So the control cannot say whether the filter dropped the wrong examples, or whether dropping the same ones again and again was the problem.

The random runs used a different Modal workspace from the first six, on the same GPU type (L4). The base model gave identical losses in both workspaces on a 50-problem check.

## Which examples the filter dropped

Mostly the ones with short answers. The table splits the training set into five equal groups by answer length and averages the drop rate over the three seeds.

| Answer length | Average characters | Dropped by the filter |
|---|---|---|
| Shortest fifth | 120 | 67.6% |
| Second | 184 | 35.8% |
| Third | 243 | 16.2% |
| Fourth | 320 | 4.4% |
| Longest fifth | 491 | 0.8% |

Short answers start with a higher loss per token, so they have more room to improve. The 1,129 examples dropped at least three times in every seed started at a mean loss of 4.43, against 3.11 for the 3,846 that no seed ever dropped.

The filter removed only 14.6% of the answer text, while random dropping removed 25%. So the amount of text removed does not explain why the filter did worse than random.

## Fixed random control: rule set before the runs

This arm separates the two explanations the random control left open. Each training example gets one random score at the start, and every micro-batch of 16 drops the 4 lowest scores. So the same examples keep being dropped, as with the filter, but the choice is random. A simulation of four epochs gives a similar pattern to the filter: 64% of examples never dropped against 60%, and 15% dropped all four times against 11%. Seeds, steps and test stay the same.

This section was written before the runs started.

- If fixed random beats the filter (95% interval for pass@16 above zero, all three seeds up), which examples the filter dropped did some of the harm, even with the repetition matched.
- If fixed random loses to fresh random (interval below zero, all three seeds down), dropping the same examples again and again did some of the harm.
- Both can be true. If neither holds, this arm does not settle the question.

## Fixed random control: result

Fixed random dropping beat the filter by 2.7 points of pass@16. By the rule above, which examples the filter dropped did some of the harm, even with similar repetition.

| Comparison, pass@16 | Difference (95% interval) | Seeds 42, 43, 44 | Rule |
|---|---|---|---|
| Fixed random (21.99%) minus filter (19.26%) | +2.73 points (+1.09 to +4.32) | +4.09, +2.58, +1.52 | Met |
| Fixed random (21.99%) minus fresh random (21.53%) | +0.45 points (-1.14 to +2.02) | +2.73, -0.15, -1.21 | Not met |

The second row gives no sign that dropping the same examples again and again did harm, but the interval is wide enough to hide a loss of about one point.

A t interval over the three seed differences gives -0.5 to +6.0 points for fixed random against the filter. It includes zero, so three seeds alone are a weak basis for the size of that gap.

Against plain SFT, fixed random scored 0.88 points lower (interval -2.45 to +0.68), which is no clear difference.

The runs matched the plan. Each seed dropped 25% of examples, left 64% never dropped, and dropped about 15% all four times. The filter differs in one way that this arm does not copy: it picked nearly the same examples in every seed, while each seed here drew its own.

## Gentler filters and more seeds: rules set before the runs

This section was written before these runs started, and before the fixed random scores were known.

**Gentler filters.** Two new arms use the filter's own ranking with seeds 42, 43 and 44. Each is compared with plain SFT.

- Light: drop 2 of every 16 examples (12.5%) for the whole run. A 10% setting would round to the same 2 of 16.
- Late: drop 4 of every 16 examples, but only from step 702, the start of the fourth epoch. The learning rate is already falling by then.

An arm counts as a gain if the 95% interval for pass@16 is above zero and all three seeds are up. It counts as harmful if the interval is below zero and all three seeds are down. Anything else is no clear difference. Two arms give two chances of a lucky win, so a gain must repeat on new seeds before it is reported as one.

**More seeds.** Plain SFT and fresh random dropping each get seeds 45, 46 and 47, for six seeds per arm. Seed 44 did not fall in the first three, so the old rule of every seed moving the same way can no longer be met. The new rule is that random dropping hurts if two intervals are both below zero: the 95% interval over test problems with all six seeds, and a 95% t interval over the six seed differences. The first three seeds were already known when this rule was set, so the three new seeds are also reported alone.

## Gentler filters: result

Neither gentler filter beat plain SFT. By the rule above, both are no clear difference.

| Arm, pass@16 | Minus plain (22.87%), 95% interval | Seeds 42, 43, 44 | t interval over seeds | Rule |
|---|---|---|---|---|
| Light (21.56%) | -1.31 points (-2.86 to +0.23) | -1.29, -0.83, -1.82 | -2.5 to -0.1 | No clear difference |
| Late (21.73%) | -1.14 points (-2.75 to +0.45) | -2.88, +0.23, -0.76 | -5.1 to +2.8 | No clear difference |

The light arm leans towards harm. All three seeds fell, and its pass@1 was 1.76% against 2.03% (difference -0.27 points, interval -0.43 to -0.12). The rule uses the pass@16 interval, which includes zero.

Both arms scored above the full 25% filter, by 2.3 points for light (+0.7 to +3.9) and 2.5 points for late (+0.8 to +4.1), with all three seeds up. The rules did not plan for that comparison, and both t intervals over seeds include zero.

The runs matched the plan. Light dropped 12.5% of examples over the run. Late dropped 6.2%, all in the fourth epoch.

## More seeds: result

Dropping a random 25% of each micro-batch hurts. Over six seeds it lowered pass@16 from 22.64% to 21.01%, and both intervals in the rule are below zero.

| Random minus plain, pass@16 | Difference (95% interval) | t interval over seeds | Seeds down |
|---|---|---|---|
| All six seeds | -1.63 points (-2.81 to -0.44) | -2.6 to -0.7 | 5 of 6 |
| New seeds only (45, 46, 47) | -1.92 points (-3.51 to -0.28) | -3.0 to -0.9 | 3 of 3 |

The new seeds fell by 2.27, 1.44 and 2.05 points. They show the loss without help from the first three.

Random dropping again gave a lower mean loss on correct answers, 0.928 against 0.970, while solving fewer problems.

The random arm takes the same number of steps on fewer examples. These runs do not say whether longer training would close the gap.

## Where the filter lost: problems with short answers

This breakdown was made after seeing the results above, so it suggests a cause and does not prove one. It splits the 1,319 test problems by the length of the correct answer. The short group is the shortest 40% (528 problems).

| Comparison, seeds 42 to 44 | Short group, pass@16 | Other 60%, pass@16 |
|---|---|---|
| 25% filter minus plain | -6.8 points (-9.5 to -4.1) | -1.5 points (-3.4 to +0.4) |
| 25% filter minus fresh random | -4.9 points (-7.7 to -2.1) | -0.6 points (-2.6 to +1.4) |
| 25% filter minus fixed random | -5.4 points (-8.1 to -2.5) | -1.0 points (-2.9 to +1.0) |
| Light filter minus plain | -3.3 points (-6.0 to -0.8) | 0.0 points (-1.9 to +1.9) |

About 75% of the filter's loss came from the short group. The model trained with the filter also wrote answers 7.3 tokens longer there than the plain model did, and 1.0 token shorter elsewhere. Short training answers are the ones the filter dropped most, so it may have taught the model less about short solutions.

Easy problems have more room to fall, because plain SFT solves 32.6% of the short group against 16.4% of the rest. That alone does not explain the gap to the two random arms.

## Two tests of the causes: rules set before the runs

This section was written before these runs started. Both arms use seeds 42, 43 and 44.

**Length-balanced filter.** Each micro-batch of 16 is sorted by answer length and cut into four groups of 4. The example that improved most in each group is dropped. It still drops 25%, with the filter's own ranking, but no longer mostly short answers. A simulation puts the drop rate at 30% for the shortest fifth and 23% for the longest, against 70% and 1% for the original filter.

- If balanced beats the original filter on pass@16 (95% interval above zero, all three seeds up), dropping mostly short answers did some of the harm.
- If that holds and the gain is larger in the short group than in the rest (95% interval for the gap above zero), the breakdown above is confirmed.
- Balanced is also compared with fresh random and with plain, for scale. A win over plain would need new seeds before it is reported as a gain.

**Longer random drop.** Fresh random dropping runs for 1,245 steps in place of 934, so it trains on about as many examples as plain SFT. The learning rate schedule stretches with it.

- If longer random beats fresh random on pass@16 (95% interval above zero, all three seeds up), seeing fewer examples did some of the harm.
- If not, the test does not settle the question. The loss to recover is only about 1.6 points, and three seeds have roughly even odds of detecting that.
- pass@1 is reported next to it because it separated random from plain more clearly. It does not decide the rule.

## Two tests of the causes: result

All six runs finished on 27 December 2026 and were scored on all 1,319 problems.

| Arm, mean of seeds 42 to 44 | pass@16 | pass@1 |
|---|---|---|
| 25% filter | 19.26% | 1.53% |
| Length-balanced filter | 20.67% | 1.72% |
| Fresh random, 934 steps | 21.53% | 1.79% |
| Plain SFT, 934 steps | 22.87% | 2.03% |
| Fresh random, 1,245 steps | 23.96% | 2.26% |

| Comparison, pass@16 | Difference | 95% interval | Seeds 42, 43, 44 | Rule |
|---|---|---|---|---|
| Balanced minus 25% filter | +1.42 points | -0.10 to +2.93 | +0.23, +2.58, +1.44 | not met |
| Longer random minus fresh random | +2.43 points | +0.81 to +4.04 | +1.90, +4.17, +1.21 | met |
| Balanced minus fresh random | -0.86 points | -2.43 to +0.76 | -1.14, -0.15, -1.29 | for scale |
| Balanced minus plain | -2.20 points | -3.84 to -0.61 | -3.56, -1.82, -1.21 | for scale |
| Longer random minus plain | +1.09 points | -0.48 to +2.68 | -0.53, +2.50, +1.29 | for scale |

**Length balance: not shown.** All three seeds went up, but the interval just includes zero, so the first rule is not met. The second rule depends on the first, so the short-answer breakdown is not confirmed either. The numbers lean the way the breakdown predicts. The gain was 3.28 points in the short group (+0.57 to +5.93) and 0.17 in the rest (-1.60 to +1.94), with a gap of 3.11 (-0.07 to +6.25). pass@1 also rose by 0.20 points (+0.06 to +0.33), which does not decide the rule. The balanced filter still dropped 33% of the shortest fifth and 17% of the longest.

**Less training: some of the harm.** Random dropping for a third more steps recovered the loss, so the rule is met. The longer runs train on about as many examples as plain SFT, and they also make a third more optimizer updates. This test cannot tell those two apart.

Longer random is not a win over plain. Its pass@16 interval includes zero and seed 42 went down. pass@1 was higher by 0.23 points (+0.07 to +0.39), but plain SFT was never run for 1,245 steps, so extra steps alone could explain that.

Mean loss on the correct answers was worse with longer training, 1.054 against 0.970 for plain and 0.929 for fresh random. So the longer runs solved more problems while giving the reference answers less probability.

The intervals above resample problems and do not cover the variation between seeds. An interval over the three seeds is wider and includes zero for both rule comparisons (-1.5 to +4.3 for balanced minus filter, -1.4 to +6.3 for longer minus fresh random).

Seed 43 of the longer arm restarted after its first training finished and before any score was saved. The result uses the second training, which is the only one with scores. Both trainings dropped each example the same number of times. The six runs cost $12.31, including that restart.

## Longer plain SFT: rules set before the runs

This section was written before these runs started. Plain SFT runs for 1,245 steps with seeds 42, 43 and 44, the same length as the longer random runs. It sees about a third more examples than they do. Both comparisons use pass@16.

- If longer plain beats plain at 934 steps (95% interval above zero, all three seeds up), more training helps on its own.
- If longer random beats longer plain (95% interval above zero, all three seeds up), random dropping helped at equal steps. That would need new seeds before it is reported as a gain.
- If longer plain beats longer random by the same test, random dropping still hurts at equal steps.
- Any other outcome is no clear difference. Three seeds detect a gap of about 2.3 points four times in five, so a smaller one can be missed.
- pass@1 is reported next to it and does not decide the rule.

## Longer plain SFT: result

All three runs finished on 27 December 2026 and were scored on all 1,319 problems. They cost $5.91.

| Arm, mean of seeds 42 to 44 | pass@16 | pass@1 | Mean loss on correct answers |
|---|---|---|---|
| Plain SFT, 934 steps | 22.87% | 2.03% | 0.970 |
| Fresh random, 1,245 steps | 23.96% | 2.26% | 1.054 |
| Plain SFT, 1,245 steps | 24.67% | 2.40% | 1.196 |

| Comparison, pass@16 | Difference | 95% interval | Seeds 42, 43, 44 | Rule |
|---|---|---|---|---|
| Longer plain minus plain | +1.79 points | +0.25 to +3.34 | +1.06, +1.97, +2.35 | met |
| Longer random minus longer plain | -0.71 points | -2.30 to +0.89 | -1.59, +0.53, -1.06 | no clear difference |

More training helps on its own. An interval over the three seeds also stays above zero (+0.15 to +3.44), and pass@1 rose by 0.37 points (+0.21 to +0.54).

At equal steps, random dropping showed no gain. Its 1.09-point lead over plain at 934 steps needs no explanation beyond the extra steps. Three seeds cannot rule out a small harm.

Loss on the correct answers got worse with longer training while pass@16 improved, so that loss is a poor guide to when to stop here. These runs do not show where the gains end.
