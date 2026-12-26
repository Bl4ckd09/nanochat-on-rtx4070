# TailSFT on nanochat d24: the filter made GSM8K worse

Dropping the 25% most improved examples in each micro-batch lowered GSM8K pass@16 from 22.9% to 19.3%. That is 3.6 points down, with a 95% interval of 2.0 to 5.3 points. All three seeds moved the same way.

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

That may explain the loss, because this model is weak at GSM8K and could still have been learning from those examples. This run does not test that explanation. A control that drops a random 25% would.

## Limits

- One model, one dataset, one drop fraction and one learning rate. This is not a replication of the paper, which used a 7B model and code problems.
- pass@1 is about 2%, so the model solves few problems on a single try.
- The filtered arm took the same number of steps on 25% fewer examples per step.
- The original d24 tokenizer was missing. A rebuilt one was used in both arms. It scores 0.94 bits per byte against 0.92 for the original.

## Reproduce

`tools/tail_sft_modal.py` runs the six trainings on Modal. `tools/tail_compare.py <folder>` prints the tables from the six score files.

## Random control: rule set before the runs

A third arm drops a random 25% of each micro-batch, with the same seeds, steps and test. It was planned after the result above and this section was written before the control runs started.

- If random beats the filter (95% interval for pass@16 above zero, all three seeds up), the filter's choice of examples did some of the harm.
- If random also loses to plain SFT (interval below zero, all three seeds down), training on fewer examples per step did some of the harm.
- Both can be true. If neither holds, the control does not settle the question.

The random arm picks new rows every time, while the filter kept dropping the same ones. So a win for random would not separate a bad choice of examples from never seeing some of them.
