# Phase 3: the re-run after the one prompt change

Model `gemini-3.1-flash-lite`, same 162 eval cases, same seed-42 split, one change to the prompt (rules 6 to 8, requiring the evidence line to be quoted from the code the model is shown). Date 17 December 2026.

## The headline: no measurable difference

The single prompt change was preregistered (committed as its own change before the run existed, on top of the corrected scorer) and it produced no measurable movement. Every difference below is well inside the 95% interval, and a paired exact test on the same 162 cases does not separate the two runs.

| metric | before | 95% interval | after | 95% interval | difference | paired exact p |
| --- | --- | --- | --- | --- | --- | --- |
| top-1 function | 0.7407 | [0.6682, 0.8021] | 0.7099 | [0.6358, 0.7743] | -0.0309 | 0.36 |
| line number (headline) | 0.4074 | [0.3347, 0.4844] | 0.3704 | [0.2998, 0.4469] | -0.0370 | 0.18 |
| line text, strict (quoted the pre-fix line) | 0.1358 | [0.0914, 0.1971] | 0.1111 | [0.0714, 0.1688] | -0.0247 | 0.29 |
| cause category | 0.5741 | [0.4971, 0.6476] | 0.5494 | [0.4725, 0.6240] | -0.0247 | 0.42 |
| change type | 0.5741 | [0.4971, 0.6476] | 0.5494 | [0.4725, 0.6240] | -0.0247 | 0.42 |
| valid JSON | 1.0000 | [0.9768, 1.0000] | 1.0000 | [0.9768, 1.0000] | 0.0000 | 1.00 |

The paired test is the exact two-sided binomial on the discordant pairs, because both runs answered the same cases. For the function metric, 12 cases were right before and wrong after, 7 were wrong before and right after, p = 0.36.

An earlier version of this file called the change "slightly worse". That was wrong: a 3-point move on 162 cases is inside the noise, and with a 3.4-point standard error it should never have been read as a direction.

## Line metric: which one is the headline

- Headline: **right line number**, 0.4074 before and 0.3704 after. It is what the model can actually do from the code it is shown.
- Stricter, reported beside it: **quoted the pre-fix line exactly**, 0.1358 and 0.1111.
- Retired: comparing the quote with the post-edit line. That text is not in the prompt, and the old rule scored 0.2531 in both runs purely on answers that copied the post-edit line out of the traceback.

## Per kind, right line number

| kind | n | function before | function after | line number before | line number after |
| --- | --- | --- | --- | --- | --- |
| wrong_variable | 52 | 0.8269 | 0.7692 | 0.5962 | 0.5962 |
| remove_return | 48 | 0.6042 | 0.5625 | 0.2708 | 0.2083 |
| invert_condition | 32 | 0.6562 | 0.6562 | 0.1250 | 0.1250 |
| swap_operator (underpowered) | 15 | 1.0000 | 1.0000 | 0.8000 | 0.7333 |
| wrong_constant (underpowered) | 10 | 0.8000 | 0.8000 | 0.4000 | 0.3000 |
| flip_comparison (underpowered) | 5 | 0.8000 | 0.8000 | 0.4000 | 0.4000 |

At these sample sizes a per-kind move of one or two cases is noise; the three underpowered kinds stay marked.

## Duplicate-answer rate

Unchanged: 170 same-function pairs with different mutation kinds, 17 identical answers, 10%, in both runs.

## Predictions that did not come true

1. I predicted the strict line metric would rise from 0.1358 toward 0.4074. It did not move measurably.
2. I predicted the biggest gain on swap_operator and wrong_variable, the kinds that write the repair. Neither moved measurably.
3. I predicted the rate of lines that exist nowhere in the source would fall. It did not move at all: 0.2716 before and after. The rule asking for a verbatim quote changed nothing about how often the model invents a line.
4. The one prediction that held was that category accuracy might fall. It fell by 2.5 points, which is also inside the noise, so even the cost is not established.

## What this round is worth

A preregistered prompt change, tested once on a fixed case set, with the intervals printed and the paired test shown, that did not move the numbers. That is the finding. The model is not failing because the instruction is unclear, so firmer wording is not the lever; the next lever is a format that cannot be faked, such as asking for a line number only.

## What was not changed

No revert. The prompt still carries rules 6 to 8, the corrected scorer stays, and no further prompt wording will be tried.
