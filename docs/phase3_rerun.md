# Phase 3: the re-run after the one prompt change

Model `gemini-3.1-flash-lite`, same 162 eval cases, same seed-42 split, one change to the prompt (rules 6 to 8, requiring the evidence line to be quoted from the code the model is shown). Date 17 December 2026.

## The change made things slightly worse

| metric | before | after | movement |
| --- | --- | --- | --- |
| top-1 function | 0.7407 | 0.7099 | -0.0308 |
| evidence line, corrected rule (quoted the pre-fix line) | 0.1358 | 0.1111 | -0.0247 |
| evidence line, old rule (quoted the post-edit line) | 0.2531 | 0.2531 | 0.0000 |
| cause category | 0.5741 | 0.5494 | -0.0247 |
| change type | 0.5741 | 0.5494 | -0.0247 |
| valid JSON | 1.0000 | 1.0000 | 0.0000 |
| answers quoting a line that exists in the source | 0.7284 | 0.7284 | 0.0000 |

Both runs are scored under both rules, so the measurement effect is separate from the prompt effect: the old rule gives 0.2531 in both runs because in both runs the 41 old-rule hits are traceback copies of the post-edit line, and the corrected rule is the number to read.

## Per kind, corrected rule

| kind | n | function before | function after | line before | line after | category before | category after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wrong_variable | 52 | 0.8269 | 0.7692 | 0.0385 | 0.0385 | 0.6731 | 0.6538 |
| remove_return | 48 | 0.6042 | 0.5625 | 0.2292 | 0.1250 | 0.6875 | 0.6667 |
| invert_condition | 32 | 0.6562 | 0.6562 | 0.1250 | 0.1250 | 0.1562 | 0.1250 |
| swap_operator (underpowered) | 15 | 1.0000 | 1.0000 | 0.0000 | 0.0667 | 0.8000 | 0.8000 |
| wrong_constant (underpowered) | 10 | 0.8000 | 0.8000 | 0.3000 | 0.3000 | 0.5000 | 0.6000 |
| flip_comparison (underpowered) | 5 | 0.8000 | 0.8000 | 0.4000 | 0.4000 | 0.6000 | 0.2000 |

The three underpowered kinds stay marked: swap_operator 15, wrong_constant 10, flip_comparison 5.

## Duplicate-answer rate

Unchanged: 170 same-function pairs with different mutation kinds, 17 identical answers, 10%, in both runs.

## Predictions I made that did not come true

1. I predicted the evidence line would rise from 0.1358 toward 0.4074, the level the right line number already reached. It fell to 0.1111.
2. I predicted the biggest gain on swap_operator and wrong_variable, the two kinds that write the repair. swap_operator moved 0.0000 to 0.0667 on one case, and wrong_variable did not move at all.
3. I predicted the rate of lines that exist nowhere in the source would fall. It did not move: 0.2716 before, 0.2716 after. The rule asking for a verbatim quote changed nothing about how often the model invents one.
4. I predicted category accuracy might fall as attention moved to the quote. It did fall, by 0.0247, so that one held, and it is the cost with no matching gain.

The honest reading: the model already understood the instruction and does not comply with it, so restating the rule more firmly was not the lever. The next lever is not prompt wording, it is either a format the model cannot fake (ask for a line number only, and score that) or a checkable step where it copies the line before naming a cause.

## What was not changed

No revert. The prompt still carries rules 6 to 8, the corrected scorer stays, and nothing else moved. The next change waits for a decision.
