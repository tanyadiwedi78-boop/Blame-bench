# Phase 2: the first real number

Model: `gemini-3.1-flash-lite`. Date: 17 December 2026. Cases: the 162-case eval split from the seed-42 split, each case run once, no retries in the scored set.

What is measured: the brain reads the failing test, its output, the traceback, and five candidate functions from the same module, then names one function and the line it believes was changed. The ground truth is the function the injector mutated, and the line the mutation changed.

These cases are synthetic mutations of real code, not real historical bugs. A model that has seen these repos in training could have an edge, so this is accuracy on an injected benchmark, not proof that the model can diagnose a real bug.

## Overall

| metric | model | 95% interval | baseline on the same cases |
| --- | --- | --- | --- |
| top-1 function | 0.7407 | [0.6682, 0.8021] | always-first-candidate 0.0000, always-most-common function 0.0309, chance among five candidates 0.2 |
| line number, headline | 0.4074 | [0.3347, 0.4844] | none computed |
| line text, strict (quoted the pre-fix line) | 0.1358 | [0.0914, 0.1971] | none computed |
| cause category | 0.5741 | [0.4971, 0.6476] | always-most-common category 0.3210 |
| change type | 0.5741 | [0.4971, 0.6476] | none computed |
| valid JSON | 1.0000 | [0.9768, 1.0000] | none |

The line numbers here are the corrected ones, computed after the scoring defect described in docs/phase3_analysis.md was found. The 0.2531 first reported for the line was the old rule comparing the answer with text that is not in the prompt, and it is retired.

File match is not reported: every candidate in a case comes from the same module, so any answer matches the file, and the baseline is 1.0 by construction.

162 of 162 cases answered. 0 errored, 0 timed out, 0 unparseable.

## Per kind

| kind | n | function | line | category | change type |
| --- | --- | --- | --- | --- | --- |
| wrong_variable | 52 | 0.8269 | 0.5385 | 0.6731 | 0.6731 |
| remove_return | 48 | 0.6042 | 0.0000 | 0.6875 | 0.6875 |
| invert_condition | 32 | 0.6562 | 0.0000 | 0.1562 | 0.1562 |
| swap_operator | 15 | 1.0000 | 0.8000 | 0.8000 | 0.8000 |
| wrong_constant | 10 | 0.8000 | 0.1000 | 0.5000 | 0.5000 |
| flip_comparison | 5 | 0.8000 | 0.0000 | 0.6000 | 0.6000 |

Underpowered, reported for completeness and not as results: `swap_operator` (15 eval cases), `wrong_constant` (10), `flip_comparison` (5). The other three clear the 30-case floor.

## Per repo

| repo | n | function | category |
| --- | --- | --- | --- |
| Blamegate-agent | 32 | 0.7812 | 0.5625 |
| boltons | 62 | 0.7581 | 0.5323 |
| tabulate | 32 | 0.7500 | 0.5625 |
| toolz | 36 | 0.6667 | 0.6667 |

## Does it read the diff, or just the traceback

Tested by asking whether the model gives an identical answer to two different mutations of the same function.

- 53 functions in the eval split have two or more cases.
- Pairs of cases from the same function with different mutation kinds: 170.
- Of those, 17 (10%) drew an identical answer (same cause and same evidence line).
- Across all 13,041 pairs in the run, only 19 (0.15%) had an identical full answer.

So the model is not repeating a canned answer: the identical answers in the smoke test were not a pattern at scale. It does show a 10% same-function duplication rate, which is the number to watch when the prompt changes in Phase 3.

## What the number does not say

- It does not say the model found the cause. The line metric is called "matches the changed line" because a changed line is not proof of the causal line.
- It does not transfer to real bugs yet. Phase 6 is where real reverted fix commits get scored.
- Three kinds are underpowered, so any story about them is a story about 5 to 15 cases.
