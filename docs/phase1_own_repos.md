# Phase 1: injected cases

Date: 17 December 2026. Every repo was cloned to my own space, pinned to a commit, and injected there. No working tree was touched.

## What these cases are, and are not

These are synthetic mutations of real code: a real function in a real repo, edited one line at a time by a script, with the failing test kept as the ground truth. They are not real historical bugs, and a model that has seen these repos in training could have an edge, so no number from this set is described as proof that a model can diagnose real bugs.

## Repos that passed intake, with the commit and the license

| repo | commit | license | modules | functions in the 4-60 line window | suite | mutants tried | cases kept |
| --- | --- | --- | --- | --- | --- | --- | --- |
| toolz | 451af60 | LICENSE.txt, BSD | 20 | 96 | 0.5s | 576 | 234 |
| boltons | d31d821 | LICENSE, BSD | 34 | 161 | 2.7s | 966 | 279 |
| tabulate | 268615a | LICENSE, MIT | 5 | 60 | 1.9s | 360 | 158 |
| Blamegate-agent | 733c87c | LICENSE, MIT | 15 | 55 | 6.7s | 318 | 109 |
| total | | | | | | 2,220 | 780 |

## Repos the gate rejected, and why

| repo | check that failed |
| --- | --- |
| humanize | no license file, only 26 functions in the window, suite needs deps |
| cachetools | 23 functions in the window |
| sortedcontainers | 1 function in the window, everything is a class method |
| validators | 34 real failures on Python 3.10 in its own slug tests, so not green |
| packaging | 200 functions and a 1.4s suite, but not green even after installing hypothesis |
| click | requires Python 3.11, the box has 3.10 |
| semver | 27 functions, 4 suite failures |
| python-slugify | 19 functions |
| more-itertools | passes, but a 13.9s suite makes it 3.3 hours for about 290 cases, so it was left out on purpose |

The gate is the reason the numbers above can be trusted: a repo only counts if it has a license, a green suite, and enough module-level functions to mutate.

## Funnel and timing

- 2,220 mutants tried, 780 cases kept (35%).
- About 75 minutes of machine time in total on one core, in chunks, dominated by the per-mutant test suite.
- Rejected mutants: no node to mutate for that kind, or the suite stayed green, or the mutation hung the suite (capped at 40s per run and recorded as `timeout`).

## Split, seed 42, 80/20 by function

618 train, 162 eval, 297 distinct functions.

| kind | train | eval | reaches the 30 floor |
| --- | --- | --- | --- |
| wrong_variable | 205 | 52 | yes |
| remove_return | 183 | 48 | yes |
| invert_condition | 127 | 32 | yes |
| swap_operator | 42 | 15 | no, 15 more needed |
| wrong_constant | 51 | 10 | no, 20 more needed |
| flip_comparison | 10 | 5 | no, 25 more needed |

Three kinds reach the floor and three do not. The short ones are short because the mutator rarely finds a node to edit for them, not because the split is unfair. The floor is not lowered to make the report pass.

## Brain model, checked on 17 December 2026

The repo default was `gemini-3.8-flash`. On this date it answered with HTTP 503 "high demand", then timed out twice on the same prompt (50s and 85s), so it cannot be used for a run.

- Default now: `gemini-3.1-flash-lite`, which answered in about 2 to 9 seconds.
- Fallback order, tested the same day: `gemini-3.1-flash-lite`, then `gemini-3.5-flash-lite` (answered). `gemini-2.5-flash-lite` returns 404 on the OpenAI-compatible endpoint even though it is listed, and `gemini-3.8-flash` is unavailable.
- Every results page now prints the model id and the date, because a free-tier model can be withdrawn and the number has to stay readable later.
