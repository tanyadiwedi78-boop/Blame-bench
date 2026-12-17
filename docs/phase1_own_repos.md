# Phase 1: injected cases from Tanya's own repos

Date: 17 December 2026. Run on a copy of each repo, never on a working tree.

## Repo intake (`check-repo`)

| repo | verdict | why |
| --- | --- | --- |
| Blamegate-agent @ 733c87c | pass | 15 source modules, 6 test modules, 55 functions in the 4-60 line window, LICENSE, suite green (40 tests in 6.7s) |
| GraphIntel | fail | no license file, and the suite is not green (2 failures in 0.8s, which is import errors from missing pydantic, numpy, pandas, sentence-transformers, neo4j, fastapi) |
| mcp_pr_reviewer | fail | one 93-line module, no tests, so nothing to break |

Only Blamegate-agent could be injected.

## Injector timing

318 mutants (eligible functions x 5 mutation kinds) were tried one at a time.

- 6.0s per mutant at the start, 3.5 to 5s per mutant later, because a rejected mutant costs one suite run and a kept mutant costs two.
- Total wall clock: about 24 minutes on one core.
- The suite is the cost: 40 tests, 6.7s per full run.

## Funnel

| step | count |
| --- | --- |
| mutants tried | 318 |
| no node to mutate for that kind | 119 |
| mutated but suite still green | 90 |
| mutated, suite red, no new failure | 0 |
| kept as cases | 109 |
| distinct functions in the kept cases | 45 |

Kept cases by mutation kind: wrong_variable 41, remove_return 27, invert_condition 20, swap_operator 12, wrong_constant 8, flip_comparison 1.

The two weak kinds are a generator limit, not a repo limit: `flip_comparison` and `wrong_constant` rarely find a node to edit, so they produce almost no cases.

## Split

Seed 42, 80/20 by function: 84 train, 25 eval. The report in `cases/split_report_own_repos.txt` shows every kind short of the 30-eval-cases floor, by 21 to 29 cases per kind. Her own repos do not reach that floor; the floor needs more repos or a lower floor.

## The traceback gap, and the fix

The first capture was wrong: 108 of the 109 cases stored a passing run instead of the failure. The injector took the failure from a full-suite run, then re-ran only the one failing test to collect the traceback, and that test passes on its own, so the stored traceback was `. 1 passed` and the summary said "no summary".

Fixed in `blamebench/inject.py`: the case now takes the traceback block, the short summary and the exception type from the full-suite output the injector already had, and the single-test re-run is gone. A kept case now costs one suite run instead of two.

All 109 cases were re-captured with the fix. Every one of them still fails on replay, every one has a real traceback, and the exception types parse into names: TypeError 38, assertion 26, AttributeError 21, AssertionError 11, UnboundLocalError 6, ValueError 3, JSONDecodeError 2, IndexError 1, KeyError 1.

## What these cases are, and are not

These are synthetic mutations of real code: a real function in a real repo, edited one line at a time by a script, with the failing test kept as the ground truth. They are not real historical bugs, and a model that has seen these repos in training could have an edge, so no number from this set is described as proof that a model can diagnose real bugs.

## Brain model, checked on 17 December 2026

The repo default was `gemini-3.8-flash`. On this date it answered with HTTP 503 "high demand", then timed out twice on the same prompt (50s and 85s), so it cannot be used for a run.

- Default now: `gemini-3.1-flash-lite`, which answered in about 2 to 9 seconds.
- Fallback order, tested the same day: `gemini-3.1-flash-lite`, then `gemini-3.5-flash-lite` (answered). `gemini-2.5-flash-lite` returns 404 on the OpenAI-compatible endpoint even though it is listed, and `gemini-3.8-flash` is unavailable.
- Every results page now prints the model id and the date, because a free-tier model can be withdrawn and the number has to stay readable later.
