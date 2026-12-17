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

## Known gap: the stored tracebacks are empty

108 of the 109 cases carry a `traceback` field that holds a passing run (`. 1 passed`), not the failure, and `short_summary` says "no summary".

Cause: the injector records the failure from a full-suite run, then re-runs only the one failing test to collect the traceback. That single test passes on its own, so the failure depends on the full suite's ordering or on state another test leaves behind. The full-suite output that does hold the failure is discarded.

The case set is still valid as a set of real mutations that break the suite, but it is not yet usable as a prompt: the brain needs the failing test's traceback. The fix is to keep the full-suite output instead of the single-test re-run, and to record that the isolated re-run passes.
