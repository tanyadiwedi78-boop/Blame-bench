# Phase 6: the real historical bug case set, built and counted

Third-party repos only, from clones, pinned commits. Every candidate was put through the revert check; nothing was inferred. Date 17 December 2026.

## The rule, unchanged from the plan

A commit whose subject reads as a fix, touching exactly one source file plus at least one test file, where the touched tests pass at the commit and fail when only the source half is reverted. On top of that, the same case-shape rules as the mutation set: the changed line must sit inside a function of 4 to 60 lines, and that function must appear in the five-candidate window.

## The count: 124 candidates, 5 cases

| outcome | count |
| --- | --- |
| candidates attempted | 124 |
| tests not green at that commit | 55 |
| diff is not a single-line replacement | 28 |
| changed line is not inside a 4-60 line function | 26 |
| still green after the source was reverted | 10 |
| **cases built and verified** | **5** |

Per repo: tabulate 3 of 61, boltons 2 of 53, toolz 0 of 10. The five are in `cases/historical_cases.jsonl`; the full log of all 124 attempts, with the reason for each refusal, is in `cases/historical_verify_log.jsonl`.

The five cases carry `"case_origin": "reverted_fix"`, and the mutation cases now carry `"case_origin": "injected_mutation"`, so the two sets cannot be mixed by accident in any report.

## Why so few

The largest single cause is that old commits no longer run on Python 3.10: 55 of 124 candidates fail their own tests at the commit, before any revert. The second is that a real fix often touches several lines in one hunk, and 28 candidates had no single-line replacement to point at. The third is the 4-60 line function window, which drops 26 more, mostly tabulate's large rendering functions.

So this is not a bug in the builder. The rule set that makes the mutation set clean and comparable is the same rule set that makes real fix commits rare.

## What this means for Phase 2 on the historical set

It cannot run. Five cases split at seed 42 gives four train and one eval, and a single eval case is not a measurement: the 95% interval on one case spans almost the whole range. Reporting a number there would be worse than reporting none, so there is no Phase 2 result for the historical set, and none is invented.

## What would make the historical set usable, as options rather than guesses

- Use only recent commits, from the last few years, where the suites run on current Python. That is the change with the most leverage, since 55 of the 124 failures are exactly that.
- Accept multi-line fixes and point the case at the single line the failing test exercises, found by reverting line by line. More work per case, more cases.
- Widen or drop the 4-60 line function window for this set and say so, which breaks strict comparability with the mutation set but matches how real bugs sit in large functions.

Each of those changes the rule set, so none of them was applied here without a decision.
