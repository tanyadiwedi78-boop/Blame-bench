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

## Options 1 and 2, applied and counted: 71 candidates, 0 cases

Two changes were applied together, as instructed:

1. Recent commits only, from 2020 onward, where the suites still run on Python 3.10.
2. Multi-line fixes accepted. For each hunk whose removed and added blocks have the same length, every line was reverted on its own and the touched tests were run; the hunk counted only when exactly one line made the test fail.

Result: 71 candidates attempted, 0 cases built.

| outcome | count |
| --- | --- |
| candidates attempted (2020 and later) | 71 |
| hunk does not pair lines, so there is no single line to point at | 28 |
| tests not green at that commit | 19 |
| changed line is not inside a 4-60 line function | 16 |
| no failing test when the whole fix was reverted | 4 |
| reverted line did not break the tests (0 of 1) | 4 |
| **cases built** | **0** |

The full log is in `cases/historical_options_verify_log.jsonl`.

## What this says, plainly

The binding constraint is not old commits and not multi-line hunks, although both cost candidates. It is that a real fix usually does not have one pointable line: either the change is an insertion or a reordering where no line corresponds one to one, or the line lives in a function far outside the 4-60 line window, or reverting a single line does not reproduce the failure because the fix needs two changes to matter.

So the historical supply from these three repos is **5 cases**, and every attempt to grow it under the agreed rules produced none. That is the count, and it is not going to change by trying the same rules again.

## Recommendation

Drop Phase 6 to a paragraph in the write-up, as instructed for any outcome under about 30 cases. The paragraph says: real fix commits in the three repos yielded 5 verified single-line cases from 124 candidates, and 0 from 71 recent candidates with multi-line probing; the mutation benchmark therefore measures attribution on the shape of bug an injector can generate, not the shape humans actually fix; and a real historical set needs a different case definition (file-level rather than line-level, or whole-hunk ground truth), not a looser version of this one.

The 5 cases stay in the repo as an appendix with their verify log. They are not a measurement and no number is reported from them.
