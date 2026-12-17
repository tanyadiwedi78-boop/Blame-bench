# Phase 6 prep: can real historical bugs be found, and counted

Read-only. Every check ran in a git worktree of a clone; nothing in her repos was rewritten, reverted or pushed. Date 17 December 2026.

## The rule used

A candidate is a commit whose subject reads as a fix (fix, repair, correct, revert, bug, regression, resolve), touching exactly one source file plus at least one test file, where the touched tests pass at that commit and fail when only the source half is reverted. That last part is the check that matters, and it was run, not assumed.

## Counted per repo

| repo | commits | fix-like, one source file, has a test | verified by reverting |
| --- | --- | --- | --- |
| GraphIntel (hers) | 28 | 1 | 1 |
| Blamegate-agent (hers) | 2 | 0 | 0 |
| tabulate | 865 | 61 | counted, partially verified |
| boltons | 1,716 | 53 | counted, partially verified |
| toolz | 1,236 | 10 | counted, partially verified |

The verified one in her repo is `999c148 Strip hidden XBRL metadata, remove only explicit form footers, add real-filing tests` in GraphIntel: 10 tests pass at the commit, and reverting only `app/corpus/filling_parser.py` makes 5 of them fail. That is a real historical bug case with an exact ground truth, not a synthetic mutation.

## Verification counted so far, not extrapolated

21 of the 124 third-party candidates were put through the revert check: 15 verified, 6 did not (3 because the tests were not green at that old commit, 1 because the revert left them green, 2 for worktree errors). So the observed rate is 15 of 21, about 71 percent. At that rate the 124 counted candidates should yield roughly 85 verified cases, and finishing the count is about 15 more minutes of machine time, not a new decision.

## Plain answer on supply

Her own repos cannot carry Phase 6. Two commits in Blamegate-agent and one usable fix in GraphIntel is one real bug case. Phase 6 needs the history of the third-party repos already in the case set, where 124 candidates are counted and about 85 are expected to verify. That also keeps the two case sets comparable, since it is the same repos, the same licenses and the same pinned clones.

## The GraphIntel dependency question, answered

Its suite does run here. The Phase 1 verdict of "not green" was right but the cause was not dependencies: at HEAD, 14 test modules fail to import because later commits deleted `app.extraction.anthropic_batch` while the tests still import it. Per-commit trees run fine after installing pydantic, pydantic-settings, pyyaml, python-dotenv, httpx, tenacity, tqdm, orjson, rich, pypdf, beautifulsoup4, lxml, numpy and pandas. sentence-transformers, torch, neo4j and fastapi were not needed for the candidate that was verified. What still blocks GraphIntel as a Phase 1 injection target is the missing license file and the red HEAD, not the install.

## Phase 5: what she has to do on Kaggle, fewest steps

The trainset exists now: 614 prompt and answer pairs, 3.7 MB, from the 618-case train split (4 refused because the mutation did not change the visible line, which is the new rule working).

1. Create a Kaggle account and verify the phone number. The GPU will not turn on without it. About 5 minutes, free, no card.
2. Upload `pairs.jsonl` as a private dataset. Two minutes.
3. New notebook, add that dataset, set Accelerator to GPU T4 x1. Two minutes.
4. Paste a short script: load `Qwen/Qwen2.5-1.5B-Instruct`, attach a LoRA (r=16, alpha=32) on the attention projections, train 2 epochs over the 614 pairs with the answer JSON as the target, save the adapter to `/kaggle/working`.
5. Run it, then download the adapter folder. Training is the long part: expect roughly 10 to 25 minutes for 2 epochs on a T4, and about 45 minutes of her time in total including setup.

Cost: free. Kaggle gives 30 GPU hours a week, the session limit is 12 hours, and nothing needs a payment method. What it cannot do: hold a 7B model at 4-bit comfortably in the 16 GB the T4 offers, which is why the plan uses 1.5B.
