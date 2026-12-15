# blamebench

Injects one known bug at a time into a Python repo, keeps the cases where a test breaks, and measures how often a model names the right function.

Attribution first. This repo never writes a patch.

No install step: every command runs from the repo root with the package folder next to it.

## What it does

1. Copies a repo to a scratch directory and runs its suite once. The repo has to be green first.
2. For every module-level function between 4 and 60 lines, makes one single-edit mutant per mutation kind: flip_comparison, swap_operator, wrong_variable, wrong_constant, invert_condition, remove_return.
3. Runs pytest on each mutant, keeps the case only if a test that passed now fails, and writes a row to data/rejected.jsonl with a reason for every mutant it drops.
4. Splits the cases by function, not by case, so the eval functions were never trained on.
5. Scores a model's answer against the ground truth the injector recorded.

## Commands

    py -m blamebench.cli check-repo --path C:\dev\repos\tinydb
    py -m blamebench.cli inject --repo C:\dev\repos\tinydb --name tinydb --out data/cases.jsonl --rejected-out data/rejected.jsonl
    py -m blamebench.cli split
    py -m blamebench.cli evaluate --brain stub --stub samples/stub_answer.json --label "stub smoke test" --out data/results.md

Run the tests with:

    py -m pytest -q

## What the funnel means

The funnel is the four numbers `inject` prints: mutants tried, kept, dropped, and why. A drop reason of `no_test_changes` means the mutation was invisible to the suite, which tells you the tests are thin there. `no_eligible_node` means the function has nothing of that kind to break. Both are useful, and both belong in the dataset card.

## Measured numbers

Nothing is measured on a real repo yet. `data/results.md` is written by a run and never typed by hand.

The numbers from the sample repo are a smoke test of the harness, not a result: the eval split there is five cases over one function, so top-1 function accuracy means nothing.

## Limitations

- Python only, one function at a time, single-line edits.
- No multi-file bugs, no bugs in test files, no dependency or version bugs.
- Every case is synthetic. A model trained on this has not seen a real bug.
- The candidate list comes from the same module as the true function, so the retrieval step is easy by construction.

## Before you publish

Add a LICENSE file and name it in the dataset card. The source repos you inject into have their own licenses, and their pinned commits go in the card too.
