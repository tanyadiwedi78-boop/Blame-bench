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
    py -m blamebench.cli make-trainset

`make-trainset` reads the train split, not all the cases, so no eval function ever reaches the fine-tune. It writes one JSON object per line to `data/train_pairs.jsonl`: `prompt` is exactly the text the evaluator sends, `answer` is the five contract keys built from the injector's own record. A case whose label cannot be built without guessing is refused and counted with its reason, never dropped silently. `confidence` is 1.0 because the label came from the injector, so it is certain by construction; it is not a model's estimate.

Run the tests with:

    py -m pytest -q

## What the funnel means

The funnel is the four numbers `inject` prints: mutants tried, kept, dropped, and why. A drop reason of `no_test_changes` means the mutation was invisible to the suite, which tells you the tests are thin there. `no_eligible_node` means the function has nothing of that kind to break. Both are useful, and both belong in the dataset card.

## Measured numbers

Nothing is measured on a real repo yet. `data/results.md` is written by a run and never typed by hand.

The numbers from the sample repo are a smoke test of the harness, not a result: the eval split there is five cases over one function, so top-1 function accuracy means nothing.

## The brain

The `http` brain talks to any OpenAI-compatible endpoint. It defaults to Gemini, whose Flash models are free of charge on the free tier: base URL `https://generativelanguage.googleapis.com/v1beta/openai`, model `gemini-3.8-flash`, key in `GEMINI_API_KEY`.

Put the key in a `.env` file next to `pyproject.toml` (copy `.env.example`) or export it. The shell wins over the file. Nothing else is read, and `.env` is git-ignored.

`--base-url` and `--model` override the defaults, so OpenRouter or a local server works too.

## Limitations

- Python only, one function at a time, single-line edits.
- No multi-file bugs, no bugs in test files, no dependency or version bugs.
- Every case is synthetic. A model trained on this has not seen a real bug.
- The candidate list comes from the same module as the true function, so the retrieval step is easy by construction.

## Before you publish

Add a LICENSE file and name it in the dataset card. The source repos you inject into have their own licenses, and their pinned commits go in the card too.

## Real bug cases, no test suite needed

**The 11 humanize cases here are a pipeline proof, not the benchmark.** They exist to show the plumbing end to end on a CPU-only laptop. The real measurement is SWE-bench Lite: 300 single-file bug-fix instances from 12 real projects, the GitHub issue as the report, the merged fix as ground truth. That work lands on a separate branch.

The injector makes synthetic bugs. `static-cases` takes real ones from a repository's own history: commits whose subject reads as a fix, that touch the library and a test file, and that change at most 40 lines in one source file. For each, the prompt is the commit message with the library's own function names removed, plus the pre-fix source of the file the fix touched and three other library files picked by a fixed seed. The answer is compared with what the patch actually changed. Nothing is executed, so it runs on a CPU-only laptop.

    py -m blamebench.cli static-cases --repo C:\dev\humanize --package src\humanize --out data\static_cases.jsonl
    py -m blamebench.cli static-eval --brain http --cases data\static_cases.jsonl --out data\static_results.md

`cases/static_humanize.jsonl` is the exact set of 11 cases from python-humanize/humanize, MIT licensed, so a run can be repeated without cloning anything. The results file prints the file and function accuracy and three baselines next to them, because a model that scores no better than "always pick the first candidate" has told you nothing.
