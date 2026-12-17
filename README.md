# blamebench

Can a small model, shown a failing test and five candidate functions from one module, name the function and the line that broke it? This repo measures that on injected bugs, and reports the number with its uncertainty, including where it fails.

**Headline: top-1 function 0.7407 (74.1%), 95% interval [0.6682, 0.8021], on 162 held-out cases.** Model `gemini-3.1-flash-lite`, run 17 December 2026. That is accuracy on injected mutations of real code, not a claim that the model can diagnose a real bug.

## What the benchmark is

A small script edits one line inside one function of a real open-source library, runs the test suite, and keeps the case when a test that passed now fails. The case records the failing test, its traceback, the five candidate functions the model may choose from, and the exact line the script changed. The model's job is to name the function, the line, the cause category and the change type, as JSON.

The case set is committed at `cases/cases_own_repos.jsonl`: 780 cases from 2,220 mutants tried, across 297 distinct functions in four pinned repos.

| repo | commit | license | mutants tried | cases kept |
| --- | --- | --- | --- | --- |
| toolz | 451af60 | BSD | 576 | 234 |
| boltons | d31d821 | BSD | 966 | 279 |
| tabulate | 268615a | MIT | 360 | 158 |
| Blamegate-agent (my own) | 733c87c | MIT | 318 | 109 |

35% of mutants became cases. The rest were dropped with a recorded reason: the mutation did not change the suite's result, or there was no node to mutate for that kind, or the mutation hung the suite. The split is 80/20 by function at seed 42: 618 train, 162 eval, so no function appears on both sides.

## The three measurements

All on the same 162 held-out cases, each with a 95% interval. The intervals matter: at this sample size a three-point move is noise.

| measurement | value | 95% interval | baseline on the same cases |
| --- | --- | --- | --- |
| top-1 function (headline) | 0.7407 | [0.6682, 0.8021] | always-first-candidate 0.0000, always-most-common function 0.0309, chance among five 0.2 |
| right line number | 0.4074 | [0.3347, 0.4844] | none computed |
| quoted the pre-fix line exactly | 0.1358 | [0.0914, 0.1971] | none computed |
| cause category | 0.5741 | [0.4971, 0.6476] | always-most-common category 0.3210 |
| valid JSON | 1.0000 | [0.9768, 1.0000] | none |

The function number is the headline because it is the decision that matters for routing a bug to a person. The line has two numbers on purpose. The first, whether the model names the right line number, is what a model can actually do from the code it is shown. The second, whether it quotes that line's text exactly as it appears, is stricter and much lower, and it is reported because it is the number that would catch a model that invents a line.

Per kind, with the sample size beside each:

| kind | n | function | line number | category |
| --- | --- | --- | --- | --- |
| wrong_variable | 52 | 0.8269 | 0.5962 | 0.6731 |
| remove_return | 48 | 0.6042 | 0.2708 | 0.6875 |
| invert_condition | 32 | 0.6562 | 0.1250 | 0.1562 |
| swap_operator (underpowered) | 15 | 1.0000 | 0.8000 | 0.8000 |
| wrong_constant (underpowered) | 10 | 0.8000 | 0.4000 | 0.5000 |
| flip_comparison (underpowered) | 5 | 0.8000 | 0.4000 | 0.6000 |

Three kinds clear 30 eval cases and three do not. The three underpowered ones are reported for completeness and are not results. The floor was not lowered to make them pass.

Two caveats sit next to these numbers, not in a footnote. File-level accuracy is not reported because all five candidates come from one module, so any answer matches the file: the task is easier than real attribution, where the file has to be found too. And these are synthetic mutations, so a model that has seen these libraries in training may have an edge; that is why the number is described as accuracy on an injected benchmark and never as proof of diagnosis.

## Does the confidence it states mean anything?

Calibration asks a simple question: when the model says it is 90% sure, is it right 90% of the time? The expected calibration error (ECE) is the average gap between stated confidence and actual accuracy, weighted by how many answers sit in each confidence bucket.

| metric | accuracy | mean stated confidence | gap | ECE | direction |
| --- | --- | --- | --- | --- | --- |
| function | 0.7407 | 0.9034 | +0.1627 | 0.1627 | overconfident |
| line number | 0.4074 | 0.9034 | +0.4960 | 0.4960 | overconfident |
| cause category | 0.5741 | 0.9034 | +0.3294 | 0.3294 | overconfident |

![stated confidence against actual accuracy](docs/calibration.png)

The model is overconfident on all three, and worst on the line, which is where it is weakest. It also never says it is unsure: every one of the 162 answers states 0.80 or higher, so the whole table sits in two buckets.

| confidence bucket | cases | mean stated confidence | actual accuracy (function) |
| --- | --- | --- | --- |
| 0.80 to 0.90 | 29 | 0.8017 | 0.4828 |
| 0.90 to 1.00 | 133 | 0.9256 | 0.7970 |

The consequence is the useful part: the stated confidence cannot be used to decide when to trust the answer. A gate that acted on answers above 0.9 confidence would act on 133 of 162 cases and be right 80% of the time, which is barely better than acting on all of them. The one real signal in it is that the 0.8 bucket is much worse than the 0.9 bucket, so the number is not pure noise, just compressed into a range that never admits doubt.

Reproduce it from the committed answers with `py -m blamebench.cli calibration`, which writes `docs/calibration.md` and redraws the figure. `cases/eval_answers_phase2.jsonl` holds the 162 answers this is computed from.

## Two results that are not wins

**A preregistered prompt change moved nothing.** I found that the evidence-line metric had been scored against the post-edit line, text the model never sees, and that the 0.2531 first reported was the model copying the mutated line out of the traceback. I fixed the scorer first, as its own commit, then made one prompt change requiring the model to quote the line as it appears in the source. Re-running the same 162 cases: function 0.7099 [0.6358, 0.7743], line number 0.3704 [0.2998, 0.4469], quoted text 0.1111 [0.0714, 0.1688], category 0.5494 [0.4725, 0.6240]. A paired exact test on the same cases gives p = 0.36 for function and p = 0.18 for line number. The intervals overlap heavily. That is no measurable difference, not a regression, and the rate at which the model invented a line did not move at all: 0.2716 before and after. The honest reading is that the model understood the instruction and did not comply with it, so firmer wording was not the lever.

**The repair step inherits the attribution error.** I pointed the second repo, blamegate, at four red builds and got 0 of 4 back to green. Two failures were a wrong change type, so the edit generator built the wrong family of edits. Two were the right change type with a search that gave up after 1 and 3 edits. The useful finding is the coupling: the edit generator only builds edits for the change type the model names, so a wrong attribution cannot be rescued downstream. That is why the attribution number matters rather than being a separate scoreboard.

## Real historical bugs: 5 cases from 124 candidates

I tried to build a second case set out of real fixes: revert a commit's fix, keep the test that goes red, and the ground truth is the fix a human actually wrote. I applied one source file plus one test, tests green at the commit, tests red when only the source is reverted, and I verified every candidate by actually reverting it.

124 candidates were attempted and 5 were built. 55 died because the commit's own tests no longer run on Python 3.10, 28 because a real fix touches several lines with no single line to point at, 26 because the changed line sits in a function outside the 4-60 line window, 10 because the suite stayed green after the revert. Allowing only recent commits and probing multi-line fixes line by line gave 0 more from 71 candidates.

The lesson is about shape, not size: the mutation set measures attribution on the kind of bug an injector can make, and real fixes often have no single pointable line. A real historical set needs a different case definition, such as whole-hunk ground truth, and that is future work. The 5 cases stay in the repo with their verify log and no number is reported from them.

## Reproducing the number

The case file is committed, so the number can be re-derived without re-running the injector.

Python 3.10 or newer, nothing else. From the repo root:

```
py -m pip install -e .
py -m blamebench.cli split --cases cases/cases_own_repos.jsonl --seed 42 --eval-out data/eval.jsonl
set GEMINI_API_KEY=your_key_here
py -m blamebench.cli evaluate --cases data/eval.jsonl --brain http --model gemini-3.1-flash-lite --out results_own_repos.md
```

`py -m blamebench.cli calibration` regenerates the calibration table and figure from the committed answers, with no model calls.

`evaluate` throttles between calls (4 seconds by default), retries a rate limit or a server error with exponential backoff (4 retries, 20 seconds doubling), and never scores a failed call as a wrong answer. A failed call is counted separately and the results page says so at the top; accuracy is computed over the cases that answered, with that denominator printed. If valid JSON comes in below 0.95 the page also says the numbers do not mean anything yet, because a rate-limited run should not be able to look like a result. `--throttle`, `--retries` and `--backoff` change those defaults.

The install gives you a `blamebench` command as well, so `blamebench split ...` and `py -m blamebench.cli split ...` are the same thing, and both work from any directory once installed. If you would rather not install anything, `py -m blamebench.cli ...` from the repo root works without it.

`split` regenerates the exact 618/162 split from the committed case file. `evaluate` writes `results_own_repos.md` with the model id, the date and a 95% interval beside every headline number. Model fallback order, tested 17 December 2026: `gemini-3.1-flash-lite` (answers in seconds), then `gemini-3.5-flash-lite`. `gemini-3.8-flash` returned 503 and then timed out, and `gemini-2.5-flash-lite` returns 404 on the OpenAI-compatible endpoint.

The fine-tune is not in this number. The trainset is built (614 prompt and answer pairs from the train split) and the LoRA run on a free Kaggle T4 is pending, so there is no fine-tuned number yet and none is quoted.

When it does exist, it is a comparison of one model with itself, not of this table with that one. `phase5/kaggle_cell.py` scores the exact untuned `Qwen/Qwen2.5-1.5B-Instruct` on the same 162 eval cases first, with the benchmark's own prompt and scorer, then trains the LoRA (r=16, alpha=32, 2 epochs over the 614 pairs), then scores the adapter on those same 162 cases. Greedy decoding for both runs. Each run reports how many cases it answered and how many replies failed to parse, and the comparison also reports a paired version over only the cases both runs answered, so two different subsets are never compared as if they were one.

Gemini stays out of that table. It is a different model on different weights, so its 0.7407 is a reference point for a second model doing the same task, never a before and after for the adapter. The two numbers answer different questions and are labelled that way.

To run it: make a Kaggle notebook, set Accelerator to GPU T4 x1 and turn Internet on, upload `pairs.jsonl` and `eval_own.jsonl` (both delivered with the cell) as one dataset and add it to the notebook, paste `phase5/kaggle_cell.py` into one cell, and run it. `data/train_own.jsonl` also works in place of `pairs.jsonl`, since the cell rebuilds the same 614 pairs from it. It takes about an hour and writes `comparison.md` plus the raw answers of both runs to `/kaggle/working`. The cell stops before training if the prompt no longer matches the benchmark's prompt, if the eval file does not have 162 cases, or if the trainset does not build 614 pairs, so a silent mismatch cannot turn into a table. `docs/phase5_design.md` explains the design and what the table has to show.

## Libraries the intake gate rejected

A repo only becomes a case source if it has a license, a green suite, and enough module-level functions to mutate. The gate rejected these, and that is part of why the numbers above can be trusted.

| library | why it was rejected |
| --- | --- |
| humanize | no license file in the repo, 26 functions in the window, suite needs deps |
| cachetools | 23 functions in the window |
| sortedcontainers | 1 function in the window, everything is a class method |
| validators | 34 real failures on Python 3.10 in its own tests |
| packaging | 200 functions and a 1.4s suite, but not green even with hypothesis installed |
| click | requires Python 3.11 |
| semver | 27 functions, 4 suite failures |
| python-slugify | 19 functions |
| more-itertools | passes, but a 13.9s suite makes it 3.3 hours for about 290 cases, so it was left out on purpose |
| GraphIntel (mine) | no license file, and its own HEAD suite is red |
| mcp_pr_reviewer (mine) | one 93-line module, no tests |

## What I would do differently

I would fix the scorer before the first eval run, not after. The evidence-line metric compared the model's answer with text it was never shown, and it produced a 0.2531 that looked like a real result. I found it by checking the metric against the prompt the model actually receives: the prompt shows the pre-fix source, the scorer compared the answer with the post-edit line, and those are different strings. That check is a method I now apply to every metric before I trust it, and it is what turned a plausible number into a known-wrong one. A wrong ruler costs more than a wrong prompt, because it sends the next round of work in the wrong direction.

I would also decide the case definition before building the injector. The 4-60 line function window and the five-candidates-from-one-module design made the mutation set clean and comparable, and then made a real historical set nearly impossible. If I were starting again I would build the case format around whole hunks, so one schema could hold both injected and real fixes.

And I would report intervals from the first number. Without them I described a three-point move on 162 cases as a change, and it was noise. The preregistered change that did nothing is the most useful thing in this repo precisely because the test was fixed in advance and the interval was printed next to it.
