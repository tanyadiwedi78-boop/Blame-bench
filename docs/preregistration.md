# Pre-registration: Blame-bench on SWE-bench Lite

**Superseded.** The SWE-bench Lite path this file freezes is parked in favour of the seven-phase plan agreed on 17 December 2026. This file stays as a record of what was registered before any model call, and its numbers are not reported as results.


Written and committed before any model call. The case set and the metrics below are frozen at the commit that carries this file. If a later change alters the rules, it goes in a new file with a new date and both results are reported.

## What is measured, and what it is called

The brain reads one real GitHub issue and the source of four candidate files at the commit before the fix, and names one function. The gold answer is the function that the merged fix changed.

- **file match**: the path in the answer equals the file the fix changed.
- **function match**: the path equals that file and the function name equals the function the changed lines fall inside.
- The line-level result is reported as **matches the changed line**. A line a human changed is not proof it was the causal line, and nothing here is called "found the cause".

## Contamination

SWE-bench is public. Its issues and fixes have been on GitHub since 2013 and in the dataset since 2023, so they are very likely inside the training data of any current model. Every number produced here is **accuracy on a public benchmark that may be in training data**, never evidence that the model can diagnose a real bug it has not seen. The 19 cases created in 2023 are reported as a separate slice because they are the least likely to be in training data; that is a proxy, not a guarantee, and it is not a held-out set.

## The case set

Source: SWE-bench Lite, test split, 300 instances, 12 Python projects. The dataset is 2.9 MB of parquet, read through the Hugging Face datasets server. No test suite is executed, no patch is applied, no third-party code runs: the only reads are dataset rows and raw source files at the base commit.

Selection rule, applied in this order, mechanically, with no manual filtering:

1. The gold patch touches exactly one file. All 300 of SWE-bench Lite satisfy this.
2. That file is a `.py` source file, not a test.
3. The issue text is at least 200 characters.
4. The changed lines fall inside exactly one function of that file at the base commit, counting a method as `Class.method`.
5. The issue text contains none of: cve, vulnerab, security, xss, csrf, injection, exploit, sanitiz, traversal, denial of service, escaping. Security-flavoured issues are excluded rather than turned into a reproduction exercise.

Result: **187 cases from 300**.

- excluded as security-flavoured: 6
- dropped because the changed lines did not land inside exactly one function: 107
- by project: django/django 75, sympy/sympy 46, matplotlib/matplotlib 14, scikit-learn/scikit-learn 12, pytest-dev/pytest 11, sphinx-doc/sphinx 8, psf/requests 5, pylint-dev/pylint 5, mwaskom/seaborn 4, pydata/xarray 3, astropy/astropy 2, pallets/flask 2
- by issue year: 2014 3, 2015 1, 2016 2, 2017 8, 2018 12, 2019 37, 2020 38, 2021 24, 2022 43, 2023 19

The frozen case file is `cases/swebench_lite_cases.jsonl`, sha256 `4a83741eb21036c2f55b88667465e9edc58c02f3d610245688bf7562821c02c2`. Each row carries the issue text, the gold file, the gold function, the gold line numbers, and the four candidates.

## Candidates and baselines

Each case offers four files: the gold file plus three files that other bugs in the same project were fixed in, fetched at the same base commit. Their order is shuffled with seed 42 combined with the instance id. On this exact case set:

- always the first candidate: 0.1979 at file and at function
- always the most common file in the set (django): 0.4011 at file
- chance with four candidates: 0.25

Any model number is reported next to these, because on this set a model that never reads the issue can score 0.40 at file level by answering "django" every time.

## Run protocol

- One API call per case, temperature 0, the prompt template committed in `blamebench/prompt.py`, candidates in the frozen order.
- A failed call is recorded as an error and retried once; a second failure is recorded as an error, not dropped.
- Results are written after every case, so a run that hits the free-tier daily limit resumes where it stopped, and the report says how many cases were actually run.
- Metrics are reported for the full case set and for the 19-case 2023 slice. Per-project breakdown is reported as counts, not as claims.
