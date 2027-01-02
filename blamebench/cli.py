"""Command line: check-repo, inject, split, evaluate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from blamebench import calibration as calibration_module
from blamebench import cases as cases_module
from blamebench import static_eval as static_module
from blamebench import train as train_module
from blamebench.brain import DEFAULT_BASE_URL, DEFAULT_MODEL, DEFAULT_TIMEOUT_S, get_diagnosis
from blamebench.config import (
    HTTP_BACKOFF_S,
    HTTP_RETRIES,
    HTTP_THROTTLE_S,
    CASES_PATH,
    EVAL_PATH,
    MAX_CASES,
    MIN_EVAL_PER_KIND,
    PYTEST_TIMEOUT_S,
    SEED,
    SPLIT_REPORT_PATH,
    TRAIN_PAIRS_PATH,
    TRAIN_PATH,
    TRAIN_RATIO,
)
from blamebench.evaluate import (
    confusion_table,
    pick_specimens,
    results_markdown,
    run_brain_over_cases,
    summarize,
    trivial_baselines,
    write_results,
)
from blamebench.inject import inject_repo
from blamebench.repo_check import check_repo


def command_check_repo(args: argparse.Namespace) -> int:
    result = check_repo(Path(args.path))
    print("repo: " + result["path"])
    for check in result["checks"]:
        mark = "pass" if check["passed"] else "FAIL"
        print("  " + mark.ljust(5) + check["label"].ljust(26) + str(check["value"]))
    print("verdict: " + ("pass" if result["passed"] else "fail"))
    return 0 if result["passed"] else 1


def command_inject(args: argparse.Namespace) -> int:
    result = inject_repo(Path(args.repo), args.name, args.limit, args.timeout)
    cases_module.write_cases(Path(args.out), result["cases"])
    cases_module.write_cases(Path(args.rejected_out), result["rejected"])
    print(json.dumps(result["funnel"], indent=2))
    print("wrote " + str(len(result["cases"])) + " cases to " + args.out)
    print("wrote " + str(len(result["rejected"])) + " rejections to " + args.rejected_out)
    return 0


def command_split(args: argparse.Namespace) -> int:
    all_cases = cases_module.read_cases(Path(args.cases))
    if not all_cases:
        print("no cases at " + args.cases + ", run inject first")
        return 1
    train, held_out = cases_module.split_cases(all_cases, args.seed, args.train_ratio)
    cases_module.assert_no_overlap(train, held_out)
    cases_module.write_cases(Path(args.train_out), train)
    cases_module.write_cases(Path(args.eval_out), held_out)
    report = cases_module.split_report(train, held_out, args.min_eval)
    Path(args.report).write_text(report + "\n", encoding="utf-8")
    print(report)
    return 0


def command_calibration(args: argparse.Namespace) -> int:
    rows = [json.loads(line) for line in Path(args.answers).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        print("no answers at " + args.answers)
        return 1
    results = [calibration_module.summary(rows, metric) for metric in ["function", "line", "category"]]
    text = "\n\n".join(calibration_module.table_text(result) for result in results)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(text + "\n", encoding="utf-8")
    print(text)
    calibration_module.plot_reliability(results, Path(args.figure), args.title)
    print("wrote " + args.figure)
    return 0


def command_evaluate(args: argparse.Namespace) -> int:
    held_out = cases_module.read_cases(Path(args.cases))
    if not held_out:
        print("no cases at " + args.cases + ", run split first")
        return 1
    stub_path = Path(args.stub) if args.stub else None

    def brain_fn(prompt: str) -> dict:
        return get_diagnosis(
            prompt,
            args.brain,
            stub_path,
            args.base_url,
            args.model,
            args.timeout,
            retries=args.retries,
            backoff_s=args.backoff,
            throttle_s=args.throttle,
        )

    rows = run_brain_over_cases(held_out, brain_fn)
    summary = summarize(rows)
    baselines = trivial_baselines(held_out)
    table = confusion_table(rows)
    specimens = pick_specimens(rows, 3)
    text = results_markdown(summary, table, baselines, specimens, args.label, args.model)
    write_results(Path(args.out), text)
    print(json.dumps(summary, indent=2))
    print("wrote " + args.out)
    return 0


def command_make_trainset(args: argparse.Namespace) -> int:
    cases = cases_module.read_cases(Path(args.cases))
    if not cases:
        print("no cases at " + args.cases + ", run split first")
        return 1
    result = train_module.build_pairs(cases)
    train_module.write_pairs(Path(args.out), result["pairs"])
    print(train_module.summary(cases, result, args.out))
    return 0


def command_static_cases(args: argparse.Namespace) -> int:
    cases = static_module.build_cases(Path(args.repo), args.package, args.limit)
    if not cases:
        print("no usable bug-fix commits found in " + args.repo)
        return 1
    written = static_module.write_cases(Path(args.out), cases)
    print("wrote " + str(written) + " cases to " + args.out)
    for case in cases:
        print("  " + case["commit"][:10] + "  " + case["true_path"] + "::" + case["true_function"] + "  <- " + case["report"][:70])
    return 0


def command_static_eval(args: argparse.Namespace) -> int:
    cases = static_module.read_cases(Path(args.cases))
    if not cases:
        print("no cases at " + args.cases + ", run static-cases first")
        return 1
    stub_path = Path(args.stub) if args.stub else None

    def brain_fn(prompt: str) -> dict:
        return get_diagnosis(
            prompt,
            args.brain,
            stub_path,
            args.base_url,
            args.model,
            args.timeout,
            retries=args.retries,
            backoff_s=args.backoff,
            throttle_s=args.throttle,
        )

    rows = static_module.run_cases(cases, brain_fn)
    text = static_module.results_markdown(rows, args.label)
    write_results(Path(args.out), text)
    summary = {
        "cases": len(rows),
        "file_correct": sum(1 for row in rows if row["score"]["file_correct"]),
        "function_correct": sum(1 for row in rows if row["score"]["function_correct"]),
        "errors": sum(1 for row in rows if row["error"]),
    }
    print(json.dumps(summary, indent=2))
    print("wrote " + args.out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="blamebench", description="Inject known bugs and measure attribution.")
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check-repo", help="run the intake checks on a repo")
    check.add_argument("--path", required=True)
    check.set_defaults(func=command_check_repo)

    inject = sub.add_parser("inject", help="make cases from one repo")
    inject.add_argument("--repo", required=True)
    inject.add_argument("--name", default="")
    inject.add_argument("--limit", type=int, default=MAX_CASES)
    inject.add_argument("--timeout", type=int, default=PYTEST_TIMEOUT_S)
    inject.add_argument("--out", default=str(CASES_PATH))
    inject.add_argument("--rejected-out", default=str(CASES_PATH.parent / "rejected.jsonl"))
    inject.set_defaults(func=command_inject)

    split = sub.add_parser("split", help="split cases by function into train and eval")
    split.add_argument("--cases", default=str(CASES_PATH))
    split.add_argument("--train-out", default=str(TRAIN_PATH))
    split.add_argument("--eval-out", default=str(EVAL_PATH))
    split.add_argument("--report", default=str(SPLIT_REPORT_PATH))
    split.add_argument("--seed", type=int, default=SEED)
    split.add_argument("--train-ratio", type=float, default=TRAIN_RATIO)
    split.add_argument("--min-eval", type=int, default=MIN_EVAL_PER_KIND)
    split.set_defaults(func=command_split)

    evaluate = sub.add_parser("evaluate", help="run one brain over the eval split")
    evaluate.add_argument("--cases", default=str(EVAL_PATH))
    evaluate.add_argument("--brain", default="stub", choices=["stub", "http"])
    evaluate.add_argument("--stub", default=None)
    evaluate.add_argument("--base-url", default=DEFAULT_BASE_URL)
    evaluate.add_argument("--model", default=DEFAULT_MODEL)
    evaluate.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S)
    evaluate.add_argument("--label", default="stub brain")
    evaluate.add_argument("--out", default=str(CASES_PATH.parent / "results.md"))
    evaluate.add_argument("--retries", type=int, default=HTTP_RETRIES)
    evaluate.add_argument("--backoff", type=float, default=HTTP_BACKOFF_S)
    evaluate.add_argument("--throttle", type=float, default=HTTP_THROTTLE_S)
    evaluate.set_defaults(func=command_evaluate)

    trainset = sub.add_parser("make-trainset", help="turn cases into prompt and answer pairs")
    trainset.add_argument("--cases", default=str(TRAIN_PATH))
    trainset.add_argument("--out", default=str(TRAIN_PAIRS_PATH))
    trainset.set_defaults(func=command_make_trainset)

    static_cases = sub.add_parser("static-cases", help="make cases from real bug-fix commits")
    static_cases.add_argument("--repo", required=True)
    static_cases.add_argument("--package", required=True, help="the library folder inside the repo, e.g. src/humanize")
    static_cases.add_argument("--limit", type=int, default=15)
    static_cases.add_argument("--out", default=str(CASES_PATH.parent / "static_cases.jsonl"))
    static_cases.set_defaults(func=command_static_cases)

    static_eval = sub.add_parser("static-eval", help="run one brain over the real bug cases")
    static_eval.add_argument("--cases", default=str(CASES_PATH.parent / "static_cases.jsonl"))
    static_eval.add_argument("--brain", default="stub", choices=["stub", "http"])
    static_eval.add_argument("--stub", default=None)
    static_eval.add_argument("--base-url", default=DEFAULT_BASE_URL)
    static_eval.add_argument("--model", default=DEFAULT_MODEL)
    static_eval.add_argument("--timeout", default=DEFAULT_TIMEOUT_S, type=int)
    static_eval.add_argument("--label", default="real bug-fix commits")
    static_eval.add_argument("--out", default=str(CASES_PATH.parent / "static_results.md"))
    static_eval.set_defaults(func=command_static_eval)

    calibration = sub.add_parser("calibration", help="is the stated confidence worth anything")
    calibration.add_argument("--answers", default=str(CASES_PATH.parent / "eval_answers_phase2.jsonl"))
    calibration.add_argument("--report", default=str(CASES_PATH.parent / "calibration.md"))
    calibration.add_argument("--figure", default="docs/calibration.png")
    calibration.add_argument("--title", default="Stated confidence against actual accuracy")
    calibration.set_defaults(func=command_calibration)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "inject" and not args.name:
        args.name = Path(args.repo).name
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
