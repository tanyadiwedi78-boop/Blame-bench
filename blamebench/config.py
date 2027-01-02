"""Every constant the injector uses, in one place."""

from pathlib import Path

SEED = 42
TRAIN_RATIO = 0.8
MIN_FUNCTION_LINES = 4
MAX_FUNCTION_LINES = 60
MIN_EVAL_PER_KIND = 30
MAX_CASES = 1200
PYTEST_TIMEOUT_S = 120
HTTP_RETRIES = 4
HTTP_BACKOFF_S = 20.0
HTTP_THROTTLE_S = 4.0
INCOMPLETE_VALID_JSON = 0.95

CAUSE_CATEGORIES = [
    "flip_comparison",
    "swap_operator",
    "wrong_variable",
    "wrong_constant",
    "invert_condition",
    "remove_return",
]

CAUSE_TO_CHANGE = {
    "flip_comparison": "change_operator",
    "swap_operator": "change_operator",
    "wrong_variable": "swap_names",
    "wrong_constant": "change_constant",
    "invert_condition": "invert_condition",
    "remove_return": "restore_return",
}

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
CASES_PATH = DATA_DIR / "cases.jsonl"
REJECTED_PATH = DATA_DIR / "rejected.jsonl"
TRAIN_PATH = DATA_DIR / "train.jsonl"
EVAL_PATH = DATA_DIR / "eval.jsonl"
SPLIT_REPORT_PATH = DATA_DIR / "split_report.txt"
TRAIN_PAIRS_PATH = DATA_DIR / "train_pairs.jsonl"
