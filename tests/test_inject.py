import hashlib
import json
from pathlib import Path

from blamebench.config import CAUSE_CATEGORIES
from blamebench.inject import inject_repo

REPO_ROOT = Path(__file__).resolve().parent.parent
TINY_REPO = REPO_ROOT / "samples" / "tiny_repo"
CONTRACT = REPO_ROOT / "contract" / "v1.json"


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_contract_lists_the_kinds_the_code_knows() -> None:
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    assert sorted(contract["cause_category"]) == sorted(CAUSE_CATEGORIES)
    assert len(contract["required_keys"]) == 5


def test_injecting_into_the_tiny_repo_keeps_the_cases_that_break_a_test() -> None:
    before = file_hash(TINY_REPO / "shipping.py")
    result = inject_repo(TINY_REPO, "tiny_repo", 8, 120)
    after = file_hash(TINY_REPO / "shipping.py")
    assert after == before
    assert len(result["cases"]) > 0
    assert result["funnel"]["mutants_tried"] >= len(result["cases"])
    for case in result["cases"]:
        assert case["kind"] in CAUSE_CATEGORIES
        assert case["failing_test"].startswith("test_shipping.py::")
        assert case["line_after"].strip() != case["line_before"].strip()
        assert case["candidates"]
        assert case["short_summary"]


def test_every_dropped_mutant_carries_a_reason() -> None:
    result = inject_repo(TINY_REPO, "tiny_repo", 4, 120)
    for row in result["rejected"]:
        assert row["reason"] in (
            "no_eligible_node",
            "no_test_changes",
            "no_new_failure",
            "timeout",
        )
