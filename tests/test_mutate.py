import ast

from blamebench.config import CAUSE_CATEGORIES
from blamebench.mutate import mutate_function, module_functions

SAMPLE = '''def shipping_fee(weight_kg: float, express: bool) -> float:
    if weight_kg <= 5:
        base = 40
    else:
        base = 40 + (weight_kg - 5) * 8
    if express:
        base = base + 60
    return base
'''


def test_flip_comparison_changes_one_character() -> None:
    mutation = mutate_function(SAMPLE, "flip_comparison", "shipping_fee")
    assert mutation is not None
    assert mutation.old_text == "<="
    assert mutation.new_text == "<"
    assert mutation.line == 2
    assert mutation.line_before.strip() == "if weight_kg <= 5:"
    assert mutation.line_after.strip() == "if weight_kg < 5:"


def test_every_kind_produces_a_file_that_still_parses() -> None:
    for kind in CAUSE_CATEGORIES:
        mutation = mutate_function(SAMPLE, kind, "shipping_fee")
        assert mutation is not None, kind
        ast.parse(mutation.source)
        assert mutation.source != SAMPLE


def test_the_same_call_twice_gives_the_same_mutation() -> None:
    first = mutate_function(SAMPLE, "wrong_constant", "shipping_fee")
    second = mutate_function(SAMPLE, "wrong_constant", "shipping_fee")
    assert first.source == second.source
    assert first.line == second.line


def test_wrong_variable_swaps_to_a_name_in_scope() -> None:
    mutation = mutate_function(SAMPLE, "wrong_variable", "shipping_fee")
    assert mutation is not None
    assert mutation.new_text in ("express", "base")
    assert mutation.new_text != mutation.old_text


def test_remove_return_replaces_the_value_with_none() -> None:
    mutation = mutate_function(SAMPLE, "remove_return", "shipping_fee")
    assert mutation is not None
    assert mutation.new_text == "None"
    assert mutation.line_after.strip() == "return None"


def test_invert_condition_wraps_the_test() -> None:
    mutation = mutate_function(SAMPLE, "invert_condition", "shipping_fee")
    assert mutation is not None
    assert mutation.line_after.strip() == "if not (weight_kg <= 5):"


def test_unknown_function_returns_none() -> None:
    assert mutate_function(SAMPLE, "flip_comparison", "no_such_function") is None


def test_source_with_a_syntax_error_returns_none() -> None:
    assert mutate_function("def broken(:\n", "flip_comparison", "broken") is None


def test_module_functions_reads_only_top_level_functions() -> None:
    tree = ast.parse(SAMPLE)
    names = []
    for func in module_functions(tree):
        names.append(func.name)
    assert names == ["shipping_fee"]
