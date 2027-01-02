# results: gemini-3.1-flash-lite on 162 injected cases, after the one prompt change

model: gemini-3.1-flash-lite

date: 2026-12-17

cases: 162

| metric | value | 95% interval |
| --- | --- | --- |
| top-1 function accuracy | 0.7099 | [0.6358, 0.7743] |
| line number accuracy (headline) | 0.3704 | [0.2998, 0.4469] |
| evidence line accuracy, quoted text exactly | 0.1111 | [0.0714, 0.1688] |
| category accuracy | 0.5494 | [0.4725, 0.624] |
| change type accuracy | 0.5494 | [0.4725, 0.624] |
| valid JSON | 1.0 | [0.9768, 1.0] |

Read a difference between two runs as real only when the intervals do not overlap and a paired test on the same cases agrees.

## trivial baselines on this eval split

| baseline | value |
| --- | --- |
| always the most common function | 0.0309 |
| always the most common category | 0.321 |

## confusion, true kind against predicted kind

| true | flip_comparison | swap_operator | wrong_variable | wrong_constant | invert_condition | remove_return |
| --- | --- | --- | --- | --- | --- | --- |
| flip_comparison | 1 | 0 | 1 | 2 | 1 | 0 |
| swap_operator | 0 | 12 | 0 | 2 | 1 | 0 |
| wrong_variable | 0 | 1 | 34 | 8 | 0 | 8 |
| wrong_constant | 0 | 0 | 1 | 6 | 1 | 2 |
| invert_condition | 0 | 2 | 6 | 10 | 4 | 10 |
| remove_return | 0 | 0 | 11 | 4 | 1 | 32 |

## wrong answers to read

### flip_comparison in tabulate/__init__.py::_is_separating_line

truth: line 129, change change_operator

answer: {'cause_category': 'wrong_variable', 'suspect_function': 'tabulate/__init__.py::_is_separating_line', 'evidence_line': 'tabulate/__init__.py:127:row_type = type(row)', 'change_type': 'swap_names', 'confidence': 0.8}

test output:

```
FAILED test/test_input.py::test_py37orlater_list_of_dataclasses_with_separating_line
E   AttributeError: 'str' object has no attribute 'name'
```

### swap_operator in blamegate/patch.py::condition_variants

truth: line 101, change change_operator

answer: {'cause_category': 'invert_condition', 'suspect_function': 'blamegate/patch.py::condition_variants', 'evidence_line': 'blamegate/patch.py:104:found.append(head + "not (" + body[:-1].strip() + "):")', 'change_type': 'invert_condition', 'confidence': 0.9}

test output:

```
FAILED tests/test_patch.py::test_condition_variants_wrap_the_test - Assertion...
E   AssertionError: assert '    if not (weight_kg < 5):' in [' not (weight_kg < 5):']
```

### wrong_variable in tabulate/__init__.py::_isconvertible

truth: line 870, change swap_names

answer: {'cause_category': 'wrong_constant', 'suspect_function': 'tabulate/__init__.py::simple_separated_format', 'evidence_line': 'tabulate/__init__.py:828: padding=0,', 'change_type': 'change_constant', 'confidence': 0.8}

test output:

```
FAILED README.md::README.md
```

