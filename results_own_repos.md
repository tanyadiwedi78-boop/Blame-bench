# results: gemini-3.1-flash-lite on 162 injected cases

model: gemini-3.1-flash-lite

date: 2026-12-17

cases: 162

| metric | value |
| --- | --- |
| top-1 function accuracy | 0.7407 |
| evidence line accuracy | 0.2531 |
| category accuracy | 0.5741 |
| change type accuracy | 0.5741 |
| valid JSON | 1.0 |

## trivial baselines on this eval split

| baseline | value |
| --- | --- |
| always the most common function | 0.0309 |
| always the most common category | 0.321 |

## confusion, true kind against predicted kind

| true | flip_comparison | swap_operator | wrong_variable | wrong_constant | invert_condition | remove_return |
| --- | --- | --- | --- | --- | --- | --- |
| flip_comparison | 3 | 0 | 0 | 1 | 1 | 0 |
| swap_operator | 0 | 12 | 0 | 2 | 1 | 0 |
| wrong_variable | 1 | 1 | 35 | 6 | 1 | 8 |
| wrong_constant | 2 | 0 | 1 | 5 | 0 | 2 |
| invert_condition | 2 | 1 | 6 | 9 | 5 | 9 |
| remove_return | 1 | 0 | 8 | 6 | 0 | 33 |

## wrong answers to read

### flip_comparison in toolz/_signatures.py::check_arity

truth: line 721, change change_operator

answer: {'cause_category': 'invert_condition', 'suspect_function': 'toolz/_signatures.py::_is_arity', 'evidence_line': 'toolz/_signatures.py:730:if all(checks):', 'change_type': 'invert_condition', 'confidence': 0.9}

test output:

```
FAILED toolz/tests/test_inspect_args.py::test_is_arity - assert False is None
E   assert False is None
E    +  where False = is_arity(2, range)
```

### swap_operator in boltons/fileutils.py::rotate_file

truth: line 715, change change_operator

answer: {'cause_category': 'wrong_constant', 'suspect_function': 'boltons/fileutils.py::rotate_file', 'evidence_line': 'boltons/fileutils.py:713:for i in range(1, keep + 1):', 'change_type': 'change_constant', 'confidence': 0.8}

test output:

```
FAILED tests/test_fileutils.py::test_rotate_file_full_rotation - AssertionErr...
E   AssertionError: assert 'test content 4' == 'test content 3'
E     - test content 3
```

### wrong_variable in tabulate/__init__.py::_isconvertible

truth: line 870, change swap_names

answer: {'cause_category': 'wrong_constant', 'suspect_function': 'tabulate/__init__.py::simple_separated_format', 'evidence_line': 'tabulate/__init__.py:828: padding=0,', 'change_type': 'change_constant', 'confidence': 0.8}

test output:

```
FAILED README.md::README.md
```

