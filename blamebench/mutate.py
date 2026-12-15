"""One small edit per mutation kind, applied to one function at a time."""

from __future__ import annotations

import ast
from dataclasses import dataclass

FLIP_MAP = {"<": "<=", "<=": "<", ">": ">=", ">=": ">"}
OPERATOR_MAP = {"+": "-", "-": "+", "*": "//", "//": "*", "%": "//"}


@dataclass
class Mutation:
    kind: str
    function_name: str
    line: int
    old_text: str
    new_text: str
    line_before: str
    line_after: str
    source: str


def line_start_bytes(source: str) -> list[int]:
    """Byte offset of every line start, because ast columns count bytes."""
    starts = [0]
    total = 0
    for line in source.splitlines(keepends=True):
        total = total + len(line.encode("utf-8"))
        starts.append(total)
    return starts


def absolute_offset(starts: list[int], lineno: int, col_offset: int) -> int:
    return starts[lineno - 1] + col_offset


def node_span(node: ast.AST, starts: list[int]) -> tuple[int, int]:
    start = absolute_offset(starts, node.lineno, node.col_offset)
    end = absolute_offset(starts, node.end_lineno, node.end_col_offset)
    return start, end


def slice_text(source: str, start: int, end: int) -> str:
    data = source.encode("utf-8")
    return data[start:end].decode("utf-8")


def apply_edit(source: str, start: int, end: int, replacement: str) -> str:
    data = source.encode("utf-8")
    new_data = data[:start] + replacement.encode("utf-8") + data[end:]
    return new_data.decode("utf-8")


def source_line(source: str, lineno: int) -> str:
    lines = source.splitlines()
    if lineno < 1 or lineno > len(lines):
        return ""
    return lines[lineno - 1]


def module_functions(tree: ast.Module) -> list[ast.FunctionDef]:
    """Module-level functions only, which is how this project is written."""
    found = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found.append(node)
    return found


def function_line_count(func: ast.FunctionDef) -> int:
    return func.end_lineno - func.lineno + 1


def node_position(node: ast.AST) -> tuple[int, int]:
    return (node.lineno, node.col_offset)


def matches_kind(node: ast.AST, kind: str) -> bool:
    if kind == "flip_comparison":
        if not isinstance(node, ast.Compare):
            return False
        return len(node.ops) == 1 and isinstance(node.ops[0], (ast.Lt, ast.Gt, ast.LtE, ast.GtE))
    if kind == "swap_operator":
        return isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod))
    if kind == "wrong_variable":
        return isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    if kind == "wrong_constant":
        return isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool)
    if kind == "invert_condition":
        return isinstance(node, ast.If)
    if kind == "remove_return":
        return isinstance(node, ast.Return) and node.value is not None
    if kind == "store_name":
        return isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    return False


def collect_nodes(node: ast.AST, kind: str, found: list[ast.AST]) -> None:
    """Walk one function body and skip nested functions, classes and lambdas."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if matches_kind(child, kind):
            found.append(child)
        collect_nodes(child, kind, found)


def collect_body_nodes(func: ast.FunctionDef, kind: str, found: list[ast.AST]) -> None:
    """Start at the body, so annotations and defaults are never mutated."""
    for statement in func.body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if matches_kind(statement, kind):
            found.append(statement)
        collect_nodes(statement, kind, found)


def operator_span(left: ast.AST, right: ast.AST, source: str, starts: list[int]) -> tuple[int, int] | None:
    """The operator sits between the two operands, and operator nodes carry no position."""
    left_end = node_span(left, starts)[1]
    right_start = node_span(right, starts)[0]
    between = slice_text(source, left_end, right_start)
    token = between.strip().strip("()").strip()
    if not token:
        return None
    offset = between.find(token)
    if offset < 0:
        return None
    start = left_end + offset
    return (start, start + len(token))


def scope_names(func: ast.FunctionDef) -> list[str]:
    """Parameters first, then names the function assigns, so a swap stays in scope."""
    names = []
    for arg in func.args.posonlyargs + func.args.args + func.args.kwonlyargs:
        names.append(arg.arg)
    stored = []
    collect_body_nodes(func, "store_name", stored)
    for node in stored:
        if node.id not in names:
            names.append(node.id)
    return names


def next_constant(value: int) -> int:
    if value == 0:
        return 1
    if value == 1:
        return 0
    return value * 10


def build_edit(node: ast.AST, kind: str, source: str, starts: list[int], scope: list[str]) -> tuple[int, int, str] | None:
    """Return start, end and replacement for one node, or None when it cannot be mutated."""
    if kind == "flip_comparison":
        span = operator_span(node.left, node.comparators[0], source, starts)
        if span is None:
            return None
        start, end = span
        old_text = slice_text(source, start, end)
        if old_text not in FLIP_MAP:
            return None
        return start, end, FLIP_MAP[old_text]
    if kind == "swap_operator":
        span = operator_span(node.left, node.right, source, starts)
        if span is None:
            return None
        start, end = span
        old_text = slice_text(source, start, end)
        if old_text not in OPERATOR_MAP:
            return None
        return start, end, OPERATOR_MAP[old_text]
    if kind == "wrong_variable":
        start, end = node_span(node, starts)
        for name in scope:
            if name != node.id:
                return start, end, name
        return None
    if kind == "wrong_constant":
        start, end = node_span(node, starts)
        return start, end, str(next_constant(node.value))
    if kind == "invert_condition":
        start, end = node_span(node.test, starts)
        old_text = slice_text(source, start, end)
        if old_text.strip().startswith("not "):
            return None
        return start, end, "not (" + old_text + ")"
    if kind == "remove_return":
        start, end = node_span(node.value, starts)
        old_text = slice_text(source, start, end)
        if old_text.strip() == "None":
            return None
        return start, end, "None"
    return None


def mutate_function(source: str, kind: str, function_name: str) -> Mutation | None:
    """Build the first mutation of this kind inside one function, or None."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    starts = line_start_bytes(source)
    for func in module_functions(tree):
        if func.name != function_name:
            continue
        scope = scope_names(func)
        nodes = []
        collect_body_nodes(func, kind, nodes)
        nodes.sort(key=node_position)
        for node in nodes:
            edit = build_edit(node, kind, source, starts, scope)
            if edit is None:
                continue
            start, end, replacement = edit
            new_source = apply_edit(source, start, end, replacement)
            if new_source == source:
                continue
            try:
                ast.parse(new_source)
            except SyntaxError:
                continue
            return Mutation(
                kind=kind,
                function_name=func.name,
                line=node.lineno,
                old_text=slice_text(source, start, end),
                new_text=replacement,
                line_before=source_line(source, node.lineno),
                line_after=source_line(new_source, node.lineno),
                source=new_source,
            )
    return None


def function_source(source: str, func: ast.FunctionDef) -> str:
    lines = source.splitlines()
    return "\n".join(lines[func.lineno - 1:func.end_lineno])
