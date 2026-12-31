# SPDX-License-Identifier: Apache-2.0
"""Static schema contract for every vLLM custom op registered by this package.

vLLM's ``direct_register_custom_op`` calls PyTorch's ``infer_schema``.  A host-only
test environment without vLLM never executes that path, so an ``Any`` annotation,
``*args``/``**kwargs`` wrapper, or an annotation that cannot be resolved from the
registered function's module scope can pass every offline model test and still make
the real SM121 image fail at plugin registration.  This test locks that contract
without requiring vLLM or a GPU.
"""

from __future__ import annotations

import ast
import builtins
from pathlib import Path

PACKAGE_DIR = (
    Path(__file__).resolve().parents[1]
    / "packages"
    / "spark_nemochonk"
    / "spark_nemochonk"
)

_ALLOWED_ANNOTATION_NAMES = set(dir(builtins)) | {
    "torch",
    "typing",
    "Optional",
    "Sequence",
    "List",
    "Tuple",
    "Any",
    "LayerNameType",
}


def _call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Call):
        return _call_name(node.func)
    return None


def _collect_module_scope(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                for sub in ast.walk(target):
                    if isinstance(sub, ast.Name):
                        names.add(sub.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.Try):
            for sub in ast.walk(node):
                if isinstance(sub, (ast.Import, ast.ImportFrom)):
                    for alias in sub.names:
                        names.add((alias.asname or alias.name).split(".")[0])
                if isinstance(sub, ast.Assign):
                    for target in sub.targets:
                        if isinstance(target, ast.Name):
                            names.add(target.id)
    return names


def _annotation_problem(annotation: ast.expr | None) -> str | None:
    if annotation is None:
        return None
    for node in ast.walk(annotation):
        if isinstance(node, ast.Name) and node.id == "Any":
            return "uses Any (unsupported by torch._library.infer_schema)"
        if isinstance(node, ast.Attribute) and node.attr == "Any":
            return "uses Any (unsupported by torch._library.infer_schema)"
    roots = {
        node.id
        for node in ast.walk(annotation)
        if isinstance(node, ast.Name)
        and not isinstance(getattr(node, "ctx", None), ast.Load)
    }
    # Every Name loaded inside an annotation (including subscripts such as
    # torch.Tensor or Optional[torch.Tensor]) must resolve at module scope.
    loaded = {
        node.id
        for node in ast.walk(annotation)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }
    unresolved = sorted(
        name
        for name in loaded
        if name not in _ALLOWED_ANNOTATION_NAMES and name not in roots
    )
    if unresolved:
        return f"annotation references module-local/unresolvable name(s): {unresolved}"
    return None


def _check_function(fn: ast.FunctionDef | ast.AsyncFunctionDef, scope: set[str]) -> list[str]:
    problems: list[str] = []
    if fn.decorator_list:
        problems.append(
            "registered function is decorated; wrapper globals can break lazy annotation resolution"
        )
    if fn.args.vararg is not None or fn.args.kwarg is not None:
        problems.append("uses *args/**kwargs (infer_schema rejects varargs/varkwargs)")
    all_args = [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]
    for arg in all_args:
        issue = _annotation_problem(arg.annotation)
        if issue:
            problems.append(f"parameter {arg.arg!r} {issue}")
    issue = _annotation_problem(fn.returns)
    if issue:
        problems.append(f"return annotation {issue}")
    return problems


def _scan_file(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    scope = _collect_module_scope(tree)
    funcs: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs.setdefault(node.name, []).append(node)

    problems: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if _call_name(node.func) != "direct_register_custom_op":
            continue
        kws = {kw.arg: kw.value for kw in node.keywords if kw.arg}
        op_func = kws.get("op_func")
        if not isinstance(op_func, ast.Name):
            problems.append(
                f"{path.name}:{node.lineno}: op_func is not a plain function name"
            )
            continue
        candidates = funcs.get(op_func.id, [])
        if not candidates:
            problems.append(
                f"{path.name}:{node.lineno}: op_func {op_func.id!r} is not defined in this module"
            )
            continue
        for fn in candidates:
            for problem in _check_function(fn, scope):
                problems.append(f"{path.name}:{fn.lineno}: {op_func.id}: {problem}")

        fake_impl = kws.get("fake_impl")
        if isinstance(fake_impl, ast.Name):
            fake_candidates = funcs.get(fake_impl.id, [])
            if not fake_candidates:
                problems.append(
                    f"{path.name}:{node.lineno}: fake_impl {fake_impl.id!r} is not defined in this module"
                )
            for fn in fake_candidates:
                for problem in _check_function(fn, scope):
                    problems.append(f"{path.name}:{fn.lineno}: {fake_impl.id}: {problem}")
        elif isinstance(fake_impl, ast.Constant) and fake_impl.value is None:
            pass
        elif fake_impl is not None:
            problems.append(
                f"{path.name}:{node.lineno}: fake_impl is not a plain function name or None"
            )
    return problems


def test_direct_register_custom_op_functions_are_schema_compatible() -> None:
    problems: list[str] = []
    files = sorted(PACKAGE_DIR.glob("*.py"))
    assert files, f"no package modules found under {PACKAGE_DIR}"
    for path in files:
        problems.extend(_scan_file(path))
    assert not problems, "vLLM custom-op schema violations:\n" + "\n".join(problems)
