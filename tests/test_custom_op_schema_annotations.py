# SPDX-License-Identifier: Apache-2.0
"""Offline schema gate for every `direct_register_custom_op` impl/fake (Wave-13 hardening).

The SM121 hardware boot failure (`load_general_plugins()` -> `tp_padding.py` ->
`direct_register_custom_op`) was invisible to M3 tests because the offline suites mocked
`direct_register_custom_op` without ever running PyTorch's `infer_schema`.  Real vLLM
registers the functions as `torch.library.custom_op`, whose `infer_schema` rejects:

* `typing.Any` annotations (including `Optional[Any]` and `tuple[Any, Any]`),
* `*args` / `**kwargs` signatures,
* missing annotations,
* annotations that cannot be lazily resolved from the registered function's globals
  (e.g. a decorated wrapper whose ``__globals__`` belong to vLLM rather than our module),
* tuple-typed *parameters* (PyTorch only supports tuple *returns*).

This module statically scans every `direct_register_custom_op(...)` call in the package
(including local/nested functions and the functions they are bound to) and every
added registration in ``patches/vllm/*.patch``, rejects those hazards, and additionally
runs the real ``torch.library.infer_schema`` over each package op function via a
synthetic binding of its annotations.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import pathlib
import re
import typing

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "packages" / "spark_nemochonk" / "spark_nemochonk"
PATCHES_ROOT = REPO_ROOT / "patches"

_PRIMITIVES = {"int", "float", "bool", "str"}
_TUPLE_PARAM_UNSUPPORTED = {"tuple", "Tuple"}


class _StaticError(AssertionError):
    """A schema hazard in a registered custom op."""


@dataclass
class _ResolvedOp:
    path: pathlib.Path
    call_lineno: int
    op_name: str | None
    role: str
    func_name: str
    func_lineno: int
    func: ast.FunctionDef | ast.AsyncFunctionDef


class _Scope:
    __slots__ = ("node", "parent", "defs", "assigns", "reg_aliases")

    def __init__(self, node: ast.AST, parent: "_Scope | None") -> None:
        self.node = node
        self.parent = parent
        self.defs: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]] = {}
        self.assigns: dict[str, list[tuple[int, ast.expr]]] = {}
        self.reg_aliases: set[str] = set()


def _collect_import(stmt: ast.ImportFrom, scope: _Scope) -> None:
    if stmt.module == "vllm.utils.torch_utils":
        for alias in stmt.names:
            if alias.name == "direct_register_custom_op":
                scope.reg_aliases.add(alias.asname or alias.name)


def _collect_statement(stmt: ast.stmt, scope: _Scope) -> None:
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
        scope.defs.setdefault(stmt.name, []).append(stmt)
        return
    if isinstance(stmt, ast.ClassDef):
        return
    if isinstance(stmt, ast.Assign):
        for target in stmt.targets:
            if isinstance(target, ast.Name):
                scope.assigns.setdefault(target.id, []).append((stmt.lineno, stmt.value))
    elif (
        isinstance(stmt, ast.AnnAssign)
        and isinstance(stmt.target, ast.Name)
        and stmt.value is not None
    ):
        scope.assigns.setdefault(stmt.target.id, []).append((stmt.lineno, stmt.value))
    elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
        if isinstance(stmt, ast.ImportFrom):
            _collect_import(stmt, scope)
    for field in ("body", "orelse", "finalbody"):
        sub = getattr(stmt, field, None)
        if isinstance(sub, list) and not isinstance(
            stmt, (ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            for child in sub:
                _collect_statement(child, scope)
    for handler in getattr(stmt, "handlers", []) or []:
        for child in handler.body:
            _collect_statement(child, scope)


def _is_registration_call(node: ast.Call, scope: _Scope) -> bool:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id == "direct_register_custom_op" or func.id in scope.reg_aliases
    if isinstance(func, ast.Attribute):
        return func.attr == "direct_register_custom_op"
    return False


def _find_registrations(
    tree: ast.AST,
) -> list[tuple[ast.Call, _Scope]]:
    """Return every `direct_register_custom_op` call paired with its enclosing scope."""
    root = _Scope(tree, None)
    calls: list[tuple[ast.Call, _Scope]] = []

    def scan(node: ast.AST, scope: _Scope) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return
        if isinstance(node, ast.Call) and _is_registration_call(node, scope):
            calls.append((node, scope))
        for child in ast.iter_child_nodes(node):
            scan(child, scope)

    def walk_scope(node: ast.Module | ast.FunctionDef | ast.AsyncFunctionDef, scope: _Scope) -> None:
        for stmt in node.body:
            _collect_statement(stmt, scope)
        for stmt in node.body:
            scan(stmt, scope)
        for stmt in node.body:
            _walk_nested(stmt, scope)

    def _walk_nested(node: ast.AST, scope: _Scope) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            child = _Scope(node, scope)
            walk_scope(node, child)
            return
        for child in ast.iter_child_nodes(node):
            _walk_nested(child, scope)

    walk_scope(tree, root)  # type: ignore[arg-type]
    return calls


def _resolve_impl(
    expr: ast.expr,
    scope: _Scope,
    call_lineno: int,
    *,
    depth: int = 0,
) -> ast.FunctionDef | ast.AsyncFunctionDef:
    if depth > 8:
        raise _StaticError(f"unresolvable alias cycle for {ast.unparse(expr)!r}")
    if isinstance(expr, ast.Lambda):
        raise _StaticError("lambda passed as op_func/fake_impl has no annotations")
    if not isinstance(expr, ast.Name):
        raise _StaticError(
            f"expression-passed op_func/fake_impl {ast.unparse(expr)!r} is not statically resolvable"
        )
    current: _Scope | None = scope
    first = True
    while current is not None:
        candidates = [
            fn
            for fn in current.defs.get(expr.id, [])
            if not (first and fn.lineno > call_lineno)
        ]
        if candidates:
            return candidates[-1]
        values = [
            (lineno, value)
            for lineno, value in current.assigns.get(expr.id, [])
            if not (first and lineno > call_lineno)
        ]
        if values:
            lineno, value = values[-1]
            if isinstance(value, ast.Name):
                return _resolve_impl(value, current, lineno, depth=depth + 1)
            raise _StaticError(
                f"expression-passed impl alias {expr.id} = {ast.unparse(value)!r} "
                "is not statically resolvable"
            )
        current = current.parent
        first = False
    raise _StaticError(f"unresolved registered function name {expr.id!r}")


class _AnnotationChecker:
    """Validates a single annotation against the PyTorch custom-op schema surface."""

    def __init__(self, aliases: dict[str, tuple[str | None, str | None]]) -> None:
        self.aliases = aliases
        self.uses_layer_name = False

    def _is_any(self, name: str) -> bool:
        if name == "Any":
            return True
        module, original = self.aliases.get(name, (None, None))
        return module == "typing" and original == "Any"

    def _is_tensor_alias(self, name: str) -> bool:
        module, original = self.aliases.get(name, (None, None))
        return module == "torch" and original == "Tensor"

    def check(
        self,
        expr: ast.expr,
        *,
        position: str,
        decorated: bool,
    ) -> None:
        def fail(message: str) -> typing.NoReturn:
            raise _StaticError(message)

        def visit(node: ast.expr, pos: str) -> None:
            if isinstance(node, ast.Constant):
                if node.value is None:
                    if pos == "return":
                        return
                    fail("bare `None` parameter annotation")
                fail(f"unsupported constant annotation {node.value!r}")
            if isinstance(node, ast.Name):
                if self._is_any(node.id):
                    fail("uses `typing.Any`, which `torch.library.infer_schema` rejects")
                if node.id in _PRIMITIVES:
                    return
                if self._is_tensor_alias(node.id):
                    return
                if node.id == "LayerNameType":
                    if decorated:
                        fail(
                            "decorated wrapper cannot lazily resolve module-local "
                            "`LayerNameType`; register a plainly-defined typed shim"
                        )
                    self.uses_layer_name = True
                    return
                module, original = self.aliases.get(node.id, (None, None))
                if module in {"typing", "torch", "collections.abc"} and original in {
                    "Optional",
                    "Union",
                    "List",
                    "Tuple",
                    "Sequence",
                    "Tensor",
                    "Any",
                }:
                    fail(f"bare `{original}` without type arguments")
                fail(f"unresolvable annotation name {node.id!r}")
            if isinstance(node, ast.Attribute):
                base = node.value.id if isinstance(node.value, ast.Name) else None
                if base == "torch" and node.attr == "Tensor":
                    return
                if base == "torch" and node.attr in {"dtype", "device"}:
                    return
                if base in {"typing", "t"} and node.attr == "Any":
                    fail("uses `typing.Any`, which `torch.library.infer_schema` rejects")
                if base == "typing" and node.attr in {
                    "Optional",
                    "Union",
                    "List",
                    "Tuple",
                    "Sequence",
                }:
                    fail(f"bare `typing.{node.attr}` without type arguments")
                fail(f"unresolvable annotation attribute {ast.unparse(node)!r}")
            if isinstance(node, ast.Subscript):
                base = node.value
                base_name = (
                    base.id
                    if isinstance(base, ast.Name)
                    else (base.attr if isinstance(base, ast.Attribute) else None)
                )
                if base_name in {"Optional", "Union"}:
                    elements = (
                        list(node.slice.elts)
                        if isinstance(node.slice, ast.Tuple)
                        else [node.slice]
                    )
                    if not elements:
                        fail("empty Optional/Union annotation")
                    for element in elements:
                        visit(element, pos)
                    return
                if base_name in {"list", "List", "Sequence", "tuple", "Tuple"}:
                    if base_name in _TUPLE_PARAM_UNSUPPORTED and pos == "param":
                        fail("tuple parameters are unsupported by `torch.library.infer_schema`")
                    elements = (
                        list(node.slice.elts)
                        if isinstance(node.slice, ast.Tuple)
                        else [node.slice]
                    )
                    for element in elements:
                        visit(element, "return" if pos == "return" else "param")
                    return
                fail(f"unsupported subscript annotation {ast.unparse(node)!r}")
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
                visit(node.left, pos)
                visit(node.right, pos)
                return
            fail(f"unsupported annotation expression {ast.unparse(node)!r}")

        visit(expr, position)


def _module_aliases(tree: ast.Module) -> dict[str, tuple[str | None, str | None]]:
    aliases: dict[str, tuple[str | None, str | None]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                aliases[alias.asname or alias.name] = (node.module, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                aliases[alias.asname or alias.name.split(".")[0]] = (alias.name, None)
    return aliases


def _layer_name_evidence(tree: ast.Module) -> tuple[bool, bool, bool]:
    """Return `(has_any_fallback, imports_vllm_layer_name, rebinds_from_vllm)`."""
    has_fallback = False
    imports_vllm = False
    rebinds = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "vllm.utils.torch_utils":
            if any(alias.name == "LayerNameType" for alias in node.names):
                imports_vllm = True
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if not (isinstance(target, ast.Name) and target.id == "LayerNameType"):
                    continue
                value = node.value
                is_any = (isinstance(value, ast.Name) and value.id == "Any") or (
                    isinstance(value, ast.Attribute) and value.attr == "Any"
                )
                if is_any:
                    has_fallback = True
                elif isinstance(value, ast.Name):
                    rebinds = True
    return has_fallback, imports_vllm, rebinds


def _analyze_source(
    source: str,
    filename: str,
) -> tuple[list[str], list[_ResolvedOp]]:
    """Statically validate every registration in one Python source text."""
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:  # pragma: no cover - syntax is covered by py_compile
        return [f"{filename}: syntax error: {exc}"], []
    aliases = _module_aliases(tree)
    has_fallback, imports_vllm, rebinds = _layer_name_evidence(tree)
    errors: list[str] = []
    entries: list[_ResolvedOp] = []
    calls = _find_registrations(tree)
    for call, scope in calls:
        kwargs = {kw.arg: kw.value for kw in call.keywords if kw.arg is not None}
        positional = list(call.args)
        op_name_expr = kwargs.get("op_name", positional[0] if positional else None)
        op_name = (
            op_name_expr.value
            if isinstance(op_name_expr, ast.Constant) and isinstance(op_name_expr.value, str)
            else None
        )
        roles: list[tuple[str, ast.expr]] = []
        for role in ("op_func", "fake_impl"):
            if role in kwargs:
                roles.append((role, kwargs[role]))
        if "op_func" not in kwargs and len(positional) >= 2:
            roles.append(("op_func", positional[1]))
        if "fake_impl" not in kwargs and len(positional) >= 3:
            roles.append(("fake_impl", positional[2]))
        if not any(role == "op_func" for role, _ in roles):
            errors.append(f"{filename}:{call.lineno}: {op_name}: missing op_func")
            continue
        for role, expr in roles:
            try:
                func = _resolve_impl(expr, scope, call.lineno)
                decorators = [ast.unparse(d) for d in func.decorator_list]
                if decorators:
                    raise _StaticError(
                        f"decorated wrapper {func.name} ({', '.join(decorators)}): a wrapper's "
                        "`__globals__` may not resolve our module's annotations; register a "
                        "plainly-defined typed shim"
                    )
                params = (
                    func.args.posonlyargs + func.args.args + func.args.kwonlyargs
                )
                if func.args.vararg is not None or func.args.kwarg is not None:
                    raise _StaticError(
                        f"{func.name}: `*args`/`**kwargs` are unsupported by infer_schema"
                    )
                if func.returns is None:
                    raise _StaticError(f"{func.name}: missing return annotation")
                checker = _AnnotationChecker(aliases)
                for arg in params:
                    if arg.annotation is None:
                        raise _StaticError(f"{func.name}: missing annotation for `{arg.arg}`")
                    checker.check(
                        arg.annotation, position="param", decorated=bool(decorators)
                    )
                checker.check(
                    func.returns, position="return", decorated=bool(decorators)
                )
                if checker.uses_layer_name and not (
                    has_fallback and imports_vllm and rebinds
                ):
                    raise _StaticError(
                        f"{func.name}: `LayerNameType` must be rebound from "
                        "`vllm.utils.torch_utils.LayerNameType` before registration "
                        f"(fallback={has_fallback}, import={imports_vllm}, rebind={rebinds})"
                    )
            except _StaticError as exc:
                errors.append(
                    f"{filename}:{call.lineno}: {op_name}: {role}: {exc}"
                )
                continue
            entries.append(
                _ResolvedOp(
                    path=pathlib.Path(filename),
                    call_lineno=call.lineno,
                    op_name=op_name,
                    role=role,
                    func_name=func.name,
                    func_lineno=func.lineno,
                    func=func,
                )
            )
    return errors, entries


def _dynamic_schema_check(func: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Run real `torch.library.infer_schema` on a synthetically bound copy of `func`."""
    import copy

    import torch

    node = copy.deepcopy(func)
    node.decorator_list = []
    node.name = "_schema_probe"
    module = ast.Module(body=[node], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace: dict[str, typing.Any] = {
        "__builtins__": __builtins__,
        "torch": torch,
        "typing": typing,
        "Optional": typing.Optional,
        "Union": typing.Union,
        "List": typing.List,
        "Tuple": typing.Tuple,
        "Sequence": typing.Sequence,
        "Any": typing.Any,
        # Matches `tests/test_wave2b_sm121_gdp_and_pretrim.py` and real vLLM (a str-like
        # opaque layer name accepted by infer_schema once rebound from vllm.torch_utils).
        "LayerNameType": str,
    }
    exec(compile(module, "<custom-op-schema-probe>", "exec"), namespace)
    probe = namespace["_schema_probe"]
    return str(torch.library.infer_schema(probe, mutates_args=()))


def test_every_package_custom_op_registration_has_schema_valid_annotations() -> None:
    """No `Any`, varargs, decorated wrappers, or unresolvable annotations in the package."""
    errors: list[str] = []
    entries: list[_ResolvedOp] = []
    files = sorted(PKG_ROOT.rglob("*.py"))
    assert files, "no package Python files found"
    for path in files:
        file_errors, file_entries = _analyze_source(
            path.read_text(encoding="utf-8"), str(path.relative_to(REPO_ROOT))
        )
        errors.extend(file_errors)
        entries.extend(file_entries)
    assert not errors, "Unsafe custom-op registrations:\n" + "\n".join(errors)

    # Guard against the scanner silently finding nothing after a refactor.
    assert len(entries) >= 25, f"only {len(entries)} custom-op impls/fakes were discovered"
    by_file = {entry.path.name for entry in entries}
    assert {
        "tp_padding.py",
        "fused_roce_wideresidual.py",
        "moe_router.py",
        "sm121_dsa.py",
        "sm121_gdp.py",
        "bf12_lossless.py",
    } <= by_file, f"missing expected registration files: {sorted(by_file)}"
    registered = {(entry.op_name, entry.role) for entry in entries}
    for expected in (
        ("nemochonk_mtp_fused_prologue", "op_func"),
        ("nemochonk_mtp_fused_prologue", "fake_impl"),
        ("nemochonk_roce_doorbell_begin", "op_func"),
        ("nemochonk_roce_doorbell_end", "op_func"),
        ("sm121_sigmoid_bias_topk", "op_func"),
        ("sm121_bf16_gate_sigmoid_bias_topk", "op_func"),
        ("nemochonk_sm121_indexer_prologue", "op_func"),
        ("mistral_large5_gdp_attention_and_norm", "op_func"),
        ("nemochonk_trunk_fused_prologue", "op_func"),
        ("nemochonk_trunk_fused_prologue", "fake_impl"),
    ):
        assert expected in registered, f"expected registration {expected} not discovered"

    # Exercise the actual hardware failure path: `torch.library.infer_schema` on every
    # discovered impl/fake (including nested/local ones, reconstructed synthetically).
    schema_failures: list[str] = []
    for entry in entries:
        try:
            schema = _dynamic_schema_check(entry.func)
        except Exception as exc:  # noqa: BLE001 - surface every schema failure
            schema_failures.append(
                f"{entry.path.name}:{entry.func_lineno} {entry.func_name} "
                f"({entry.op_name} {entry.role}): {type(exc).__name__}: {exc}"
            )
            continue
        assert schema, f"empty schema for {entry.func_name}"
    assert not schema_failures, "infer_schema rejected:\n" + "\n".join(schema_failures)


# ---------------------------------------------------------------------------
# vLLM patch registrations (the other half of the hardware import surface)
# ---------------------------------------------------------------------------

_PATCH_ALLOWED_NAMES = {
    "torch",
    "Tensor",
    "int",
    "float",
    "bool",
    "str",
    "None",
    "Optional",
    "Union",
    "List",
    "Tuple",
    "Sequence",
    "tuple",
    "list",
    "LayerNameType",
}


def _patch_sections(patch_path: pathlib.Path) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    target: str | None = None
    added: list[str] = []
    for line in patch_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("diff --git "):
            if target is not None:
                sections.append((target, "\n".join(added)))
            match = re.search(r" b/(.+)$", line)
            target = match.group(1) if match else line
            added = []
        elif line.startswith("+++ "):
            continue
        elif line.startswith("+"):
            added.append(line[1:])
    if target is not None:
        sections.append((target, "\n".join(added)))
    return sections


def _patch_signatures(text: str) -> dict[str, ast.FunctionDef]:
    signatures: dict[str, ast.FunctionDef] = {}
    for match in re.finditer(r"^def ([A-Za-z_][A-Za-z0-9_]*)\(([\s\S]*?)\)\s*(->[^:\n]+)?:", text, re.M):
        name = match.group(1)
        header = text[match.start() : match.end()]
        try:
            tree = ast.parse(header.rstrip(":") + ":\n    pass\n")
        except SyntaxError:
            continue
        signatures[name] = tree.body[0]  # type: ignore[assignment]
    return signatures


def _annotation_names(node: ast.expr) -> set[str]:
    names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}
    return names


def _validate_patch_text(
    target: str,
    text: str,
    *,
    fallback_signatures: dict[str, ast.FunctionDef],
    fallback_aliases: set[str],
) -> tuple[list[str], int]:
    errors: list[str] = []
    calls: list[tuple[str, str]] = []
    for match in re.finditer(r"direct_register_custom_op\(([\s\S]*?)\n\)", text):
        body = match.group(1)
        for key in ("op_func", "fake_impl"):
            found = re.search(rf"{key}\s*=\s*([A-Za-z_][A-Za-z0-9_]*)", body)
            if found:
                calls.append((key, found.group(1)))
    if not calls:
        return errors, 0
    signatures = _patch_signatures(text)
    aliases = {
        name
        for name in re.findall(
            r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:tuple|list|Union|Optional)\[",
            text,
            re.M,
        )
    }
    allowed = _PATCH_ALLOWED_NAMES | aliases | fallback_aliases
    for role, name in calls:
        fn = signatures.get(name) or fallback_signatures.get(name)
        if fn is None:
            errors.append(f"{target}: {role}={name}: definition not found in added patch lines")
            continue
        problems: list[str] = []
        if fn.args.vararg is not None or fn.args.kwarg is not None:
            problems.append("`*args`/`**kwargs` unsupported")
        for arg in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs:
            if arg.annotation is None:
                problems.append(f"missing annotation for `{arg.arg}`")
                continue
            names = _annotation_names(arg.annotation)
            if "Any" in names:
                problems.append(f"`Any` in `{arg.arg}`")
            unknowns = names - allowed
            if unknowns:
                problems.append(f"unknown annotation names {sorted(unknowns)} in `{arg.arg}`")
        if fn.returns is None:
            problems.append("missing return annotation")
        else:
            names = _annotation_names(fn.returns)
            if "Any" in names:
                problems.append("`Any` in return annotation")
            unknowns = names - allowed
            if unknowns:
                problems.append(f"unknown annotation names {sorted(unknowns)} in return")
        if problems:
            errors.append(f"{target}: {role}={name}: " + "; ".join(problems))
    return errors, len(calls)


def test_vllm_patch_added_custom_op_registrations_reject_any_and_varargs() -> None:
    patches = sorted(PATCHES_ROOT.rglob("*.patch"))
    assert patches, "no vLLM patches found"
    errors: list[str] = []
    checked = 0
    for patch in patches:
        sections = _patch_sections(patch)
        global_signatures: dict[str, ast.FunctionDef] = {}
        global_aliases: set[str] = set()
        for _target, text in sections:
            global_signatures.update(_patch_signatures(text))
            global_aliases.update(
                re.findall(
                    r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:tuple|list|Union|Optional)\[",
                    text,
                    re.M,
                )
            )
        for target, text in sections:
            if "direct_register_custom_op(" not in text:
                continue
            section_errors, count = _validate_patch_text(
                target,
                text,
                fallback_signatures=global_signatures,
                fallback_aliases=global_aliases,
            )
            errors.extend(f"{patch.name}: {error}" for error in section_errors)
            checked += count
    assert not errors, "Unsafe patch-added custom-op registrations:\n" + "\n".join(errors)
    assert checked >= 10, f"only {checked} patch-added registrations were discovered"


# ---------------------------------------------------------------------------
# Self-checks: prove the static gate actually rejects the known hardware hazards
# ---------------------------------------------------------------------------

_BAD_SOURCES: list[tuple[str, str]] = [
    (
        "Any parameter",
        "def reg():\n"
        "    from vllm.utils.torch_utils import direct_register_custom_op\n"
        "    def _op(x: Any) -> torch.Tensor: ...\n"
        "    def _fake(x: Any) -> torch.Tensor: ...\n"
        "    direct_register_custom_op(op_name='bad_any', op_func=_op, fake_impl=_fake)\n",
    ),
    (
        "Optional[Any]",
        "def reg():\n"
        "    from vllm.utils.torch_utils import direct_register_custom_op\n"
        "    def _op(x: Optional[Any]) -> torch.Tensor: ...\n"
        "    direct_register_custom_op(op_name='bad_opt_any', op_func=_op)\n",
    ),
    (
        "Any in tuple return",
        "def reg():\n"
        "    from vllm.utils.torch_utils import direct_register_custom_op\n"
        "    def _op(x: torch.Tensor) -> tuple[Any, Any]: ...\n"
        "    direct_register_custom_op(op_name='bad_ret_any', op_func=_op)\n",
    ),
    (
        "varargs",
        "def reg():\n"
        "    from vllm.utils.torch_utils import direct_register_custom_op\n"
        "    def _op(x: torch.Tensor, *rest) -> torch.Tensor: ...\n"
        "    direct_register_custom_op(op_name='bad_varargs', op_func=_op)\n",
    ),
    (
        "missing annotation",
        "def reg():\n"
        "    from vllm.utils.torch_utils import direct_register_custom_op\n"
        "    def _op(x) -> torch.Tensor: ...\n"
        "    direct_register_custom_op(op_name='bad_missing', op_func=_op)\n",
    ),
    (
        "unresolvable annotation name",
        "def reg():\n"
        "    from vllm.utils.torch_utils import direct_register_custom_op\n"
        "    def _op(x: MysteryType) -> torch.Tensor: ...\n"
        "    direct_register_custom_op(op_name='bad_unresolved', op_func=_op)\n",
    ),
    (
        "decorated wrapper",
        "def reg():\n"
        "    from vllm.utils.torch_utils import direct_register_custom_op\n"
        "    @eager_break_during_capture\n"
        "    def _op(x: torch.Tensor) -> torch.Tensor: ...\n"
        "    direct_register_custom_op(op_name='bad_wrapped', op_func=_op)\n",
    ),
    (
        "expression-passed impl",
        "def reg():\n"
        "    from vllm.utils.torch_utils import direct_register_custom_op\n"
        "    def _op(x: torch.Tensor) -> torch.Tensor: ...\n"
        "    direct_register_custom_op(op_name='bad_expr', op_func=(_op if True else _op))\n",
    ),
    (
        "LayerNameType without vLLM rebind",
        "LayerNameType: Any = Any\n"
        "def reg():\n"
        "    from vllm.utils.torch_utils import direct_register_custom_op\n"
        "    def _op(x: torch.Tensor, layer_name: LayerNameType) -> torch.Tensor: ...\n"
        "    direct_register_custom_op(op_name='bad_layer', op_func=_op)\n",
    ),
    (
        "tuple parameter",
        "def reg():\n"
        "    from vllm.utils.torch_utils import direct_register_custom_op\n"
        "    def _op(x: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor: ...\n"
        "    direct_register_custom_op(op_name='bad_tuple_param', op_func=_op)\n",
    ),
]


@pytest.mark.parametrize(("label", "source"), _BAD_SOURCES, ids=[label for label, _ in _BAD_SOURCES])
def test_static_gate_rejects_known_bad_custom_op_signatures(label: str, source: str) -> None:
    errors, entries = _analyze_source(source, f"<{label}>.py")
    assert errors, f"static gate failed to reject: {label}"
    assert entries == [] or all("bad_" not in (e.op_name or "") for e in entries)


def test_static_gate_accepts_valid_shapes_and_layer_name_rebind() -> None:
    good = (
        "LayerNameType: Any = Any\n"
        "def reg():\n"
        "    from vllm.utils.torch_utils import LayerNameType as _VllmLayerNameType\n"
        "    from vllm.utils.torch_utils import direct_register_custom_op\n"
        "    global LayerNameType\n"
        "    LayerNameType = _VllmLayerNameType\n"
        "    def _op(x: torch.Tensor, bias: Optional[torch.Tensor], n: int, "
        "scale: float, flag: bool) -> tuple[torch.Tensor, torch.Tensor]: ...\n"
        "    def _fake(x: torch.Tensor, bias: Optional[torch.Tensor], n: int, "
        "scale: float, flag: bool) -> tuple[torch.Tensor, torch.Tensor]: ...\n"
        "    def _layer(x: torch.Tensor, layer_name: LayerNameType) -> None: ...\n"
        "    direct_register_custom_op(op_name='good', op_func=_op, fake_impl=_fake)\n"
        "    direct_register_custom_op(op_name='good_layer', op_func=_layer)\n"
    )
    errors, entries = _analyze_source(good, "<good>.py")
    assert not errors, errors
    assert {e.op_name for e in entries} == {"good", "good_layer"}
    for entry in entries:
        assert _dynamic_schema_check(entry.func)
