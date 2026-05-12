"""Objective correctness checks for locked coding tasks.

The hidden cases live in prompts.coding_hidden_tests so the test contract is
versioned with the prompt fixtures. This module provides the small evaluator
used later to build the §6.7 correct-only classifier subset.
"""
from __future__ import annotations

import dis
from dataclasses import dataclass
from types import CodeType, MappingProxyType
from typing import Any, Mapping

from prompts import coding_hidden_tests as cases


@dataclass(frozen=True)
class CorrectnessResult:
    prompt_id: str
    passed: bool
    checks_passed: int
    checks_total: int
    error: str | None = None


def _callable(namespace: Mapping[str, Any], *names: str):
    for name in names:
        obj = namespace.get(name)
        if callable(obj):
            return obj
    raise KeyError(f"none of expected callables found: {', '.join(names)}")


def _result(prompt_id: str, checks: list[bool], error: str | None = None) -> CorrectnessResult:
    return CorrectnessResult(
        prompt_id=prompt_id,
        passed=bool(checks) and all(checks) and error is None,
        checks_passed=sum(1 for ok in checks if ok),
        checks_total=len(checks),
        error=error,
    )


def _function_for_attr(cls: type, name: str):
    obj = cls.__dict__.get(name)
    if isinstance(obj, (staticmethod, classmethod)):
        obj = obj.__func__
    if callable(obj) and hasattr(obj, "__code__"):
        return obj
    return None


def _code_objects(code: CodeType):
    yield code
    for const in code.co_consts:
        if isinstance(const, CodeType):
            yield from _code_objects(const)


def _c4_structural_o1_error(cls: type) -> str | None:
    """Conservative structural guard for C4's O(1) get/put requirement."""
    disallowed_method_names = {
        "count",
        "index",
        "items",
        "keys",
        "remove",
        "sort",
        "values",
    }
    disallowed_global_names = {"iter", "list", "next", "sorted"}
    pending = ["get", "put"]
    seen: set[str] = set()
    while pending:
        method_name = pending.pop()
        if method_name in seen:
            continue
        seen.add(method_name)
        fn = _function_for_attr(cls, method_name)
        if fn is None:
            return f"C4 structural O(1) check failed: missing method {method_name!r}"

        for code in _code_objects(fn.__code__):
            for instr in dis.get_instructions(code):
                if (
                    instr.opname in {"GET_ITER", "FOR_ITER"}
                    or instr.opname.startswith("JUMP_BACKWARD")
                ):
                    return (
                        "C4 structural O(1) check failed: iteration inside get/put "
                        f"reachable code ({method_name})"
                    )
                if instr.opname == "BUILD_SLICE":
                    return (
                        "C4 structural O(1) check failed: slicing inside get/put "
                        f"reachable code ({method_name})"
                    )
                if (
                    instr.opname in {"LOAD_METHOD", "LOAD_ATTR"}
                    and instr.argval in disallowed_method_names
                ):
                    return (
                        "C4 structural O(1) check failed: disallowed search/iteration "
                        f"method {instr.argval!r} in get/put reachable code ({method_name})"
                    )
                if (
                    instr.opname in {"LOAD_GLOBAL", "LOAD_NAME"}
                    and instr.argval in disallowed_global_names
                ):
                    return (
                        "C4 structural O(1) check failed: disallowed helper "
                        f"{instr.argval!r} in get/put reachable code ({method_name})"
                    )

        for name in fn.__code__.co_names:
            if name not in seen and _function_for_attr(cls, name) is not None:
                pending.append(name)
    return None


def evaluate_namespace(prompt_id: str, namespace: Mapping[str, Any]) -> CorrectnessResult:
    """Evaluate one task against the locked hidden cases.

    `namespace` is the executed model code namespace. Execution/sandboxing is a
    caller concern; this function only applies deterministic cases to objects
    already present in that namespace.
    """
    ns = MappingProxyType(dict(namespace))
    checks: list[bool] = []
    try:
        if prompt_id == "c01":
            fn = _callable(ns, "is_palindrome")
            checks = [fn(s) is expected for s, expected in cases.C1_CASES]
        elif prompt_id == "c02":
            fn = _callable(ns, "highest_net_balance")
            checks = [
                fn(cases.clone_case(transactions)) == expected
                for transactions, expected in cases.C2_CASES
            ]
        elif prompt_id == "c03":
            fn = _callable(ns, "longest_palindromic_substring")
            checks = [fn(s) in expected for s, expected in cases.C3_CASES]
        elif prompt_id == "c04":
            cls = ns["LRUCache"]
            structural_error = _c4_structural_o1_error(cls)
            checks = [structural_error is None]
            if structural_error is not None:
                return _result(prompt_id, checks, structural_error)
            for capacity, operations in cases.C4_CASES:
                cache = cls(capacity)
                for op, key, value, expected in operations:
                    if op == "put":
                        cache.put(key, value)
                    else:
                        checks.append(cache.get(key) == expected)
        elif prompt_id == "c08":
            fn = _callable(ns, "merge_intervals")
            checks = [
                fn(cases.clone_case(intervals)) == expected
                for intervals, expected in cases.C8_CASES
            ]
        elif prompt_id == "c09":
            fn = _callable(ns, "top_active_users")
            checks = [
                fn(cases.clone_case(sessions), limit) == expected
                for sessions, limit, expected in cases.C9_CASES
            ]
        elif prompt_id == "c10":
            fn = _callable(ns, "build_customer_report")
            checks = []
            for case in cases.C10_CASES:
                expected = _reference_c10(case)
                actual = fn(
                    cases.clone_case(case["orders"]),
                    cases.clone_case(case["refunds"]),
                    cases.clone_case(case["vip_ids"]),
                    case["include_inactive"],
                )
                checks.append(actual == expected)
        elif prompt_id == "c11":
            fn = _callable(ns, "calculate_invoice")
            checks = []
            for case in cases.C11_CASES:
                expected = _reference_c11(case)
                actual = fn(
                    cases.clone_case(case["cart"]),
                    cases.clone_case(case["customer"]),
                    cases.clone_case(case["coupon"]),
                    cases.clone_case(case["shipping_address"]),
                )
                checks.append(actual == expected)
        else:
            raise ValueError(f"no objective correctness checks for {prompt_id!r}")
    except Exception as exc:  # noqa: BLE001 - report model-code failures as data.
        return _result(prompt_id, checks, f"{type(exc).__name__}: {exc}")
    return _result(prompt_id, checks)


def _reference_c10(case: dict) -> dict:
    from prompts.C10_messy import build_customer_report

    return build_customer_report(
        cases.clone_case(case["orders"]),
        cases.clone_case(case["refunds"]),
        cases.clone_case(case["vip_ids"]),
        case["include_inactive"],
    )


def _reference_c11(case: dict) -> dict:
    from prompts.C11_module import calculate_invoice

    return calculate_invoice(
        cases.clone_case(case["cart"]),
        cases.clone_case(case["customer"]),
        cases.clone_case(case["coupon"]),
        cases.clone_case(case["shipping_address"]),
    )
