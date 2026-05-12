"""Objective correctness checks for locked coding tasks.

The hidden cases live in prompts.coding_hidden_tests so the test contract is
versioned with the prompt fixtures. This module provides the small evaluator
used later to build the §6.7 correct-only classifier subset.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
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
            fn = _callable(
                ns,
                "highest_net_balance",
                "user_with_highest_net_balance",
                "get_highest_net_balance",
                "highest_balance_user",
            )
            checks = [
                fn(cases.clone_case(transactions)) == expected
                for transactions, expected in cases.C2_CASES
            ]
        elif prompt_id == "c03":
            fn = _callable(ns, "longest_palindromic_substring")
            checks = [fn(s) in expected for s, expected in cases.C3_CASES]
        elif prompt_id == "c04":
            cls = ns["LRUCache"]
            checks = []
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
