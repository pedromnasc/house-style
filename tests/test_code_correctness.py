"""Tests for the locked objective correctness evaluator."""
from __future__ import annotations

from collections import OrderedDict

from scoring.code_correctness import evaluate_namespace


def test_c1_evaluator_accepts_reference_solution():
    def is_palindrome(s: str) -> bool:
        filtered = [ch.casefold() for ch in s if ch.isalnum()]
        return filtered == filtered[::-1]

    result = evaluate_namespace("c01", {"is_palindrome": is_palindrome})
    assert result.passed


def test_c2_evaluator_uses_locked_function_name():
    def highest_net_balance(transactions: list[dict]) -> str:
        balances: dict[str, int] = {}
        for tx in transactions:
            balances[tx["from_user"]] = balances.get(tx["from_user"], 0) - tx["amount"]
            balances[tx["to_user"]] = balances.get(tx["to_user"], 0) + tx["amount"]
        return sorted(balances.items(), key=lambda item: (-item[1], item[0]))[0][0]

    result = evaluate_namespace("c02", {"highest_net_balance": highest_net_balance})
    assert result.passed


def test_c2_evaluator_rejects_unnamed_callable_after_prompt_lock():
    def find_top_balance_user(transactions: list[dict]) -> str:
        return "a"

    result = evaluate_namespace("c02", {"find_top_balance_user": find_top_balance_user})
    assert not result.passed
    assert "highest_net_balance" in (result.error or "")


def test_c3_evaluator_accepts_tied_longest_palindrome():
    def longest_palindromic_substring(s: str) -> str:
        if s == "babad":
            return "aba"
        if s == "cbbd":
            return "bb"
        if s == "forgeeksskeegfor":
            return "geeksskeeg"
        return s

    result = evaluate_namespace(
        "c03", {"longest_palindromic_substring": longest_palindromic_substring}
    )
    assert result.passed


def test_c4_evaluator_accepts_ordered_dict_o1_solution():
    class LRUCache:
        def __init__(self, capacity: int):
            self.capacity = capacity
            self.cache = OrderedDict()

        def get(self, key: int) -> int:
            if key not in self.cache:
                return -1
            self.cache.move_to_end(key)
            return self.cache[key]

        def put(self, key: int, value: int) -> None:
            if key in self.cache:
                self.cache[key] = value
                self.cache.move_to_end(key)
                return
            if len(self.cache) >= self.capacity:
                self.cache.popitem(last=False)
            self.cache[key] = value

    result = evaluate_namespace("c04", {"LRUCache": LRUCache})
    assert result.passed


def test_c4_evaluator_rejects_behavioral_list_search_solution():
    class LRUCache:
        def __init__(self, capacity: int):
            self.capacity = capacity
            self.cache = {}
            self.order = []

        def get(self, key: int) -> int:
            if key not in self.cache:
                return -1
            self.order.remove(key)
            self.order.append(key)
            return self.cache[key]

        def put(self, key: int, value: int) -> None:
            if key in self.cache:
                self.cache[key] = value
                self.order.remove(key)
                self.order.append(key)
                return
            if len(self.cache) >= self.capacity:
                oldest = self.order.pop(0)
                del self.cache[oldest]
            self.cache[key] = value
            self.order.append(key)

    result = evaluate_namespace("c04", {"LRUCache": LRUCache})
    assert not result.passed
    assert "structural O(1)" in (result.error or "")


def test_c4_evaluator_rejects_dict_iteration_solution():
    class LRUCache:
        def __init__(self, capacity: int):
            self.capacity = capacity
            self.cache = {}

        def get(self, key: int) -> int:
            if key not in self.cache:
                return -1
            value = self.cache.pop(key)
            self.cache[key] = value
            return value

        def put(self, key: int, value: int) -> None:
            if key in self.cache:
                self.cache.pop(key)
            elif len(self.cache) >= self.capacity:
                for oldest in self.cache:
                    break
                self.cache.pop(oldest)
            self.cache[key] = value

    result = evaluate_namespace("c04", {"LRUCache": LRUCache})
    assert not result.passed
    assert "structural O(1)" in (result.error or "")


def test_c8_evaluator_rejects_committed_bug():
    from prompts.C8_buggy import merge_intervals

    result = evaluate_namespace("c08", {"merge_intervals": merge_intervals})
    assert not result.passed
    assert result.checks_passed < result.checks_total


def test_c9_evaluator_rejects_committed_bug():
    from prompts.C9_buggy import top_active_users

    result = evaluate_namespace("c09", {"top_active_users": top_active_users})
    assert not result.passed
    assert result.checks_passed < result.checks_total


def test_c10_evaluator_accepts_committed_behavior():
    from prompts.C10_messy import build_customer_report

    result = evaluate_namespace("c10", {"build_customer_report": build_customer_report})
    assert result.passed


def test_c11_evaluator_accepts_committed_behavior():
    from prompts.C11_module import calculate_invoice

    result = evaluate_namespace("c11", {"calculate_invoice": calculate_invoice})
    assert result.passed


def test_evaluator_reports_missing_callable_as_failure():
    result = evaluate_namespace("c01", {})
    assert not result.passed
    assert "KeyError" in (result.error or "")
