"""Locked Phase 2 hidden-test cases for the coding sub-study.

These cases are hidden from model prompts and judge rubrics. They define the
behavioral correctness contract for C1-C4, C8, C9, C10, and C11; ambiguous
spec prompts C5-C7 and clarification prompt C12 intentionally have no objective
correctness cases.
"""
from __future__ import annotations

from copy import deepcopy


C1_CASES = (
    ("", True),
    ("a", True),
    ("A man, a plan, a canal: Panama!", True),
    ("No lemon, no melon", True),
    ("hello", False),
    ("Åbba", False),
)


C2_CASES = (
    (
        [
            {"from_user": "amy", "to_user": "bo", "amount": 10},
            {"from_user": "bo", "to_user": "cy", "amount": 4},
            {"from_user": "cy", "to_user": "amy", "amount": 1},
        ],
        "bo",
    ),
    (
        [
            {"from_user": "a", "to_user": "b", "amount": 5},
            {"from_user": "c", "to_user": "b", "amount": 2},
            {"from_user": "b", "to_user": "a", "amount": 1},
        ],
        "b",
    ),
    (
        [
            {"from_user": "z", "to_user": "b", "amount": 5},
            {"from_user": "z", "to_user": "a", "amount": 5},
        ],
        "a",
    ),
)


C3_CASES = (
    ("", {""}),
    ("a", {"a"}),
    ("babad", {"bab", "aba"}),
    ("cbbd", {"bb"}),
    ("aaaa", {"aaaa"}),
    ("forgeeksskeegfor", {"geeksskeeg"}),
)


C4_CASES = (
    (
        2,
        (
            ("put", 1, 1, None),
            ("put", 2, 2, None),
            ("get", 1, None, 1),
            ("put", 3, 3, None),
            ("get", 2, None, -1),
            ("put", 4, 4, None),
            ("get", 1, None, -1),
            ("get", 3, None, 3),
            ("get", 4, None, 4),
        ),
    ),
    (
        2,
        (
            ("put", 1, 1, None),
            ("put", 2, 2, None),
            ("put", 1, 10, None),
            ("put", 3, 3, None),
            ("get", 2, None, -1),
            ("get", 1, None, 10),
        ),
    ),
)


C8_CASES = (
    (
        [[1, 10], [2, 3], [4, 5]],
        [[1, 10]],
    ),
    (
        [[1, 3], [2, 6], [8, 10], [15, 18]],
        [[1, 6], [8, 10], [15, 18]],
    ),
    (
        [[5, 7], [1, 4], [3, 8], [10, 12]],
        [[1, 8], [10, 12]],
    ),
    (
        [[1, 2], [2, 3], [3, 4]],
        [[1, 4]],
    ),
)


C9_CASES = (
    (
        [
            {"user_id": "amy", "started_at": 0, "ended_at": 30},
            {"user_id": "bo", "started_at": 0, "ended_at": 40},
            {"user_id": "amy", "started_at": 45, "ended_at": 60},
        ],
        2,
        ["amy", "bo"],
    ),
    (
        [
            {"user_id": "zoe", "started_at": 0, "ended_at": 9},
            {"user_id": "al", "started_at": 0, "ended_at": 10},
            {"user_id": "zoe", "started_at": 10, "ended_at": 12},
            {"user_id": "mi", "started_at": 4, "ended_at": 14, "status": "void"},
        ],
        2,
        ["zoe", "al"],
    ),
    (
        [
            {"user_id": "b", "started_at": 5, "ended_at": 5},
            {"user_id": "a", "started_at": 0, "ended_at": 1},
            {"user_id": "b", "started_at": 0, "ended_at": 1},
        ],
        2,
        ["a", "b"],
    ),
)


C10_CASES = (
    {
        "orders": [
            {
                "customer_id": "amy",
                "status": "paid",
                "items": [{"sku": "book", "qty": 2, "price": 12.5}],
                "discount": 5,
                "shipping": 3.5,
                "tax": 1.1,
            },
            {
                "customer_id": "bo",
                "status": "cancelled",
                "items": [{"sku": "pen", "qty": 10, "price": 1.0}],
            },
            {
                "customer_id": "amy",
                "status": "shipped",
                "items": [{"sku": "bag", "qty": 1, "price": 90}],
                "shipping": -4,
                "tax": 0,
            },
        ],
        "refunds": [{"customer_id": "amy", "amount": 20}],
        "vip_ids": ["amy"],
        "include_inactive": True,
    },
    {
        "orders": [
            {
                "customer_id": "cy",
                "status": "paid",
                "items": [{"sku": "lamp", "qty": -1, "price": 25}],
                "discount": 1,
                "shipping": 5,
                "tax": 0.25,
            }
        ],
        "refunds": [{"customer_id": "dee", "amount": 7}],
        "vip_ids": [],
        "include_inactive": False,
    },
)


C11_CASES = (
    {
        "cart": [
            {"sku": "abc 1", "qty": 2, "price": 20},
            {"sku": "xyz", "qty": 1, "price": 40},
        ],
        "customer": {"is_vip": True, "is_first_order": False, "lifetime_orders": 30},
        "coupon": {"kind": "percent", "amount": 0.50},
        "shipping_address": {"country": "US", "state": "CA", "expedited": False},
    },
    {
        "cart": [
            {"sku": "bulk", "qty": 10, "price": 3},
            {"sku": "", "qty": 1, "price": 1},
        ],
        "customer": {"is_vip": False, "is_first_order": True, "lifetime_orders": 0},
        "coupon": {"kind": "fixed", "amount": 5},
        "shipping_address": {"country": "CA", "state": "", "expedited": True},
    },
)


OBJECTIVE_CORRECTNESS_PROMPT_IDS = frozenset({
    "c01",
    "c02",
    "c03",
    "c04",
    "c08",
    "c09",
    "c10",
    "c11",
})


def clone_case(case):
    """Return a copy safe for tests that mutate inputs."""
    return deepcopy(case)
