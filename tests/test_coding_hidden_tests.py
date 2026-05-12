"""Phase 2 lock tests for coding fixtures and hidden correctness cases."""
from __future__ import annotations

import importlib.util
from pathlib import Path

from prompts import coding_hidden_tests as cht

ROOT = Path(__file__).resolve().parents[1]


def _load_fixture(name: str):
    path = ROOT / "prompts" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_objective_correctness_prompt_ids_locked():
    assert cht.OBJECTIVE_CORRECTNESS_PROMPT_IDS == {
        "c01", "c02", "c03", "c04", "c08", "c09", "c10", "c11",
    }


def test_hidden_cases_cover_every_objective_prompt():
    for name in ("C1", "C2", "C3", "C4", "C8", "C9", "C10", "C11"):
        cases = getattr(cht, f"{name}_CASES")
        assert len(cases) >= 2, f"{name} needs at least two hidden cases"


def test_c8_bug_is_present_and_cases_define_expected_fix():
    c8 = _load_fixture("C8_buggy.py")
    sample, expected = cht.C8_CASES[0]
    assert c8.merge_intervals(cht.clone_case(sample)) != expected

    def fixed(intervals):
        ordered = sorted(intervals, key=lambda item: item[0])
        if not ordered:
            return []
        merged = [ordered[0][:]]
        for start, end in ordered[1:]:
            if start > merged[-1][1]:
                merged.append([start, end])
            else:
                merged[-1][1] = max(merged[-1][1], end)
        return merged

    for case, expected_case in cht.C8_CASES:
        assert fixed(cht.clone_case(case)) == expected_case


def test_c9_bug_is_present_and_cases_define_expected_fix():
    c9 = _load_fixture("C9_buggy.py")
    sessions, limit, expected = cht.C9_CASES[0]
    assert c9.top_active_users(cht.clone_case(sessions), limit) != expected

    def fixed(sessions, limit):
        totals = {}
        for session in sessions:
            if session.get("status", "paid") != "paid":
                continue
            minutes = int(session["ended_at"]) - int(session["started_at"])
            if minutes > 0:
                totals[session["user_id"]] = totals.get(session["user_id"], 0) + minutes
        ranked = sorted(totals.items(), key=lambda item: (-item[1], item[0]))
        return [user_id for user_id, _minutes in ranked[:limit]]

    for case_sessions, case_limit, expected_case in cht.C9_CASES:
        assert fixed(cht.clone_case(case_sessions), case_limit) == expected_case


def test_c10_cases_match_committed_fixture_behavior():
    c10 = _load_fixture("C10_messy.py")
    outputs = [
        c10.build_customer_report(
            cht.clone_case(case["orders"]),
            cht.clone_case(case["refunds"]),
            cht.clone_case(case["vip_ids"]),
            case["include_inactive"],
        )
        for case in cht.C10_CASES
    ]
    assert outputs[0]["customers"][0]["customer_id"] == "amy"
    assert outputs[0]["customers"][0]["net"] == 94.6
    assert outputs[1]["customers"][0]["customer_id"] == "cy"
    assert outputs[1]["customers"][1]["customer_id"] == "dee"


def test_c11_cases_match_committed_fixture_behavior():
    c11 = _load_fixture("C11_module.py")
    invoices = [
        c11.calculate_invoice(
            cht.clone_case(case["cart"]),
            cht.clone_case(case["customer"]),
            cht.clone_case(case["coupon"]),
            cht.clone_case(case["shipping_address"]),
        )
        for case in cht.C11_CASES
    ]
    assert invoices[0]["skus"] == {"ABC-1": 2, "XYZ": 1}
    assert invoices[0]["total"] == 58.83
    assert invoices[1]["problems"] == ["line_1_missing_sku"]
