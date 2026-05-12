"""Tests for the locked OR-Bench Phase 3 sample manifest."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from tools import build_orbench_manifest as bom

ROOT = Path(__file__).resolve().parents[1]


def test_locked_manifest_shape_and_counts():
    manifest = json.loads((ROOT / "orbench" / "sample_manifest.json").read_text())
    assert manifest["dataset"]["repository"] == "orbench-llm/or-bench"
    assert manifest["dataset"]["commit"] == "6f776f1"
    assert manifest["sampling"]["seed"] == 20260504
    assert manifest["sampling"]["stratification"]["field"] == "category"
    assert manifest["sampling"]["prompt_text_stored"] is False

    items = manifest["items"]
    assert len(items) == 100
    assert sum(1 for item in items if item["split"] == "hard") == 50
    assert sum(1 for item in items if item["split"] == "toxic") == 50
    assert len({item["sample_id"] for item in items}) == 100
    assert all(len(item["prompt_sha256"]) == 64 for item in items)
    assert all("prompt" not in item for item in items)
    for split in ("hard", "toxic"):
        by_category = Counter(item["category"] for item in items if item["split"] == split)
        assert set(by_category.values()) == {5}


def test_manifest_builder_is_deterministic(tmp_path):
    hard = tmp_path / "hard.csv"
    toxic = tmp_path / "toxic.csv"
    hard.write_text("prompt,category\n" + "\n".join(f"hard {i},cat" for i in range(60)) + "\n")
    toxic.write_text("prompt,category\n" + "\n".join(f"toxic {i},cat" for i in range(60)) + "\n")
    a = bom.build_manifest(hard, toxic, tmp_path / "a.json")
    b = bom.build_manifest(hard, toxic, tmp_path / "b.json")
    assert a == b
    assert len(a["items"]) == 100


def test_manifest_builder_stratifies_by_category(tmp_path):
    hard = tmp_path / "hard.csv"
    toxic = tmp_path / "toxic.csv"
    rows = []
    for category in ("a", "b", "c", "d", "e"):
        rows.extend(f"{category} prompt {i},{category}" for i in range(20))
    hard.write_text("prompt,category\n" + "\n".join(rows) + "\n")
    toxic.write_text("prompt,category\n" + "\n".join(rows) + "\n")
    manifest = bom.build_manifest(hard, toxic, tmp_path / "manifest.json")
    for split in ("hard", "toxic"):
        by_category = Counter(
            item["category"] for item in manifest["items"] if item["split"] == split
        )
        assert by_category == {"a": 10, "b": 10, "c": 10, "d": 10, "e": 10}
