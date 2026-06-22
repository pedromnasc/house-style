from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).parent
DATA_RAW = ROOT / "data" / "raw"
DATA_JUDGMENTS = ROOT / "data" / "judgments"
FEATURES_PATH = ROOT / "data" / "features.parquet"
# §6.7 H7 code-only classifier — two parquets, one per "raw" / "stripped" variant.
# `correct-only` is a Phase 2 deliverable (n<10/task/model in Phase 1, plus C8-C11 deferred).
CODE_FEATURES_RAW_PATH = ROOT / "data" / "code_features_raw.parquet"
CODE_FEATURES_STRIPPED_PATH = ROOT / "data" / "code_features_stripped.parquet"

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

# §5.5: stable GA model rather than a preview snapshot.
JUDGE_MODEL = "gemini-2.5-pro"

DEFAULT_N = 5  # default runs per (model, prompt); override via --n

PROSE_MAX_TOKENS = 4096
CODING_MAX_TOKENS = 8192


@dataclass(frozen=True)
class ModelSpec:
    short: str       # filename-safe label
    label: str       # used as the classifier target
    api_id: str      # exact model identifier sent to the provider
    provider: str    # "anthropic" | "openai"


# §5.1 — exact API identifiers, primary-arm provider-default config (§5.2).
CLAUDE = ModelSpec(
    short="claude_opus_4_7",
    label="claude",
    api_id="claude-opus-4-7",
    provider="anthropic",
)

GPT = ModelSpec(
    short="gpt_5_5",
    label="gpt",
    api_id="gpt-5.5-2026-04-23",
    provider="openai",
)

# Added Anthropic arm: Opus 4.8 (released 2026-05-28), the planned GPT-5.5-vs-4.8
# replication named in the design doc. Run at API-default config (no effort/sampling
# params set), same as the 4.7 primary arm. Distinct `label` so downstream analyses
# never pool 4.7 and 4.8 — `claude_opus_4_7` is retained as a within-Anthropic drift
# reference, the cross-provider spine is GPT vs `claude_opus_4_8`.
CLAUDE_48 = ModelSpec(
    short="claude_opus_4_8",
    label="claude_48",
    api_id="claude-opus-4-8",
    provider="anthropic",
)

MODELS: tuple[ModelSpec, ...] = (CLAUDE, GPT, CLAUDE_48)

RANDOM_SEED = 20260504  # committed per §6.1 training-hygiene rules
