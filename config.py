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

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

# §5.5: stable GA model rather than a preview snapshot.
JUDGE_MODEL = "gemini-2.5-pro"

PHASE_0_N = 5  # generations per (model, prompt) for the pilot pipeline check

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

MODELS: tuple[ModelSpec, ...] = (CLAUDE, GPT)

RANDOM_SEED = 20260504  # committed per §6.1 training-hygiene rules
