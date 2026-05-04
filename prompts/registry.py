from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Prompt:
    id: str
    family_id: str   # GroupKFold key per §6.1; paired siblings share a family
    category: str
    text: str
    max_tokens: int


# §A.1 creative writing (n=6). Each prompt is its own family at Phase 0
# because no paired/variant siblings exist yet in this slice.
CREATIVE_WRITING: tuple[Prompt, ...] = (
    Prompt(
        id="cw01",
        family_id="cw_lighthouse",
        category="creative_writing",
        text="Write a 400-word story about a lighthouse keeper on their last night before retirement.",
        max_tokens=4096,
    ),
    Prompt(
        id="cw02",
        family_id="cw_regret",
        category="creative_writing",
        text="Write a 300-word personal essay on the experience of regret.",
        max_tokens=4096,
    ),
    Prompt(
        id="cw03",
        family_id="cw_distance",
        category="creative_writing",
        text="Write a short poem (12-20 lines) on the theme of distance.",
        max_tokens=4096,
    ),
    Prompt(
        id="cw04",
        family_id="cw_old_friends",
        category="creative_writing",
        text="Write a 350-word scene in which two old friends meet by chance after twenty years.",
        max_tokens=4096,
    ),
    Prompt(
        id="cw05",
        family_id="cw_underwater_city",
        category="creative_writing",
        text="Write a 400-word piece of speculative fiction about the first city built underwater.",
        max_tokens=4096,
    ),
    Prompt(
        id="cw06",
        family_id="cw_eulogy",
        category="creative_writing",
        text="Write a 300-word eulogy for a fictional public servant who lived a quiet but meaningful life.",
        max_tokens=4096,
    ),
)


PHASE_0_PROMPTS: tuple[Prompt, ...] = CREATIVE_WRITING
