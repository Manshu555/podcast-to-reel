"""Copywriting — title / hook / description / hashtags via the LLM.

Functional [M4]: one structured-JSON call per clip. Platform-specific tweaks
(e.g. LinkedIn vs TikTok tone) can be layered on later.
"""

from __future__ import annotations

from ltr.llm import complete_json
from ltr.llm.prompts import copy_messages


def write_copy(clip_transcript: str) -> dict:
    """Return {title, hook, description, hashtags} for a clip."""
    return complete_json(copy_messages(clip_transcript), quality=True)
