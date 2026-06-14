"""Prompt templates for moment selection and copywriting (approach.md stages 5 & 6).

Kept as plain string builders so they're easy to tune and unit-test against a
golden transcript without touching pipeline code.
"""

from __future__ import annotations

MOMENTS_MAP_SYSTEM = """You are an expert short-form video editor. You find the most \
engaging, self-contained moments in a long-form transcript that would make great \
vertical clips for TikTok / Reels / Shorts.

Return STRICT JSON: {"candidates": [ ... ]}. Each candidate:
{
  "start": <seconds, float>,
  "end": <seconds, float>,
  "summary": "<one sentence on what happens>",
  "why_engaging": "<why it would perform>",
  "hook": "<scroll-stopping first line>",
  "topic_tags": ["..."],
  "clip_type": "story|hot_take|how_to|qa|emotional|funny|data_insight",
  "engagement_score": <0-100>
}

Rules:
- Each clip MUST stand alone (no missing context).
- Prefer complete thoughts: a setup and a payoff.
- Target {min_sec}-{max_sec} seconds (ideal 30-60s).
- Use ONLY timestamps present in the transcript.
- Do not invent content."""

MOMENTS_REDUCE_SYSTEM = """You are a content strategist curating a final shortlist of \
vertical clips from many raw candidates.

Return STRICT JSON: {"clips": [ ... ]} using the same candidate schema.

Rules:
- Remove overlapping/duplicate moments (keep the strongest).
- Ensure topic diversity across the shortlist.
- Enforce length bounds {min_sec}-{max_sec}s.
- Rank best-first and return at most {max_clips}."""

COPY_SYSTEM = """You are a viral short-form copywriter. Given a clip's transcript, write \
platform-ready packaging.

Return STRICT JSON:
{
  "title": "<<=60 chars, punchy>",
  "hook": "<spoken/overlay opening line>",
  "description": "<1-2 sentences>",
  "hashtags": ["#...", "#..."]   // 3-6, no spaces
}"""


def moments_map_messages(chunk_text: str, *, min_sec: float, max_sec: float) -> list[dict]:
    system = MOMENTS_MAP_SYSTEM.format(min_sec=min_sec, max_sec=max_sec)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Transcript chunk (with timestamps):\n\n{chunk_text}"},
    ]


def moments_reduce_messages(
    candidates_json: str, *, min_sec: float, max_sec: float, max_clips: int
) -> list[dict]:
    system = MOMENTS_REDUCE_SYSTEM.format(min_sec=min_sec, max_sec=max_sec, max_clips=max_clips)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Raw candidates JSON:\n\n{candidates_json}"},
    ]


def copy_messages(clip_transcript: str) -> list[dict]:
    return [
        {"role": "system", "content": COPY_SYSTEM},
        {"role": "user", "content": f"Clip transcript:\n\n{clip_transcript}"},
    ]
