"""Domain models shared across the pipeline.

These pydantic types are the contract between stages: each stage consumes and
produces these objects, so stages stay swappable. See approach.md sections 4 & 8.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class ClipType(str, Enum):
    STORY = "story"
    HOT_TAKE = "hot_take"
    HOW_TO = "how_to"
    QA = "qa"
    EMOTIONAL = "emotional"
    FUNNY = "funny"
    DATA_INSIGHT = "data_insight"


class JobStatus(str, Enum):
    QUEUED = "queued"
    INGESTING = "ingesting"
    TRANSCRIBING = "transcribing"
    DIARIZING = "diarizing"
    SELECTING = "selecting"
    REFRAMING = "reframing"
    RENDERING = "rendering"
    DONE = "done"
    ERROR = "error"


class ClipStatus(str, Enum):
    CANDIDATE = "candidate"
    APPROVED = "approved"
    EXPORTED = "exported"
    REJECTED = "rejected"


class Word(BaseModel):
    text: str
    start: float
    end: float
    prob: float | None = None


class Segment(BaseModel):
    id: int
    start: float
    end: float
    text: str
    words: list[Word] = Field(default_factory=list)
    speaker: str | None = None


class SpeakerTurn(BaseModel):
    speaker: str
    start: float
    end: float


class Transcript(BaseModel):
    """Output of stage [4] — the substrate for moment selection and captions."""

    source: str
    duration: float
    language: str | None = None
    segments: list[Segment] = Field(default_factory=list)
    speakers: list[SpeakerTurn] = Field(default_factory=list)


class Candidate(BaseModel):
    """A proposed highlight from stage [5] (LLM moment selection)."""

    start: float
    end: float
    summary: str
    why_engaging: str
    hook: str
    topic_tags: list[str] = Field(default_factory=list)
    clip_type: ClipType = ClipType.STORY
    engagement_score: float = Field(ge=0, le=100, default=50)


class Clip(BaseModel):
    """A produced clip (stage [6]+), persisted in the `clips` table."""

    id: str
    job_id: str
    start: float
    end: float
    speaker: str | None = None
    transcript: str = ""
    clip_type: ClipType = ClipType.STORY
    title: str = ""
    hook: str = ""
    description: str = ""
    hashtags: list[str] = Field(default_factory=list)
    score: float = 0.0
    predicted: dict = Field(default_factory=dict)
    file_path: str | None = None
    thumb_path: str | None = None
    status: ClipStatus = ClipStatus.CANDIDATE
