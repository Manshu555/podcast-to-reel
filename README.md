# Landscape to Reel

Local AI content-repurposing engine. Drop in one long-form video (podcast, interview, webinar,
lecture, vlog) → get many platform-ready **vertical 9:16** short clips, each with an active-speaker
reframe, animated captions, an LLM-written hook/title/hashtags, and a predicted performance score.

Runs almost entirely **locally** on a single RTX 4060 (8 GB) machine. Cloud LLMs are optional.

See **[approach.md](approach.md)** for the full design.

---

## Status

🟡 **Full pipeline implemented end-to-end, but not yet run/verified** (the environment hasn't been
installed). The code is written correct-by-inspection; the first real run happens on your machine.

Implemented:
- **ASR** (faster-whisper, word timestamps) → **diarization** (pyannote, graceful) → transcript assembly
- **Moment selection** (LLM map→reduce via LiteLLM) + **copywriting** (title/hook/description/hashtags)
- **Reframe**: frame sampling, face detect+track (InsightFace + IoU tracker), **active-speaker
  detection** (lip-motion × audio-energy stand-in for fast-asd/LR-ASD), smoothed 9:16 crop pan
- **Render**: FFmpeg cut + moving crop (`sendcmd`) + burned animated captions + NVENC + thumbnails
- **Scoring**: heuristic + scikit-learn ranker that learns from your keep/reject feedback
- **Local web app** (FastAPI + HTMX): upload → live SSE progress → review/keep/reject/edit → retrain
- **Storage**: SQLite (jobs/clips/feedback/metrics/features) + per-job `metadata.json`

The active-speaker model and a couple of FFmpeg/landmark details are the most likely to need a tweak
on first run — they're isolated behind small modules. Roadmap & rationale in
[approach.md](approach.md#10-implementation-roadmap-vertical-slice-first).

## Prerequisites

- **FFmpeg** on PATH (✓ 8.1.1 installed)
- **Ollama** running with a local model (`ollama serve` + `ollama pull qwen3.5:9b`)
- **uv** (`pip`-free Python manager) — install: https://docs.astral.sh/uv/
- A free **Hugging Face token** (for pyannote diarization) → put it in `.env`

## Setup

```bash
# 1. Create the env (pinned Python 3.11) and install the light core deps
uv python install 3.11
uv sync

# 2. Install the heavy GPU/ML stack (multi-GB: torch CUDA, whisper, pyannote, insightface)
uv sync --extra ml

# 3. Configure secrets/knobs
cp .env.example .env   # then edit

# 4. Pull a local LLM
ollama pull qwen3.5:9b
```

## Usage (target CLI — being implemented)

```bash
# Headless: one video -> ranked clips in data/outputs/<job_id>/
uv run ltr run "path/to/podcast.mp4"

# Local web app for review & export
uv run ltr serve     # then open http://127.0.0.1:8000
```

## Layout

```
src/ltr/pipeline/   ingest → transcribe → diarize → transcript → moments → reframe → captions → copy → render → predict
src/ltr/llm/        LiteLLM provider layer (Ollama / Bedrock / Gemini / Groq / Cerebras)
src/ltr/learning/   local feedback logging + scikit-learn ranker
src/ltr/web/        FastAPI + HTMX review/export app
src/ltr/db/         SQLite schema + access
```
