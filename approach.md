# Landscape to Reel — Approach & Design Document

> **One line:** Upload one long-form video → automatically get many platform-ready vertical short-form clips, each with an active-speaker reframe, animated captions, an LLM-written hook/title/hashtags, and a predicted performance score. Runs almost entirely **locally** on a single RTX 4060 machine.

> **Implementation status (2026-06-15):** The entire pipeline described below is **code-complete and
> pushed** to `github.com/Manshu555/podcast-to-reel`, but **not yet run or verified** — the environment
> has not been installed yet. The code is correct-by-inspection; the first real run happens on the target
> machine. The active-speaker model (`reframe/asd.py` — a lip-motion × audio-energy stand-in for
> fast-asd / LR-ASD), the FFmpeg `sendcmd` crop-pan in `render.py`, and the mouth-landmark indices in
> `reframe/faces.py` are the spots most likely to need a first-run tweak; each is isolated behind one
> small module.

---

## 1. Purpose & Scope

This is a **personal-use** content-repurposing engine. It is intentionally **not** a SaaS product:

- No subscriptions, no billing, no multi-tenant auth, no fancy marketing UI.
- "As much in-house computation as possible." Heavy media work (speech recognition, diarization, computer vision, reframing, rendering) runs **locally** on the GPU. Only the *language reasoning* steps (picking the best moments, writing hooks/titles) can optionally call a cloud LLM — behind a swappable provider layer — and even those have a fully-local default.
- Single user, single machine, file-based storage (SQLite + a `data/` folder).

**Inputs:** podcasts, interviews, webinars, lectures, courses, vlogs — typically 16:9, 20 min – 2 h, one or more speakers.

**Outputs (per source video):** a set of ranked **1080×1920 (9:16)** clips, each 15–90 s (target 30–60 s), with burned-in captions, a thumbnail, and a `metadata.json` carrying title / hook / description / hashtags / score / per-platform variants for Instagram Reels, YouTube Shorts, TikTok, LinkedIn, and X.

---

## 2. Target Hardware (measured)

| Resource | Spec | Consequence for design |
|---|---|---|
| GPU | NVIDIA RTX 4060 Laptop, **8 GB VRAM** | Models are loaded **one at a time** and VRAM is freed between stages. NVENC used for fast H.264/HEVC encode. |
| RAM | 23.7 GB | Comfortable for CPU fallbacks and FFmpeg buffers. |
| CPU | AMD Ryzen 7 7435HS (8c/16t) | Handles FFmpeg, demuxing, and any CPU-only steps. |
| FFmpeg | 8.1.1 (installed) | Used directly; `h264_nvenc` / `hevc_nvenc` available. |
| Ollama | 0.30.6 (installed) | Local LLM serving. |
| Python | 3.13.9 present, but its `pip` is broken and 3.13 is bleeding-edge for ML wheels | **We pin Python 3.11 in an isolated `uv` venv.** |

**The 8 GB rule of thumb.** The whole pipeline is naturally sequential, so VRAM pressure is managed by *never holding two big models at once*:

1. Whisper (ASR) ≈ 4–5 GB → load, transcribe, **unload**.
2. pyannote (diarization) ≈ 1–2 GB → load, run, **unload**.
3. Face + ASD models ≈ 1–2 GB → load, run on candidate clips, **unload**.
4. Local LLM (Qwen 3.5 9B, ≈ 6.6 GB) → served by Ollama, loaded only during reasoning steps.

Between stages: `del model; gc.collect(); torch.cuda.empty_cache()`.

---

## 3. Core Design Principle: Cheap-First, Expensive-Last

The biggest performance lever on an 8 GB laptop is **ordering**:

> Analyze the **transcript (text)** first to choose ~20 candidate windows, *then* run the expensive **vision + render** pipeline on **only those windows** (~15 min of footage) instead of the full 1–2 h.

This single decision cuts the heaviest stage's workload by ~8× for a 2-hour podcast.

---

## 4. End-to-End Pipeline

```
 Source video (16:9, 1–2 h)
        │
   [1] Ingest / probe ─────────► extract 16 kHz mono WAV (FFmpeg)
        │
   [2] ASR (faster-whisper)  ──► segments + WORD-level timestamps
        │
   [3] Diarization (pyannote) ─► speaker turns (who spoke when)
        │
   [4] Transcript assembly  ───► merge ASR+speakers, sentence segmentation
        │
   [5] Moment selection (LLM, map→reduce) ─► top-N self-contained candidates
        │                                     {start, end, score, type, hook, summary}
        ▼  ========= EXPENSIVE STAGE — candidates only =========
   [6] Per candidate clip:
        ├─ shot boundaries          (PySceneDetect)
        ├─ face detect + track      (InsightFace SCRFD + ByteTrack)
        ├─ ACTIVE SPEAKER DETECTION (fast-asd / LR-ASD)   ← the "landscape→reel" core
        ├─ crop trajectory          (active-speaker target + EMA/Kalman smoothing + hysteresis)
        ├─ captions                 (word-level ASS, animated highlight)
        ├─ copy                     (title / hook / description / hashtags via LLM)
        └─ render                   (FFmpeg crop+scale → 1080×1920, NVENC) + thumbnail
        │
   [7] Performance prediction  ──► heuristic score (cold start) → learned ranker (later)
        │
   [8] Web review app          ──► gallery: preview, edit copy, keep/reject, re-rank
        │
   [9] Export                  ──► per-platform variants + metadata.json
        │
  [10] Feedback + manual metrics → SQLite → retrain ranker (self-improving)
```

### Stage notes

**[1] Ingest.** `ffprobe` for duration/fps/resolution; extract a 16 kHz mono WAV for the audio models; cache under `data/work/<job_id>/`.

**[2] ASR — faster-whisper (CTranslate2).** `large-v3` for quality or `distil-large-v3` for speed, `int8_float16` on GPU. Produces segment text **and word-level timestamps** (essential for caption sync and precise clip boundaries). Silero VAD (bundled) trims silence and helps snap edges.

**[3] Diarization — pyannote.audio 3.x.** Labels speaker turns (SPEAKER_00, SPEAKER_01, …). Requires a free Hugging Face token + accepting the model terms. **Degrades gracefully:** if unavailable, the pipeline still runs (single-speaker assumption; reframe relies on ASD alone).

**[4] Transcript assembly.** Merge word timings with speaker turns → a clean, speaker-attributed, sentence-segmented transcript. This is the substrate for moment selection and the source of truth for caption timing. Saved as `transcript.json`.

**[5] Moment selection (LLM, map→reduce).**
- *Map:* chunk the transcript into overlapping topic windows; for each, the LLM emits candidate highlights as structured JSON:
  `{ start, end, summary, why_engaging, hook, topic_tags, clip_type, engagement_score (0–100) }`
  where `clip_type ∈ {story, hot_take, how_to, qa, emotional, funny, data_insight}`.
- *Reduce:* dedupe overlapping candidates, enforce **self-containedness** (a clip must make sense alone), diversify topics, enforce length bounds (15–90 s, target 30–60 s), and rank → **top N (default 20)**.
- Boundaries are then **snapped** to sentence starts and VAD pauses, with a small lead-in pad.

**[6] Reframe — the core "landscape → reel".** Runs on candidate windows only:
1. Sample frames; **detect faces** (SCRFD); **track** them into stable tracklets (ByteTrack).
2. **Active Speaker Detection** (fast-asd primary, LR-ASD as an upgrade) scores each visible face's *probability of speaking* per frame using audio-visual sync.
3. Choose the active speaker per frame → build a **target-center timeline**.
4. **Smooth** the timeline (EMA/Kalman) with **hysteresis** + a pan-speed clamp so the crop doesn't jitter or flip rapidly between speakers.
5. **Compose 9:16:**
   - one active speaker → crop to them;
   - rapid back-and-forth between two → optional **split-screen** (stacked 9:16);
   - no face / b-roll / slides → **saliency or center** crop;
   - speaker momentarily off-screen → hold **last-known** position.
6. Emit crop keyframes → FFmpeg `crop`+`scale` → 1080×1920, **NVENC** encode.
- **Fallback:** whenever ASD confidence is low, fall back to tracking the most prominent / most frontal face. This is the guarantee that the reframe never "breaks."

**Captions.** Word-level timestamps → **ASS** subtitles with per-word highlight (karaoke `\k`), bold outline, placed in the safe area above platform UI; burned via libass during render. An `.srt` sidecar is kept for platforms that accept uploaded captions.

**[7] Performance prediction.**
- *Phase A (cold start, no data):* a transparent **heuristic** — weighted blend of hook strength (LLM 0–1), emotional intensity, information density, self-containedness, presence of a payoff, length fit, speaker continuity, and audience cues (laughter/applause detected in audio).
- *Phase B (after feedback accrues):* train a small **scikit-learn** regressor on cached clip features to predict "kept" / retention, and **blend** it with the heuristic — the learned weight grows as data accumulates. Retraining is a button in the web app.

**[8]–[9] Web review & export.** A local web app (see §7) for previewing, editing copy, keeping/rejecting, re-ranking, and exporting per-platform variants to an output folder.

**[10] Self-improvement loop (local).** Every keep/reject/edit and any manually-entered metric (views, retention %, likes, shares, comments) is logged to SQLite. The ranker learns your taste over time — **no platform APIs or OAuth in v1**.

---

## 5. Technology Choices

| Concern | Choice | Why this one |
|---|---|---|
| Environment / deps | **uv** + Python **3.11** | Reproducible, fast, sidesteps the broken 3.13 `pip`, best ML wheel coverage |
| Media I/O | **FFmpeg** (installed) + `ffmpeg-python` | Already present; NVENC encode |
| ASR | **faster-whisper** (`large-v3` / `distil-large-v3`) | GPU, low VRAM, word timestamps, fast |
| Word alignment | **WhisperX** (wav2vec2) | Karaoke-grade word timing for captions |
| Diarization | **pyannote.audio 3.x** | Best open diarization (free HF token) |
| VAD | **silero-vad** (bundled in faster-whisper) | Snap clip edges to natural pauses |
| Shot detection | **PySceneDetect** | Avoid cutting mid-shot; align crops |
| Face detection | **InsightFace SCRFD** (alt: YOLOv8-face) | Fast, accurate, GPU |
| Face tracking | **ByteTrack** (IoU + Kalman) | Stable face identity across frames |
| **Active speaker detection** | **fast-asd** (sieve) primary; **LR-ASD** (IJCV 2025) upgrade | Audio-visual sync → who is *actually* talking |
| Reframe / crop | **Custom** trajectory builder → FFmpeg | The core differentiator |
| Captions | **ASS** (word highlight) via libass | TikTok-style animated captions; `.srt` sidecar |
| LLM abstraction | **LiteLLM** | One API for Ollama / Bedrock / Gemini / Groq / Cerebras; fallback chains |
| LLM — local default | **Ollama + Qwen 3.5 9B** (`llama3.1:8b` fallback) | Best reasoning that fits 8 GB; private; free |
| LLM — cloud optional | **AWS Bedrock (Claude)**; free tiers **Gemini 2.5 Flash / Groq / Cerebras** | Quality boost on demand; $0 free options |
| Structured LLM output | JSON schema + **pydantic** validation + retry | Reliable, typed clip objects |
| Web backend | **FastAPI** + Uvicorn | Async, reusable API, background jobs |
| Job processing | In-process worker thread + SQLite job table + **SSE** progress | Right scale for one user (no Celery/Redis) |
| Frontend | **Jinja + HTMX + vanilla JS/CSS**, HTML5 `<video>` | "Local web app," no build step |
| Database | **SQLite** | Zero-config, file-based |
| Learning model | **scikit-learn** (GradientBoosting / LogisticRegression) | Small-data, interpretable ranker |
| Config / secrets | **pydantic-settings** + `.env` | Clean handling of AWS / HF / API keys |
| CLI | **Typer** | Headless runs alongside the web app |

### LLM provider layer (detail)

LiteLLM model strings select the backend, so switching is a config change, not a code change:

| Tier | Example model string | When |
|---|---|---|
| Local (default) | `ollama/qwen3.5:9b` | Always available, offline, free, private |
| Quality (cloud) | `bedrock/anthropic.claude-*` | When you want the best moment-picking & copy (uses your AWS key, pay-per-token) |
| Free cloud | `gemini/gemini-2.5-flash` · `groq/llama-3.3-70b-versatile` · `cerebras/*` | Fast/free within generous daily limits |

`.env` holds `AWS_*`, `HF_TOKEN`, `GEMINI_API_KEY`, `GROQ_API_KEY`, `CEREBRAS_API_KEY`. A **fallback chain** keeps the system working when a cloud tier is rate-limited or offline. The default is local; a per-task "quality" flag promotes the highest-leverage step (moment selection + copywriting) to a stronger model.

**Free-tier reality (mid-2026, verify before relying):** Google AI Studio ≈ 1,500 req/day on Gemini 2.5 Flash (no card); Groq ≈ 1,000 req/day at 300+ tok/s; Cerebras ≈ 1M tokens/day. Stackable.

**Best local model for 8 GB:** Qwen 3.5 9B (~6.6 GB on Ollama, long context, strong reasoning), with Llama 3.1 8B as a reliable fallback.

---

## 6. Repository Layout

```
landscape-to-reel/
  approach.md                # this document
  README.md  pyproject.toml  .env.example  .gitignore
  data/
    inputs/                  # source uploads
    work/<job_id>/           # intermediate artifacts (wav, transcript.json, frames)
    outputs/<job_id>/        # final clips + metadata.json + thumbnails
    models/                  # cached weights
    app.db                   # SQLite
  src/ltr/
    config.py                # pydantic-settings
    pipeline/
      ingest.py  transcribe.py  diarize.py  transcript.py
      moments.py
      reframe/  faces.py  asd.py  crop.py
      captions.py  copy.py  render.py  predict.py  orchestrator.py
    llm/      provider.py  prompts.py
    learning/ features.py  store.py  ranker.py
    db/       models.py  schema.sql
    web/      app.py  routes.py  templates/  static/
    cli.py
  tests/  sample_clips/  test_*.py
```

---

## 7. Web Application

A **local** FastAPI app (bind `127.0.0.1`) with a minimal HTMX/Jinja frontend.

| Page | Function |
|---|---|
| **Home** | Upload a video; list past jobs and their status |
| **Job** | Live per-stage progress (SSE): ingest → ASR → diarize → moments → reframe → render |
| **Review** | Clip gallery — `<video>` preview, score, **editable** title/hook, keep / reject, re-rank |
| **Export** | Choose target platforms → render variants → save to an output folder |
| **Insights** | Enter real-world metrics; view what the ranker has learned; trigger retrain |

Processing runs in a **background worker thread** consuming a SQLite-backed job queue; progress is written to the DB and streamed to the browser via Server-Sent Events. The same pipeline is callable headlessly through the Typer **CLI** (`ltr run <video>`), so the app is a thin layer over a scriptable core.

---

## 8. Data Model (SQLite)

- **jobs**(id, source_path, status, created_at, params_json, error)
- **clips**(id, job_id, start, end, speaker, transcript, clip_type, title, hook, description, hashtags_json, score, predicted_json, file_path, thumb_path, status)  — `status ∈ {candidate, approved, exported, rejected}`
- **feedback**(id, clip_id, user_rating, kept, edited_title, notes, created_at)
- **metrics**(id, clip_id, platform, views, retention_pct, likes, shares, comments, entered_at)  — *manual entry in v1*
- **features**(clip_id, feature_json)  — cached feature vector for the ranker

---

## 9. Self-Improving Loop

1. **Cold start:** heuristic scoring ranks clips (no data needed).
2. **Collect:** every keep/reject/edit in the Review page + any metrics you type into Insights are logged with the clip's cached **feature vector**.
3. **Learn:** when enough samples exist, train a scikit-learn regressor to predict "kept"/retention; **blend** with the heuristic, increasing the learned weight as data grows.
4. **Apply:** future jobs are ranked by the blended score — the tool gradually adapts to *your* taste and *your* audience.

All local. No platform APIs, OAuth, or rate limits in v1. (A later phase could add YouTube/Instagram metric pulls.)

---

## 10. Implementation Roadmap (vertical-slice first)

> **All milestones below are code-complete and committed** (M1–M7), pending a first run to verify.

| Milestone | Outcome (each independently runnable) |
|---|---|
| **M0 Scaffold** | This doc, `uv` env (Py 3.11), repo layout, config, SQLite schema, FFmpeg probe, a short CC0 sample video |
| **M1 Transcript spine** | faster-whisper ASR + word timestamps → `transcript.json`; Typer CLI |
| **M2 Text-only MVP** | LiteLLM (local Qwen) moment selection → cut raw 16:9 clips + burned captions — **first end-to-end "it works"** |
| **M3 Reframe** | faces + ByteTrack + ASD + crop trajectory → vertical 9:16 — the core feature |
| **M4 Copy + variants** | titles/hooks/hashtags, per-platform metadata, NVENC render, thumbnails |
| **M5 Web app** | FastAPI + HTMX: upload / progress / review / export |
| **M6 Speaker polish** | pyannote diarization wired in; speaker-aware switching; optional split-screen |
| **M7 Learning loop** | feedback logging, manual metrics, sklearn ranker, blended scoring + retrain |

---

## 11. Verification

- **Per stage** (on a committed 2–3 min sample): assert `transcript.json` word timings; clip edges snap to sentence/VAD; output is exactly **1080×1920**; captions legible; **crop-follows-speaker metric** = % of frames where the chosen crop contains the diarized active speaker's face (target **> ~85%**).
- **End-to-end:** `ltr run sample.mp4` → expect N clips in `outputs/<job>/` + `metadata.json`; then open the web app → review → export and confirm files land in the output folder.
- **LLM:** golden transcript → assert clip count/length bounds, valid JSON, scores in range; run once per provider (local + one free tier) to prove the abstraction.
- **Performance:** time a 2 h input and assert the vision/ASD stage ran on candidate windows only.

**Honest performance expectation:** roughly **30–60 min for a 2-hour source** on this hardware (ASR + diarization dominate). The "under 15 minutes" figure is an aspirational target, not a v1 guarantee; the real win is *minutes of attention instead of hours of manual editing*.

---

## 12. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| 8 GB VRAM contention | Load models sequentially; `empty_cache()` between stages; prefer `distil-large-v3` + int8 |
| Python 3.13 / broken pip | Pin **3.11** via uv |
| pyannote gating | Free HF token + accept terms; diarization **degrades gracefully** (ASD-only reframe still works) |
| ASD repos are research code | Use production-ready **fast-asd** first; **LR-ASD** as an upgrade; wrap behind `reframe/asd.py` |
| Free API limits change | LiteLLM **fallback chain**; local always available offline |
| Crop jitter | Smoothing + hysteresis + a manual nudge control in the Review UI |
| Bedrock costs money | Strictly opt-in "quality" toggle; default stays local/free |

---

## 13. Costs

- **Local compute:** $0 (electricity only).
- **Free LLM tiers:** $0 within daily limits (Gemini, Groq, Cerebras).
- **AWS Bedrock (Claude):** pay-per-token on your AWS key — optional, off by default.
- **One-time:** a free Hugging Face account for pyannote weights.

---

## 14. References

- **Free LLM tiers (2026):** [TokenMix](https://tokenmix.ai/blog/free-llm-apis-2026-every-provider-free-tier-tested) · [Klymentiev](https://klymentiev.com/blog/free-llm-api)
- **Best local models for 8 GB VRAM:** [InferenceRig](https://inferencerig.com/models/best-llm-models-for-8gb-vram-in-2026-tested-and-ranked/) · [LocalLLM.in](https://localllm.in/blog/best-local-llms-8gb-vram-2025)
- **Active speaker detection:** [LR-ASD (IJCV 2025)](https://github.com/Junhua-Liao/LR-ASD) · [Light-ASD (CVPR 2023)](https://github.com/Junhua-Liao/Light-ASD) · [fast-asd (sieve)](https://github.com/sieve-community/fast-asd)
- **Core libraries:** [faster-whisper](https://github.com/SYSTRAN/faster-whisper) · [WhisperX](https://github.com/m-bain/whisperX) · [pyannote.audio](https://github.com/pyannote/pyannote-audio) · [PySceneDetect](https://www.scenedetect.com/) · [InsightFace](https://github.com/deepinsight/insightface) · [LiteLLM](https://github.com/BerriAI/litellm) · [FastAPI](https://fastapi.tiangolo.com/) · [Ollama](https://ollama.com/)
