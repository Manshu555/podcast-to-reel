"""Job orchestrator — runs the full pipeline DAG and persists progress.

Order is chosen for the 8 GB card (approach.md section 2): the audio model
(whisper) frees its VRAM before diarization; the LLM phase (moments + copy) runs
before the vision phase (reframe) so the local LLM's keep-alive can lapse before
InsightFace loads. Stages degrade gracefully — a failure on one clip is recorded
and the rest continue.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Callable

from ltr.config import Settings, get_settings
from ltr.db import connect, init_db
from ltr.learning.features import extract as extract_features
from ltr.learning.ranker import Ranker
from ltr.learning.store import save_features
from ltr.pipeline import diarize, ingest, moments, reframe, render, transcribe, transcript
from ltr.pipeline.captions import build_ass, build_srt
from ltr.pipeline.copy import write_copy
from ltr.pipeline.predict import heuristic_score
from ltr.types import JobStatus

ProgressFn = Callable[[JobStatus, str], None] | None
StartFn = Callable[[str], None] | None


def run_job(
    source_path: str | Path,
    settings: Settings | None = None,
    progress: ProgressFn = None,
    on_start: StartFn = None,
) -> str:
    s = settings or get_settings()
    s.ensure_dirs()
    init_db(s.db_path)

    job_id = uuid.uuid4().hex[:12]
    src = Path(source_path).resolve()
    work = s.work_dir / job_id
    out = s.outputs_dir / job_id
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    with connect(s.db_path) as conn:
        conn.execute(
            "INSERT INTO jobs (id, source_path, status, params_json) VALUES (?, ?, ?, '{}')",
            (job_id, str(src), JobStatus.QUEUED.value),
        )
        conn.commit()
        if on_start:
            on_start(job_id)

        def stage(status: JobStatus, detail: str = "") -> None:
            conn.execute("UPDATE jobs SET status = ?, error = ? WHERE id = ?",
                         (status.value, detail or None, job_id))
            conn.commit()
            if progress:
                progress(status, detail)

        try:
            stage(JobStatus.INGESTING)
            info = ingest.probe(src)
            src_w, src_h = info.get("width"), info.get("height")
            if not src_w or not src_h:
                raise RuntimeError("no video stream (audio-only input not supported in v1)")
            wav = ingest.extract_audio(src, work / "audio.wav")

            stage(JobStatus.TRANSCRIBING)
            segments = transcribe.transcribe(wav, model_name=s.whisper_model, device=s.device)

            stage(JobStatus.DIARIZING)
            speakers = diarize.diarize(wav, device=s.device)  # [] if unavailable

            doc = transcript.assemble(str(src), info["duration"], segments, speakers)
            (work / "transcript.json").write_text(doc.model_dump_json(indent=2), encoding="utf-8")

            stage(JobStatus.SELECTING)
            candidates = moments.select_moments(doc, s)

            # --- LLM phase: copywriting for every clip --------------------
            ranker = Ranker.load()
            prepared = []
            for c in candidates:
                text = transcript.clip_text(doc, c.start, c.end)
                try:
                    cp = write_copy(text)
                except Exception:
                    cp = {"title": c.hook[:60], "hook": c.hook,
                          "description": c.summary, "hashtags": list(c.topic_tags)}
                prepared.append((c, text, cp))

            # --- vision phase: reframe + render per clip ------------------
            stage(JobStatus.REFRAMING)
            app = _try_build_app(s.device)
            metas = []
            for idx, (c, text, cp) in enumerate(prepared):
                stage(JobStatus.RENDERING, f"clip {idx + 1}/{len(prepared)}")
                meta = _produce_clip(conn, job_id, idx, c, text, cp, doc, src, wav,
                                     src_w, src_h, work, out, app, ranker, s)
                metas.append(meta)
            _free_app(app)

            (out / "metadata.json").write_text(
                json.dumps({"job_id": job_id, "source": str(src),
                            "duration": info["duration"], "clips": metas}, indent=2),
                encoding="utf-8",
            )
            stage(JobStatus.DONE, f"{len(metas)} clips")
        except NotImplementedError as e:
            stage(JobStatus.ERROR, f"not implemented: {e}")
        except Exception as e:  # pragma: no cover
            stage(JobStatus.ERROR, str(e))

    return job_id


def _produce_clip(conn, job_id, idx, c, text, cp, doc, src, wav, src_w, src_h,
                  work: Path, out: Path, app, ranker: Ranker, s: Settings) -> dict:
    clip_id = uuid.uuid4().hex[:12]
    stem = f"clip_{idx:02d}"
    out_file = out / f"{stem}.mp4"
    ass = work / f"{stem}.ass"

    words = transcript.slice_words(doc, c.start, c.end)
    try:
        build_ass(words, ass)
        build_srt(words, out / f"{stem}.srt")
    except Exception:
        ass = None  # type: ignore[assignment]

    crop_path = []
    if app is not None:
        try:
            crop_path = reframe.compute_trajectory(
                src, wav, start=c.start, end=c.end,
                frame_w=src_w, frame_h=src_h, device=s.device, app=app,
            )
        except Exception:
            crop_path = []

    file_path = thumb_path = None
    error = None
    try:
        render.render_clip(src, out_file, start=c.start, end=c.end, src_w=src_w, src_h=src_h,
                           crop_path=crop_path or None, ass_path=ass, device=s.device)
        file_path = str(out_file)
        try:
            thumb = out / f"{stem}.jpg"
            render.make_thumbnail(out_file, thumb)
            thumb_path = str(thumb)
        except Exception:
            pass
    except Exception as e:
        error = str(e)

    feats = extract_features(c)
    score = ranker.blend(heuristic_score(c, s), feats)
    hashtags = cp.get("hashtags", []) or []

    conn.execute(
        """INSERT INTO clips (id, job_id, start, end, speaker, transcript, clip_type,
               title, hook, description, hashtags_json, score, file_path, thumb_path, status)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?, 'candidate')""",
        (clip_id, job_id, c.start, c.end,
         transcript.dominant_speaker(doc, c.start, c.end), text, c.clip_type.value,
         cp.get("title", c.hook), cp.get("hook", c.hook), cp.get("description", c.summary),
         json.dumps(hashtags), score, file_path, thumb_path),
    )
    conn.commit()
    save_features(clip_id, feats)

    return {
        "id": clip_id, "index": idx, "start": c.start, "end": c.end,
        "clip_type": c.clip_type.value, "title": cp.get("title", c.hook),
        "hook": cp.get("hook", c.hook), "description": cp.get("description", c.summary),
        "hashtags": hashtags, "score": score, "file": file_path, "thumb": thumb_path,
        "error": error,
    }


def _try_build_app(device: str):
    try:
        from ltr.pipeline.reframe.faces import build_app

        return build_app(device)
    except Exception:
        return None


def _free_app(app) -> None:
    if app is None:
        return
    try:
        del app
        import gc

        gc.collect()
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass
