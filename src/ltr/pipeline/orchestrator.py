"""Job orchestrator — wires the stages into one run and persists progress.

This is the DAG from approach.md section 4. Stages that aren't implemented yet
raise NotImplementedError; the orchestrator records the failure on the job so the
web app / CLI can surface it. Designed to be called from a background worker thread.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from ltr.config import Settings, get_settings
from ltr.db import connect, init_db
from ltr.pipeline import ingest, moments, transcribe, transcript
from ltr.types import JobStatus


def _set_status(conn, job_id: str, status: JobStatus, error: str | None = None) -> None:
    conn.execute(
        "UPDATE jobs SET status = ?, error = ? WHERE id = ?",
        (status.value, error, job_id),
    )
    conn.commit()


def run_job(source_path: str | Path, settings: Settings | None = None) -> str:
    """Run the full pipeline for one source video. Returns the job id."""
    s = settings or get_settings()
    s.ensure_dirs()
    init_db(s.db_path)

    job_id = uuid.uuid4().hex[:12]
    work = s.work_dir / job_id
    work.mkdir(parents=True, exist_ok=True)

    with connect(s.db_path) as conn:
        conn.execute(
            "INSERT INTO jobs (id, source_path, status, params_json) VALUES (?, ?, ?, ?)",
            (job_id, str(source_path), JobStatus.QUEUED.value, json.dumps({})),
        )
        conn.commit()

        try:
            _set_status(conn, job_id, JobStatus.INGESTING)
            info = ingest.probe(Path(source_path))
            wav = ingest.extract_audio(Path(source_path), work / "audio.wav")

            _set_status(conn, job_id, JobStatus.TRANSCRIBING)
            segments = transcribe.transcribe(wav, model_name=s.whisper_model, device=s.device)

            _set_status(conn, job_id, JobStatus.SELECTING)
            doc = transcript.assemble(str(source_path), info["duration"], segments, speakers=[])
            (work / "transcript.json").write_text(doc.model_dump_json(indent=2), encoding="utf-8")
            candidates = moments.select_moments(doc, s)

            # [M3+] reframe -> captions -> copy -> render -> predict, persist clips.
            _persist_candidates(conn, job_id, candidates)

            _set_status(conn, job_id, JobStatus.DONE)
        except NotImplementedError as e:
            _set_status(conn, job_id, JobStatus.ERROR, f"not implemented: {e}")
        except Exception as e:  # pragma: no cover
            _set_status(conn, job_id, JobStatus.ERROR, str(e))

    return job_id


def _persist_candidates(conn, job_id: str, candidates) -> None:
    from ltr.pipeline.predict import heuristic_score

    for c in candidates:
        conn.execute(
            """INSERT INTO clips (id, job_id, start, end, clip_type, hook, score, status)
               VALUES (?, ?, ?, ?, ?, ?, ?, 'candidate')""",
            (uuid.uuid4().hex[:12], job_id, c.start, c.end, c.clip_type.value, c.hook,
             heuristic_score(c)),
        )
    conn.commit()
