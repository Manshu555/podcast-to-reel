"""FastAPI app: upload -> background job -> review -> export.

[M5] flesh out the HTMX/Jinja pages (Home, Job, Review, Export, Insights) and SSE
progress. This skeleton provides the routes and an in-process background worker so
the pipeline is reachable from a browser today.
"""

from __future__ import annotations

import shutil
import threading
from pathlib import Path

from fastapi import FastAPI, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

from ltr.config import get_settings
from ltr.db import connect, init_db
from ltr.pipeline.orchestrator import run_job


def create_app() -> FastAPI:
    app = FastAPI(title="Landscape to Reel")
    s = get_settings()
    s.ensure_dirs()
    init_db(s.db_path)

    @app.get("/", response_class=HTMLResponse)
    def home() -> str:
        with connect(s.db_path) as conn:
            jobs = conn.execute(
                "SELECT id, source_path, status FROM jobs ORDER BY created_at DESC"
            ).fetchall()
        items = "".join(
            f"<li>{j['id']} — {Path(j['source_path']).name} — <b>{j['status']}</b></li>"
            for j in jobs
        )
        return (
            "<h1>Landscape to Reel</h1>"
            "<form action='/upload' method='post' enctype='multipart/form-data'>"
            "<input type='file' name='file' accept='video/*'>"
            "<button>Upload &amp; process</button></form>"
            f"<h2>Jobs</h2><ul>{items or '<li>none yet</li>'}</ul>"
        )

    @app.post("/upload")
    def upload(file: UploadFile) -> JSONResponse:
        dest = s.inputs_dir / file.filename
        with open(dest, "wb") as f:
            shutil.copyfileobj(file.file, f)
        # Run in a background thread so the request returns immediately.
        threading.Thread(target=run_job, args=(dest,), daemon=True).start()
        return JSONResponse({"status": "queued", "source": str(dest)})

    @app.get("/jobs/{job_id}")
    def job_status(job_id: str) -> JSONResponse:
        with connect(s.db_path) as conn:
            job = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            clips = conn.execute(
                "SELECT id, start, end, hook, score, status FROM clips WHERE job_id = ? ORDER BY score DESC",
                (job_id,),
            ).fetchall()
        if not job:
            return JSONResponse({"error": "not found"}, status_code=404)
        return JSONResponse(
            {"job": dict(job), "clips": [dict(c) for c in clips]}
        )

    return app


app = create_app()
