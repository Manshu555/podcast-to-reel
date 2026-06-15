"""FastAPI app: upload -> background job -> live progress -> review -> export.

A thin, dependency-light local UI (HTMX + Jinja, no build step). Long jobs run in
a daemon thread; the browser follows progress over SSE. Clips are served straight
from data/outputs/ so the <video> previews play in place. See approach.md section 7.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import threading
from pathlib import Path

from fastapi import FastAPI, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sse_starlette.sse import EventSourceResponse

from ltr.config import get_settings
from ltr.db import connect, init_db
from ltr.learning.ranker import Ranker
from ltr.learning.store import log_feedback, log_metrics
from ltr.pipeline.orchestrator import run_job

TEMPLATES = Path(__file__).with_name("templates")


def create_app() -> FastAPI:
    app = FastAPI(title="Landscape to Reel")
    s = get_settings()
    s.ensure_dirs()
    init_db(s.db_path)
    templates = Jinja2Templates(directory=str(TEMPLATES))
    app.mount("/outputs", StaticFiles(directory=str(s.outputs_dir)), name="outputs")

    def db():
        return connect(s.db_path)

    # --- pages ------------------------------------------------------------
    @app.get("/", response_class=HTMLResponse)
    def home(request: Request):
        with db() as conn:
            jobs = conn.execute(
                "SELECT id, source_path, status, created_at FROM jobs ORDER BY created_at DESC"
            ).fetchall()
        return templates.TemplateResponse("index.html", {"request": request, "jobs": jobs})

    @app.post("/upload")
    def upload(file: UploadFile):
        dest = s.inputs_dir / file.filename
        with open(dest, "wb") as f:
            shutil.copyfileobj(file.file, f)
        # run_job creates the job row immediately and reports its id via on_start,
        # so we can redirect to the live job page before processing finishes.
        holder: dict[str, str] = {}
        ev = threading.Event()

        def on_start(job_id: str) -> None:
            holder["id"] = job_id
            ev.set()

        threading.Thread(target=lambda: run_job(dest, on_start=on_start), daemon=True).start()
        ev.wait(timeout=10)
        job_id = holder.get("id", "")
        return RedirectResponse(f"/jobs/{job_id}" if job_id else "/", status_code=303)

    @app.get("/jobs/{job_id}", response_class=HTMLResponse)
    def job_page(request: Request, job_id: str):
        with db() as conn:
            job = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            clips = _clips(conn, job_id)
        if not job:
            return HTMLResponse("job not found", status_code=404)
        return templates.TemplateResponse(
            "job.html", {"request": request, "job": job, "clips": clips}
        )

    @app.get("/jobs/{job_id}/events")
    async def events(job_id: str):
        async def gen():
            while True:
                with db() as conn:
                    job = conn.execute("SELECT status, error FROM jobs WHERE id = ?", (job_id,)).fetchone()
                    n = conn.execute("SELECT COUNT(*) c FROM clips WHERE job_id = ?", (job_id,)).fetchone()
                if not job:
                    break
                yield {"event": "status",
                       "data": json.dumps({"status": job["status"], "detail": job["error"], "clips": n["c"]})}
                if job["status"] in ("done", "error"):
                    break
                await asyncio.sleep(1.0)
        return EventSourceResponse(gen())

    # --- review actions (HTMX fragments) ---------------------------------
    @app.post("/clips/{clip_id}/{action}", response_class=HTMLResponse)
    def clip_action(request: Request, clip_id: str, action: str):
        status = {"keep": "approved", "reject": "rejected"}.get(action)
        if status:
            with db() as conn:
                conn.execute("UPDATE clips SET status = ? WHERE id = ?", (status, clip_id))
                conn.commit()
            log_feedback(clip_id, kept=(status == "approved"))
        with db() as conn:
            clip = conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
            job_id = clip["job_id"]
        return templates.TemplateResponse(
            "_clip.html", {"request": request, "c": _augment(clip), "job_id": job_id}
        )

    @app.post("/clips/{clip_id}/title")
    def edit_title(clip_id: str, title: str = Form(...)):
        with db() as conn:
            conn.execute("UPDATE clips SET title = ? WHERE id = ?", (title, clip_id))
            conn.commit()
        log_feedback(clip_id, edited_title=title)
        return JSONResponse({"ok": True})

    @app.post("/clips/{clip_id}/metrics")
    def add_metrics(clip_id: str, platform: str = Form(...), views: int = Form(0),
                    retention_pct: float = Form(0.0), likes: int = Form(0)):
        log_metrics(clip_id, platform, views=views, retention_pct=retention_pct, likes=likes)
        return JSONResponse({"ok": True})

    @app.post("/retrain")
    def retrain():
        trained = Ranker().train()
        return JSONResponse({"trained": trained})

    return app


def _clips(conn, job_id):
    rows = conn.execute(
        "SELECT * FROM clips WHERE job_id = ? ORDER BY score DESC", (job_id,)
    ).fetchall()
    return [_augment(r) for r in rows]


def _augment(row):
    d = dict(row)
    d["hashtags"] = json.loads(d.get("hashtags_json") or "[]")
    fp = d.get("file_path")
    d["media_url"] = _media_url(fp)
    tp = d.get("thumb_path")
    d["thumb_url"] = _media_url(tp)
    return d


def _media_url(path: str | None) -> str | None:
    if not path:
        return None
    s = get_settings()
    try:
        rel = Path(path).resolve().relative_to(s.outputs_dir.resolve())
        return "/outputs/" + str(rel).replace("\\", "/")
    except Exception:
        return None


app = create_app()
