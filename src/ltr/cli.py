"""Command-line entry point (Typer). Mirrors the web app over the same pipeline."""

from __future__ import annotations

from pathlib import Path

import typer
from rich import print as rprint

from ltr.config import get_settings

app = typer.Typer(help="Landscape to Reel — long-form video -> vertical short clips.")


@app.command()
def init() -> None:
    """Create data directories and the SQLite database."""
    from ltr.db import init_db

    s = get_settings()
    s.ensure_dirs()
    init_db(s.db_path)
    rprint(f"[green]Initialized[/] db at {s.db_path}")


@app.command()
def info(video: Path | None = typer.Argument(None, help="Optional video to probe")) -> None:
    """Show config/paths, and probe a video if given."""
    s = get_settings()
    rprint({
        "default_model": s.llm_default_model,
        "quality_model": s.llm_quality_model or "(unset)",
        "whisper_model": s.whisper_model,
        "device": s.device,
        "data_dir": str(s.data_dir),
    })
    if video:
        from ltr.pipeline.ingest import probe

        rprint(dict(probe(video)))


@app.command()
def run(video: Path = typer.Argument(..., help="Source video to process")) -> None:
    """Run the full pipeline on one video."""
    from ltr.pipeline.orchestrator import run_job

    job_id = run_job(video)
    rprint(f"[green]Job {job_id}[/] finished — see data/outputs/{job_id}/")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Launch the local web app."""
    import uvicorn

    uvicorn.run("ltr.web.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
