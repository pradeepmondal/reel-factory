"""FastAPI backend for the local Shorts Factory Web Dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from shorts_agent.config import AppConfig, load_config
from shorts_agent.db import JobStore
from shorts_agent.models import (
    JobStatus,
    MusicSpec,
    RenderJob,
    ShortTemplate,
    TTSConfigSpec,
    VideoModelChoice,
    WorkerConfigSpec,
)


STATIC_DIR = Path(__file__).parent / "static"


class CreateJobRequest(BaseModel):
    topic: str = Field(..., min_length=3)
    template: ShortTemplate = ShortTemplate.NARRATED
    niche: str = "general"
    hook: str = ""
    auto_approve: bool = True


def create_app(cfg: AppConfig | None = None) -> FastAPI:
    app_cfg = cfg or load_config()
    store = JobStore(app_cfg.db_file)

    app = FastAPI(title="Shorts Factory Dashboard", version="0.1.0")
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_file = STATIC_DIR / "index.html"
        if not html_file.exists():
            raise HTTPException(status_code=404, detail="Dashboard UI not found")
        return HTMLResponse(html_file.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "worker_backend": app_cfg.worker.backend,
            "video_model": app_cfg.worker.video_model,
            "music_model": app_cfg.worker.music_model,
            "hf_dataset_repo": app_cfg.storage.hf_dataset_repo or "(not configured)",
        }

    @app.get("/api/jobs")
    def list_jobs(status: str | None = None) -> dict[str, Any]:
        jobs = store.list_jobs(status=status)
        counts: dict[str, int] = {}
        for j in store.list_jobs():
            counts[j.status.value] = counts.get(j.status.value, 0) + 1
        return {
            "jobs": [j.model_dump() for j in jobs],
            "counts": counts,
        }

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        job = store.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return job.model_dump()

    @app.post("/api/jobs", status_code=201)
    def create_job(req: CreateJobRequest) -> dict[str, Any]:
        if store.topic_exists(req.topic):
            raise HTTPException(status_code=409, detail="Topic already exists in queue")

        music_mode = (
            "vocal_song" if req.template == ShortTemplate.MUSIC_VIDEO else "instrumental"
        )
        job = RenderJob(
            topic=req.topic.strip(),
            niche=req.niche.strip() or "general",
            template=req.template,
            status=JobStatus.APPROVED if req.auto_approve else JobStatus.PROPOSED,
            source="dashboard",
            hook=req.hook.strip(),
            music=MusicSpec(mode=music_mode),
            tts=TTSConfigSpec(
                engine="kokoro" if app_cfg.tts.engine == "kokoro" else "edge",
                voice=(
                    app_cfg.tts.kokoro_voice
                    if app_cfg.tts.engine == "kokoro"
                    else app_cfg.tts.edge_voice
                ),
                speed=app_cfg.tts.kokoro_speed,
                language=app_cfg.tts.language,
            ),
            worker=WorkerConfigSpec(
                backend=(
                    "local_mock"
                    if app_cfg.worker.backend == "local_mock"
                    else "hf_colab_queue"
                ),
                video_model=VideoModelChoice(app_cfg.worker.video_model),
                music_model=app_cfg.worker.music_model,
                use_keyframes=app_cfg.worker.use_keyframes,
            ),
        )
        store.upsert(job)
        jdir = app_cfg.jobs_path / job.job_id
        jdir.mkdir(parents=True, exist_ok=True)
        (jdir / "job.json").write_text(job.model_dump_json(indent=2), encoding="utf-8")
        return job.model_dump()

    @app.post("/api/jobs/{job_id}/approve")
    def approve_job(job_id: str) -> dict[str, Any]:
        try:
            job = store.set_status(job_id, JobStatus.APPROVED)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return job.model_dump()

    @app.post("/api/jobs/{job_id}/reject")
    def reject_job(job_id: str) -> dict[str, Any]:
        try:
            job = store.set_status(job_id, JobStatus.REJECTED)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return job.model_dump()

    @app.get("/api/media/{job_id}/{file_path:path}")
    def get_media(job_id: str, file_path: str) -> FileResponse:
        # Strict path traversal check
        base = (app_cfg.jobs_path / job_id).resolve()
        candidate = (base / file_path).resolve()
        if not str(candidate).startswith(str(base)):
            raise HTTPException(status_code=403, detail="Invalid media path")
        if not candidate.exists() or not candidate.is_file():
            raise HTTPException(status_code=404, detail="Media file not found")
        return FileResponse(candidate)

    return app
