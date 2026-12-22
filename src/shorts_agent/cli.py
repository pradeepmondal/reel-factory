"""Unified CLI for Shorts Factory (invoked by users and Antigravity workflows)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import click

from shorts_agent.assembler import assemble_short
from shorts_agent.captions import generate_job_captions
from shorts_agent.config import AppConfig, load_config
from shorts_agent.db import JobStore
from shorts_agent.models import (
    JobStatus,
    MusicSpec,
    QAReport,
    RenderJob,
    ShortTemplate,
    TTSConfigSpec,
    VideoModelChoice,
    WorkerConfigSpec,
    utc_now_iso,
)
from shorts_agent.tts import generate_job_narration
from shorts_agent.worker_interface import get_queue_backend
from shorts_agent.youtube_uploader import upload_short_draft


def _load_ctx(config_path: str | None) -> tuple[AppConfig, JobStore]:
    cfg = load_config(config_path=config_path)
    store = JobStore(cfg.db_file)
    return cfg, store


def _job_dir(cfg: AppConfig, job_id: str) -> Path:
    d = cfg.jobs_path / job_id
    d.mkdir(parents=True, exist_ok=True)
    return d


@click.group()
@click.option("--config", "config_path", default=None, help="Optional path to config.yaml")
@click.pass_context
def main(ctx: click.Context, config_path: str | None) -> None:
    """Shorts Factory CLI — $0 multi-agent Shorts automation."""
    ctx.ensure_object(dict)
    ctx.obj["config_path"] = config_path


@main.command()
@click.option("--topic", required=True, help="Topic or idea title for the Short")
@click.option(
    "--template",
    type=click.Choice(["narrated", "music_video"]),
    default=None,
    help="Short template",
)
@click.option("--niche", default="general", help="Niche / category label")
@click.option("--hook", default="", help="Optional opening hook")
@click.option("--source", default="manual", help="Source label (research_agent, chat, manual)")
@click.option("--approve", "auto_approve", is_flag=True, help="Start as APPROVED instead of PROPOSED")
@click.option("--json-out", is_flag=True, help="Print full job JSON")
@click.pass_context
def propose(
    ctx: click.Context,
    topic: str,
    template: str | None,
    niche: str,
    hook: str,
    source: str,
    auto_approve: bool,
    json_out: bool,
) -> None:
    """Add a new topic proposal to SQLite (skips duplicates unless rejected)."""
    cfg, store = _load_ctx(ctx.obj["config_path"])
    if store.topic_exists(topic):
        click.echo(f"Skipped duplicate topic: {topic}", err=True)
        sys.exit(2)

    tpl = ShortTemplate(template or cfg.research.default_template)
    music_mode = "vocal_song" if tpl == ShortTemplate.MUSIC_VIDEO else "instrumental"
    target_dur = (
        cfg.templates.music_video.target_duration_sec
        if tpl == ShortTemplate.MUSIC_VIDEO
        else cfg.templates.narrated.target_duration_sec
    )

    job = RenderJob(
        topic=topic,
        niche=niche,
        template=tpl,
        status=JobStatus.APPROVED if auto_approve else JobStatus.PROPOSED,
        source=source,
        hook=hook,
        music=MusicSpec(mode=music_mode, duration_sec=float(target_dur)),
        tts=TTSConfigSpec(
            engine="kokoro" if cfg.tts.engine == "kokoro" else "edge",
            voice=cfg.tts.kokoro_voice if cfg.tts.engine == "kokoro" else cfg.tts.edge_voice,
            speed=cfg.tts.kokoro_speed,
            language=cfg.tts.language,
        ),
        worker=WorkerConfigSpec(
            backend="local_mock" if cfg.worker.backend == "local_mock" else "hf_colab_queue",
            video_model=VideoModelChoice(cfg.worker.video_model),
            music_model=cfg.worker.music_model,
            use_keyframes=cfg.worker.use_keyframes,
        ),
    )
    store.upsert(job)
    jdir = _job_dir(cfg, job.job_id)
    (jdir / "job.json").write_text(job.model_dump_json(indent=2), encoding="utf-8")

    if json_out:
        click.echo(job.model_dump_json(indent=2))
    else:
        click.echo(f"Created {job.job_id} [{job.status.value}] ({job.template.value}): {job.topic}")


@main.command("list")
@click.option("--status", default=None, help="Filter by JobStatus")
@click.option("--json-out", is_flag=True, help="Output JSON array")
@click.pass_context
def list_cmd(ctx: click.Context, status: str | None, json_out: bool) -> None:
    """List jobs in the local SQLite database."""
    _, store = _load_ctx(ctx.obj["config_path"])
    jobs = store.list_jobs(status=status)
    if json_out:
        click.echo(json.dumps([j.model_dump() for j in jobs], indent=2))
        return
    if not jobs:
        click.echo("No jobs found.")
        return
    for j in jobs:
        click.echo(
            f"{j.job_id} | {j.status.value:<16} | {j.template.value:<11} | {j.topic[:60]}"
        )


@main.command()
@click.argument("job_id")
@click.pass_context
def show(ctx: click.Context, job_id: str) -> None:
    """Print full RenderJob JSON for a job."""
    _, store = _load_ctx(ctx.obj["config_path"])
    job = store.get(job_id)
    if not job:
        raise click.ClickException(f"Job not found: {job_id}")
    click.echo(job.model_dump_json(indent=2))


@main.command()
@click.argument("job_id")
@click.pass_context
def approve(ctx: click.Context, job_id: str) -> None:
    """Approve a PROPOSED topic so pre-production can start."""
    _, store = _load_ctx(ctx.obj["config_path"])
    job = store.set_status(job_id, JobStatus.APPROVED)
    click.echo(f"Approved {job.job_id}: {job.topic}")


@main.command()
@click.argument("job_id")
@click.pass_context
def reject(ctx: click.Context, job_id: str) -> None:
    """Reject a PROPOSED topic."""
    _, store = _load_ctx(ctx.obj["config_path"])
    job = store.set_status(job_id, JobStatus.REJECTED)
    click.echo(f"Rejected {job.job_id}: {job.topic}")


@main.command("save-job")
@click.argument("json_file", type=click.Path(exists=True, dir_okay=False))
@click.pass_context
def save_job(ctx: click.Context, json_file: str) -> None:
    """Upsert a validated RenderJob from a JSON file (used by Scriptwriter/QA agents)."""
    cfg, store = _load_ctx(ctx.obj["config_path"])
    raw = Path(json_file).read_text(encoding="utf-8")
    job = RenderJob.model_validate_json(raw)
    store.upsert(job)
    jdir = _job_dir(cfg, job.job_id)
    (jdir / "job.json").write_text(job.model_dump_json(indent=2), encoding="utf-8")
    click.echo(f"Saved {job.job_id} [{job.status.value}]")


@main.command()
@click.argument("job_id")
@click.pass_context
def tts(ctx: click.Context, job_id: str) -> None:
    """Generate local M1 voiceover narration (Kokoro-82M / Edge-TTS) and update scene timings."""
    cfg, store = _load_ctx(ctx.obj["config_path"])
    job = store.get(job_id)
    if not job:
        raise click.ClickException(f"Job not found: {job_id}")
    jdir = _job_dir(cfg, job.job_id)
    job.status = JobStatus.PRE_PROD
    job = generate_job_narration(cfg, job, jdir)
    store.upsert(job)
    (jdir / "job.json").write_text(job.model_dump_json(indent=2), encoding="utf-8")
    click.echo(
        f"Generated narration ({job.tts.engine}) at {jdir / (job.tts.rendered_narration_path or '')}"
    )


@main.command()
@click.argument("job_id")
@click.pass_context
def push(ctx: click.Context, job_id: str) -> None:
    """Push a prepared job manifest + inputs to the Hugging Face (or local) pending queue."""
    cfg, store = _load_ctx(ctx.obj["config_path"])
    job = store.get(job_id)
    if not job:
        raise click.ClickException(f"Job not found: {job_id}")
    backend = get_queue_backend(cfg)
    jdir = _job_dir(cfg, job.job_id)
    dest = backend.push_job(job, jdir)
    store.upsert(job)
    click.echo(f"Pushed {job.job_id} -> {dest}")


@main.command()
@click.option("--ack/--no-ack", default=True, help="Remove pulled jobs from remote completed/")
@click.pass_context
def pull(ctx: click.Context, ack: bool) -> None:
    """Pull all completed GPU renders from Hugging Face (or local) into data/jobs/."""
    cfg, store = _load_ctx(ctx.obj["config_path"])
    backend = get_queue_backend(cfg)
    completed_ids = backend.list_completed_job_ids()
    if not completed_ids:
        click.echo("No completed jobs in queue.")
        return
    for jid in completed_ids:
        jdir = _job_dir(cfg, jid)
        job = backend.pull_completed_job(jid, jdir)
        store.upsert(job)
        if ack:
            backend.ack_completed_job(jid)
        click.echo(f"Pulled completed job {jid} -> {jdir}")


@main.command()
@click.argument("job_id")
@click.option("--no-whisper", is_flag=True, help="Use deterministic fallback timings instead of Whisper")
@click.pass_context
def captions(ctx: click.Context, job_id: str, no_whisper: bool) -> None:
    """Generate animated Shorts ASS captions for a job."""
    cfg, store = _load_ctx(ctx.obj["config_path"])
    job = store.get(job_id)
    if not job:
        raise click.ClickException(f"Job not found: {job_id}")
    jdir = _job_dir(cfg, job.job_id)
    ass_path = generate_job_captions(cfg, job, jdir, use_whisper=not no_whisper)
    store.upsert(job)
    (jdir / "job.json").write_text(job.model_dump_json(indent=2), encoding="utf-8")
    click.echo(f"Generated captions: {ass_path}")


@main.command()
@click.argument("job_id")
@click.pass_context
def assemble(ctx: click.Context, job_id: str) -> None:
    """Assemble final 1080x1920 Short with FFmpeg, audio ducking, captions, and QA contact sheet."""
    cfg, store = _load_ctx(ctx.obj["config_path"])
    job = store.get(job_id)
    if not job:
        raise click.ClickException(f"Job not found: {job_id}")
    jdir = _job_dir(cfg, job.job_id)
    job.status = JobStatus.ASSEMBLING
    store.upsert(job)
    final_mp4, qa_sheet = assemble_short(cfg, job, jdir)
    job.status = JobStatus.READY_FOR_REVIEW
    job.updated_at = utc_now_iso()
    store.upsert(job)
    (jdir / "job.json").write_text(job.model_dump_json(indent=2), encoding="utf-8")
    click.echo(f"Assembled {job.job_id}: {final_mp4} (QA sheet: {qa_sheet})")


@main.command("record-qa")
@click.argument("job_id")
@click.option("--passed/--failed", required=True)
@click.option("--notes", default="")
@click.option("--failed-scene", "failed_scenes", multiple=True)
@click.option("--requeue/--no-requeue", default=True)
@click.pass_context
def record_qa(
    ctx: click.Context,
    job_id: str,
    passed: bool,
    notes: str,
    failed_scenes: tuple[str, ...],
    requeue: bool,
) -> None:
    """Record multimodal QA verdict and selectively re-queue failed scenes if under retry cap."""
    cfg, store = _load_ctx(ctx.obj["config_path"])
    job = store.get(job_id)
    if not job:
        raise click.ClickException(f"Job not found: {job_id}")

    report = QAReport(
        passed=passed,
        issues=[notes] if (not passed and notes) else [],
        failed_scene_ids=list(failed_scenes),
        notes=notes,
    )
    job.qa_report = report

    if passed:
        job.status = JobStatus.READY_FOR_REVIEW
        store.upsert(job)
        click.echo(f"QA PASSED for {job.job_id} -> READY_FOR_REVIEW")
        return

    if requeue and failed_scenes and job.retry_count < cfg.worker.max_qa_retries:
        job.mark_scenes_for_retry(list(failed_scenes))
        backend = get_queue_backend(cfg)
        jdir = _job_dir(cfg, job.job_id)
        dest = backend.push_job(job, jdir)
        store.upsert(job)
        click.echo(
            f"QA FAILED for {job.job_id}; re-queued scenes {list(failed_scenes)} "
            f"(retry {job.retry_count}/{cfg.worker.max_qa_retries}) -> {dest}"
        )
    else:
        job.status = JobStatus.QA_FAILED
        store.upsert(job)
        click.echo(f"QA FAILED for {job.job_id} -> QA_FAILED")


@main.command("prune-remote")
@click.pass_context
def prune_remote(ctx: click.Context) -> None:
    """Squash Git history on the private Hugging Face dataset to reclaim storage quota."""
    cfg, _ = _load_ctx(ctx.obj["config_path"])
    backend = get_queue_backend(cfg)
    msg = backend.prune_history()
    click.echo(msg)


@main.command("upload-youtube")
@click.argument("job_id")
@click.pass_context
def upload_youtube(ctx: click.Context, job_id: str) -> None:
    """Upload a READY_FOR_REVIEW Short as a private/unlisted YouTube draft."""
    cfg, store = _load_ctx(ctx.obj["config_path"])
    job = store.get(job_id)
    if not job:
        raise click.ClickException(f"Job not found: {job_id}")
    video_id = upload_short_draft(cfg, job)
    job.youtube_video_id = video_id
    job.status = JobStatus.PUBLISHED
    store.upsert(job)
    click.echo(f"Uploaded draft for {job.job_id}: https://youtube.com/shorts/{video_id}")


@main.command()
@click.option("--host", default=None, help="Host interface (default 127.0.0.1)")
@click.option("--port", type=int, default=None, help="Port (default 8765)")
@click.pass_context
def dashboard(ctx: click.Context, host: str | None, port: int | None) -> None:
    """Launch the local FastAPI Web Dashboard for approving topics and reviewing Shorts."""
    import uvicorn
    from shorts_agent.dashboard.app import create_app

    cfg, _ = _load_ctx(ctx.obj["config_path"])
    app = create_app(cfg)
    uvicorn.run(
        app,
        host=host or cfg.dashboard.host,
        port=port or cfg.dashboard.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
