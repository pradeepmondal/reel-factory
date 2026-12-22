"""Tests for Pydantic models, SQLite JobStore, deduplication, and selective retries."""

from pathlib import Path

from shorts_agent.db import JobStore
from shorts_agent.models import (
    JobStatus,
    MusicSpec,
    RenderJob,
    SceneSpec,
    ShortTemplate,
)


def test_job_store_crud_and_dedup(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "shorts.db")

    job = RenderJob(
        topic="Why Neutron Stars Spin 700 Times Per Second!",
        template=ShortTemplate.NARRATED,
        niche="space",
        source="research_agent",
        scenes=[
            SceneSpec(scene_id="scene_01", duration_sec=5.0, visual_prompt="Glowing pulsar in deep space"),
            SceneSpec(scene_id="scene_02", duration_sec=5.0, visual_prompt="Magnetic field lines pulsing"),
        ],
    )
    store.upsert(job)

    assert store.topic_exists("why neutron stars spin 700 times per second")
    fetched = store.get(job.job_id)
    assert fetched is not None
    assert fetched.status == JobStatus.PROPOSED
    assert len(fetched.scenes) == 2

    approved = store.set_status(job.job_id, JobStatus.APPROVED)
    assert approved.status == JobStatus.APPROVED
    assert len(store.list_jobs(status=JobStatus.APPROVED)) == 1

    # Rejected topics should no longer block re-proposing the topic
    store.set_status(job.job_id, JobStatus.REJECTED)
    assert not store.topic_exists("Why Neutron Stars Spin 700 Times Per Second!")


def test_selective_scene_retry_preserves_good_scenes() -> None:
    job = RenderJob(
        topic="Neon rain lo-fi cyber ballad",
        template=ShortTemplate.MUSIC_VIDEO,
        music=MusicSpec(mode="vocal_song", lyrics="Neon rain falling slow"),
        scenes=[
            SceneSpec(scene_id="scene_01", visual_prompt="Cyberpunk street in rain", needs_rerender=False),
            SceneSpec(scene_id="scene_02", visual_prompt="Train passing neon billboards", needs_rerender=False),
            SceneSpec(scene_id="scene_03", visual_prompt="Reflections on wet asphalt", needs_rerender=False),
        ],
    )
    job.mark_scenes_for_retry(["scene_02"])

    assert job.retry_count == 1
    assert job.status == JobStatus.PENDING_GPU
    assert [s.needs_rerender for s in job.scenes] == [False, True, False]
