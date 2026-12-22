"""Core Pydantic schemas shared across CLI, workflows, Colab worker, and dashboard."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal
import uuid

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def new_job_id() -> str:
    """Generate a compact sortable job identifier."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    return f"short_{stamp}_{suffix}"


class ShortTemplate(str, Enum):
    NARRATED = "narrated"
    MUSIC_VIDEO = "music_video"


class JobStatus(str, Enum):
    PROPOSED = "PROPOSED"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    PRE_PROD = "PRE_PROD"
    PENDING_GPU = "PENDING_GPU"
    RENDERING = "RENDERING"
    COMPLETED_GPU = "COMPLETED_GPU"
    ASSEMBLING = "ASSEMBLING"
    QA_FAILED = "QA_FAILED"
    READY_FOR_REVIEW = "READY_FOR_REVIEW"
    PUBLISHED = "PUBLISHED"


class VideoModelChoice(str, Enum):
    LTX_2_3_FP8 = "ltx_2_3_fp8"
    WAN_2_2_5B = "wan_2_2_5b"
    MINIMAX_H3_INT8 = "minimax_h3_int8"


class SceneSpec(BaseModel):
    scene_id: str = Field(..., description="Unique scene identifier, e.g. scene_01")
    duration_sec: float = Field(default=6.0, ge=2.0, le=15.0)
    visual_prompt: str = Field(..., min_length=5)
    camera_motion: str = Field(default="smooth cinematic push-in")
    narration_segment: str = Field(default="")
    keyframe_path: str | None = Field(default=None)
    rendered_clip_path: str | None = Field(default=None)
    audio_reactive: bool = Field(default=False)
    needs_rerender: bool = Field(default=True)


class MusicSpec(BaseModel):
    mode: Literal["instrumental", "vocal_song"] = "instrumental"
    style_prompt: str = Field(
        default="cinematic ambient electronic, subtle pulse, clean modern mix"
    )
    lyrics: str = Field(default="")
    duration_sec: float = Field(default=35.0, ge=10.0, le=90.0)
    bpm: int = Field(default=110, ge=60, le=180)
    rendered_audio_path: str | None = Field(default=None)


class TTSConfigSpec(BaseModel):
    engine: Literal["kokoro", "edge"] = "kokoro"
    voice: str = "af_heart"
    speed: float = Field(default=1.05, ge=0.5, le=2.0)
    language: str = "en"
    rendered_narration_path: str | None = None


class WorkerConfigSpec(BaseModel):
    backend: Literal["hf_colab_queue", "local_mock"] = "hf_colab_queue"
    video_model: VideoModelChoice = VideoModelChoice.LTX_2_3_FP8
    music_model: str = "ace_step_1_5"
    use_keyframes: bool = True
    aspect_ratio: Literal["9:16"] = "9:16"
    width: int = 576
    height: int = 1024
    fps: int = 24


class QAReport(BaseModel):
    passed: bool
    issues: list[str] = Field(default_factory=list)
    failed_scene_ids: list[str] = Field(default_factory=list)
    notes: str = ""
    reviewed_at: str = Field(default_factory=utc_now_iso)


class RenderJob(BaseModel):
    job_id: str = Field(default_factory=new_job_id)
    topic: str = Field(..., min_length=3)
    niche: str = Field(default="general")
    template: ShortTemplate = ShortTemplate.NARRATED
    status: JobStatus = JobStatus.PROPOSED
    source: str = Field(default="manual")  # "research_agent" | "chat" | "dashboard" | "manual"
    hook: str = Field(default="")
    full_script: str = Field(default="")
    title: str = Field(default="")
    description: str = Field(default="")
    hashtags: list[str] = Field(default_factory=list)
    scenes: list[SceneSpec] = Field(default_factory=list)
    music: MusicSpec = Field(default_factory=MusicSpec)
    tts: TTSConfigSpec = Field(default_factory=TTSConfigSpec)
    worker: WorkerConfigSpec = Field(default_factory=WorkerConfigSpec)
    captions_ass_path: str | None = None
    output_video_path: str | None = None
    qa_contact_sheet_path: str | None = None
    youtube_video_id: str | None = None
    retry_count: int = 0
    qa_report: QAReport | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)

    def mark_scenes_for_retry(self, failed_scene_ids: list[str]) -> None:
        """Mark only the failed scenes for GPU re-rendering and increment retry count."""
        failed_set = set(failed_scene_ids)
        for scene in self.scenes:
            scene.needs_rerender = scene.scene_id in failed_set
        self.retry_count += 1
        self.status = JobStatus.PENDING_GPU
        self.updated_at = utc_now_iso()
