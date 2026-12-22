"""Configuration loader combining config.yaml and environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field
import yaml


class ResearchSettings(BaseModel):
    niches: list[str] = Field(default_factory=lambda: ["AI and future technology"])
    daily_idea_count: int = 3
    language: str = "en"
    default_template: str = "narrated"


class NarratedTemplateSettings(BaseModel):
    target_duration_sec: int = 35
    scene_count: int = 5
    bgm_duck_db: float = -18.0
    crossfade_sec: float = 0.25


class MusicVideoTemplateSettings(BaseModel):
    target_duration_sec: int = 35
    scene_count: int = 5
    target_lufs: float = -14.0
    crossfade_sec: float = 0.20


class TemplateSettings(BaseModel):
    narrated: NarratedTemplateSettings = Field(default_factory=NarratedTemplateSettings)
    music_video: MusicVideoTemplateSettings = Field(default_factory=MusicVideoTemplateSettings)


class TTSSettings(BaseModel):
    engine: str = "kokoro"
    kokoro_voice: str = "af_heart"
    kokoro_speed: float = 1.05
    edge_voice: str = "en-US-AndrewMultilingualNeural"
    language: str = "en"


class CaptionSettings(BaseModel):
    whisper_model: str = "tiny"
    font_name: str = "Arial"
    font_size: int = 74
    primary_color: str = "&H00FFFFFF"
    highlight_color: str = "&H0000D7FF"
    outline_color: str = "&H00000000"
    margin_bottom: int = 340
    max_words_per_line: int = 3


class WorkerSettings(BaseModel):
    backend: str = "hf_colab_queue"
    video_model: str = "ltx_2_3_fp8"
    music_model: str = "ace_step_1_5"
    use_keyframes: bool = True
    max_qa_retries: int = 2


class StorageSettings(BaseModel):
    db_path: str = "data/shorts.db"
    jobs_dir: str = "data/jobs"
    ready_dir: str = "data/ready_to_post"
    local_queue_dir: str = "data/local_queue"
    hf_dataset_repo: str = ""


class DashboardSettings(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8765


class YouTubeSettings(BaseModel):
    enabled: bool = False
    privacy_status: str = "private"
    category_id: str = "22"
    client_secrets_path: str = "client_secrets.json"
    token_path: str = "token.json"


class AppConfig(BaseModel):
    project_root: Path = Field(default_factory=lambda: Path.cwd())
    research: ResearchSettings = Field(default_factory=ResearchSettings)
    templates: TemplateSettings = Field(default_factory=TemplateSettings)
    tts: TTSSettings = Field(default_factory=TTSSettings)
    captions: CaptionSettings = Field(default_factory=CaptionSettings)
    worker: WorkerSettings = Field(default_factory=WorkerSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    dashboard: DashboardSettings = Field(default_factory=DashboardSettings)
    youtube: YouTubeSettings = Field(default_factory=YouTubeSettings)

    def resolve_path(self, rel_or_abs: str | Path) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (self.project_root / p).resolve()

    @property
    def db_file(self) -> Path:
        return self.resolve_path(self.storage.db_path)

    @property
    def jobs_path(self) -> Path:
        return self.resolve_path(self.storage.jobs_dir)

    @property
    def ready_path(self) -> Path:
        return self.resolve_path(self.storage.ready_dir)

    @property
    def local_queue_path(self) -> Path:
        return self.resolve_path(self.storage.local_queue_dir)

    def ensure_dirs(self) -> None:
        self.db_file.parent.mkdir(parents=True, exist_ok=True)
        self.jobs_path.mkdir(parents=True, exist_ok=True)
        self.ready_path.mkdir(parents=True, exist_ok=True)
        self.local_queue_path.mkdir(parents=True, exist_ok=True)


def load_config(
    config_path: str | Path | None = None,
    project_root: str | Path | None = None,
) -> AppConfig:
    """Load config.yaml (falling back to config.example.yaml) plus .env overrides."""
    root = Path(project_root).resolve() if project_root else Path.cwd().resolve()
    load_dotenv(root / ".env", override=False)

    raw: dict[str, Any] = {}
    chosen: Path | None = None
    if config_path is not None:
        chosen = Path(config_path)
    else:
        for candidate in (root / "config.yaml", root / "config.example.yaml"):
            if candidate.exists():
                chosen = candidate
                break

    if chosen and chosen.exists():
        loaded = yaml.safe_load(chosen.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw = loaded

    cfg = AppConfig(project_root=root, **raw)

    env_repo = os.environ.get("HF_DATASET_REPO", "").strip()
    if env_repo:
        cfg.storage.hf_dataset_repo = env_repo

    env_backend = os.environ.get("SHORTS_WORKER_BACKEND", "").strip()
    if env_backend:
        cfg.worker.backend = env_backend

    cfg.ensure_dirs()
    return cfg
