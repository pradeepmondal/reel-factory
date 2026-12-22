"""Pluggable async render queue backends: Hugging Face Private Dataset & Local Mock."""

from __future__ import annotations

from abc import ABC, abstractmethod
import os
from pathlib import Path
import shutil
from typing import Any

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

from shorts_agent.config import AppConfig
from shorts_agent.models import JobStatus, RenderJob, utc_now_iso


class RenderQueueBackend(ABC):
    """Abstract queue interface decoupling local Antigravity workflows from GPU hosts."""

    @abstractmethod
    def push_job(self, job: RenderJob, job_dir: Path) -> str:
        """Upload job manifest + input assets (keyframes/narration) to pending queue."""

    @abstractmethod
    def list_completed_job_ids(self) -> list[str]:
        """Return job IDs present in the completed queue."""

    @abstractmethod
    def pull_completed_job(self, job_id: str, target_job_dir: Path) -> RenderJob:
        """Download completed clips, music, and updated job manifest into target_job_dir."""

    @abstractmethod
    def ack_completed_job(self, job_id: str) -> None:
        """Remove a processed job from the remote completed queue."""

    def prune_history(self) -> str:
        """Optional storage compaction (no-op for local backend)."""
        return "Nothing to prune for this backend."


class LocalQueueBackend(RenderQueueBackend):
    """Filesystem queue backend for offline dry runs, local testing, and CI."""

    def __init__(self, queue_root: Path) -> None:
        self.queue_root = Path(queue_root)
        self.pending_dir = self.queue_root / "pending"
        self.completed_dir = self.queue_root / "completed"
        self.pending_dir.mkdir(parents=True, exist_ok=True)
        self.completed_dir.mkdir(parents=True, exist_ok=True)

    def push_job(self, job: RenderJob, job_dir: Path) -> str:
        dest = self.pending_dir / job.job_id
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True, exist_ok=True)

        # Write manifest + copy input assets (keyframes & narration if present)
        job.status = JobStatus.PENDING_GPU
        job.updated_at = utc_now_iso()
        (dest / "job.json").write_text(job.model_dump_json(indent=2), encoding="utf-8")

        for rel_name in ("keyframes", "audio"):
            src_sub = job_dir / rel_name
            if src_sub.exists():
                shutil.copytree(src_sub, dest / rel_name, dirs_exist_ok=True)

        return str(dest)

    def list_completed_job_ids(self) -> list[str]:
        if not self.completed_dir.exists():
            return []
        return sorted(
            p.name
            for p in self.completed_dir.iterdir()
            if p.is_dir() and (p / "job.json").exists()
        )

    def pull_completed_job(self, job_id: str, target_job_dir: Path) -> RenderJob:
        src = self.completed_dir / job_id
        manifest_path = src / "job.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Completed job manifest missing: {manifest_path}")

        target_job_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, target_job_dir, dirs_exist_ok=True)
        job = RenderJob.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        job.status = JobStatus.COMPLETED_GPU
        job.updated_at = utc_now_iso()
        (target_job_dir / "job.json").write_text(
            job.model_dump_json(indent=2), encoding="utf-8"
        )
        return job

    def ack_completed_job(self, job_id: str) -> None:
        src = self.completed_dir / job_id
        if src.exists():
            shutil.rmtree(src)


class HuggingFaceQueueBackend(RenderQueueBackend):
    """
    Private Hugging Face Dataset queue backend (100 GB free private storage).

    Uses single atomic commits per job push/ack to stay well under Hub commit rate limits,
    and supports `prune_history()` via `super_squash_history` to reclaim Git/LFS space.
    """

    def __init__(
        self,
        repo_id: str,
        token: str | None = None,
        api: HfApi | Any | None = None,
    ) -> None:
        if not repo_id:
            raise ValueError(
                "HF_DATASET_REPO is required for hf_colab_queue backend. "
                "Set it in .env or config.yaml (e.g. your-username/shorts-factory-queue)."
            )
        self.repo_id = repo_id
        self.token = token or os.environ.get("HF_TOKEN")
        if not self.token and api is None:
            raise ValueError(
                "HF_TOKEN environment variable is required for private Hugging Face dataset sync. "
                "Create a Fine-Grained Token scoped strictly to your queue dataset repo."
            )
        self.api = api if api is not None else HfApi(token=self.token)
        self._repo_verified = False

    def _ensure_private_repo(self) -> None:
        if self._repo_verified:
            return
        self.api.create_repo(
            repo_id=self.repo_id,
            repo_type="dataset",
            private=True,
            exist_ok=True,
        )
        self._repo_verified = True

    def push_job(self, job: RenderJob, job_dir: Path) -> str:
        self._ensure_private_repo()
        job.status = JobStatus.PENDING_GPU
        job.updated_at = utc_now_iso()

        job_dir.mkdir(parents=True, exist_ok=True)
        manifest_file = job_dir / "job.json"
        manifest_file.write_text(job.model_dump_json(indent=2), encoding="utf-8")

        operations: list[CommitOperationAdd] = [
            CommitOperationAdd(
                path_in_repo=f"pending/{job.job_id}/job.json",
                path_or_fileobj=str(manifest_file),
            )
        ]

        # Bundle input keyframes and narration audio in the SAME atomic commit
        for sub in ("keyframes", "audio"):
            sub_dir = job_dir / sub
            if sub_dir.exists():
                for file_path in sorted(sub_dir.rglob("*")):
                    if file_path.is_file():
                        rel = file_path.relative_to(job_dir).as_posix()
                        operations.append(
                            CommitOperationAdd(
                                path_in_repo=f"pending/{job.job_id}/{rel}",
                                path_or_fileobj=str(file_path),
                            )
                        )

        self.api.create_commit(
            repo_id=self.repo_id,
            repo_type="dataset",
            operations=operations,
            commit_message=f"Queue pending job {job.job_id} ({len(operations)} files)",
        )
        return f"hf://datasets/{self.repo_id}/pending/{job.job_id}"

    def list_completed_job_ids(self) -> list[str]:
        self._ensure_private_repo()
        files = self.api.list_repo_files(repo_id=self.repo_id, repo_type="dataset")
        job_ids: set[str] = set()
        for path in files:
            parts = path.split("/")
            if len(parts) == 3 and parts[0] == "completed" and parts[2] == "job.json":
                job_ids.add(parts[1])
        return sorted(job_ids)

    def pull_completed_job(self, job_id: str, target_job_dir: Path) -> RenderJob:
        self._ensure_private_repo()
        target_job_dir.mkdir(parents=True, exist_ok=True)

        # Download only completed/<job_id>/** into a temporary staging dir, then flatten into target_job_dir
        stage_dir = target_job_dir / ".hf_stage"
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)

        self.api.snapshot_download(
            repo_id=self.repo_id,
            repo_type="dataset",
            allow_patterns=[f"completed/{job_id}/**"],
            local_dir=str(stage_dir),
        )

        pulled_root = stage_dir / "completed" / job_id
        manifest_path = pulled_root / "job.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Downloaded completed/{job_id}/job.json not found in {pulled_root}"
            )

        shutil.copytree(pulled_root, target_job_dir, dirs_exist_ok=True)
        shutil.rmtree(stage_dir, ignore_errors=True)

        job = RenderJob.model_validate_json(
            (target_job_dir / "job.json").read_text(encoding="utf-8")
        )
        job.status = JobStatus.COMPLETED_GPU
        job.updated_at = utc_now_iso()
        (target_job_dir / "job.json").write_text(
            job.model_dump_json(indent=2), encoding="utf-8"
        )
        return job

    def ack_completed_job(self, job_id: str) -> None:
        self._ensure_private_repo()
        files = self.api.list_repo_files(repo_id=self.repo_id, repo_type="dataset")
        prefix = f"completed/{job_id}/"
        to_delete = [
            CommitOperationDelete(path_in_repo=f)
            for f in files
            if f.startswith(prefix)
        ]
        if not to_delete:
            return
        self.api.create_commit(
            repo_id=self.repo_id,
            repo_type="dataset",
            operations=to_delete,
            commit_message=f"Ack & remove completed job {job_id}",
        )

    def prune_history(self) -> str:
        """Squash Git history on the private dataset repo to reclaim deleted LFS/Xet storage."""
        self._ensure_private_repo()
        self.api.super_squash_history(
            repo_id=self.repo_id,
            repo_type="dataset",
            commit_message="Squash queue history to reclaim private storage",
        )
        return f"Squashed Git history on private dataset {self.repo_id}."


def get_queue_backend(cfg: AppConfig) -> RenderQueueBackend:
    """Factory returning the configured render queue backend."""
    if cfg.worker.backend == "local_mock":
        return LocalQueueBackend(cfg.local_queue_path)
    if cfg.worker.backend == "hf_colab_queue":
        return HuggingFaceQueueBackend(repo_id=cfg.storage.hf_dataset_repo)
    raise ValueError(f"Unsupported worker backend: {cfg.worker.backend}")
