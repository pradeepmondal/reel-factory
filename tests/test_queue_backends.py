"""Tests for LocalQueueBackend and HuggingFaceQueueBackend (atomic commits & history pruning)."""

from pathlib import Path
import shutil

from shorts_agent.models import JobStatus, RenderJob, SceneSpec
from shorts_agent.worker_interface import HuggingFaceQueueBackend, LocalQueueBackend


class FakeHfApi:
    """In-memory mock of huggingface_hub.HfApi verifying single-commit batching and squashing."""

    def __init__(self, backing_dir: Path) -> None:
        self.backing_dir = backing_dir
        self.created_repos: list[dict] = []
        self.commits: list[dict] = []
        self.squashed_repos: list[str] = []

    def create_repo(self, repo_id: str, repo_type: str, private: bool, exist_ok: bool) -> None:
        self.created_repos.append(
            {"repo_id": repo_id, "repo_type": repo_type, "private": private}
        )

    def create_commit(self, repo_id: str, repo_type: str, operations: list, commit_message: str) -> None:
        self.commits.append({"repo_id": repo_id, "ops": operations, "msg": commit_message})
        for op in operations:
            target = self.backing_dir / op.path_in_repo
            if hasattr(op, "path_or_fileobj"):
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(op.path_or_fileobj, target)
            else:
                if target.exists():
                    target.unlink()

    def list_repo_files(self, repo_id: str, repo_type: str) -> list[str]:
        if not self.backing_dir.exists():
            return []
        return sorted(
            p.relative_to(self.backing_dir).as_posix()
            for p in self.backing_dir.rglob("*")
            if p.is_file()
        )

    def snapshot_download(
        self, repo_id: str, repo_type: str, allow_patterns: list[str], local_dir: str
    ) -> str:
        dest = Path(local_dir)
        for prefix in allow_patterns:
            folder = prefix.replace("/**", "")
            src = self.backing_dir / folder
            if src.exists():
                shutil.copytree(src, dest / folder, dirs_exist_ok=True)
        return local_dir

    def super_squash_history(self, repo_id: str, repo_type: str, commit_message: str) -> None:
        self.squashed_repos.append(repo_id)


def test_local_queue_roundtrip(tmp_path: Path) -> None:
    backend = LocalQueueBackend(tmp_path / "queue")
    job_dir = tmp_path / "jobs" / "job_1"
    (job_dir / "keyframes").mkdir(parents=True)
    (job_dir / "keyframes" / "scene_01.png").write_bytes(b"PNGDATA")

    job = RenderJob(
        job_id="job_1",
        topic="Test local queue roundtrip",
        scenes=[SceneSpec(scene_id="scene_01", visual_prompt="Starry night sky")],
    )
    backend.push_job(job, job_dir)
    assert (tmp_path / "queue" / "pending" / "job_1" / "job.json").exists()
    assert (tmp_path / "queue" / "pending" / "job_1" / "keyframes" / "scene_01.png").exists()

    # Simulate Colab moving job into completed/ with rendered clip
    comp = tmp_path / "queue" / "completed" / "job_1"
    shutil.move(str(tmp_path / "queue" / "pending" / "job_1"), str(comp))
    (comp / "clips").mkdir()
    (comp / "clips" / "scene_01.mp4").write_bytes(b"MP4DATA")

    assert backend.list_completed_job_ids() == ["job_1"]
    pulled = backend.pull_completed_job("job_1", tmp_path / "pulled" / "job_1")
    assert pulled.status == JobStatus.COMPLETED_GPU
    assert (tmp_path / "pulled" / "job_1" / "clips" / "scene_01.mp4").exists()

    backend.ack_completed_job("job_1")
    assert backend.list_completed_job_ids() == []


def test_hf_queue_single_atomic_commit_and_prune(tmp_path: Path) -> None:
    fake_api = FakeHfApi(tmp_path / "hf_remote")
    backend = HuggingFaceQueueBackend(
        repo_id="alice/shorts-factory-queue",
        token="hf_test_token",
        api=fake_api,
    )

    job_dir = tmp_path / "jobs" / "job_hf_1"
    (job_dir / "keyframes").mkdir(parents=True)
    (job_dir / "audio").mkdir(parents=True)
    (job_dir / "keyframes" / "scene_01.png").write_bytes(b"KF")
    (job_dir / "audio" / "narration.wav").write_bytes(b"WAV")

    job = RenderJob(
        job_id="job_hf_1",
        topic="Atomic HF commit test",
        scenes=[SceneSpec(scene_id="scene_01", visual_prompt="Ocean waves at sunrise")],
    )
    dest = backend.push_job(job, job_dir)
    assert dest == "hf://datasets/alice/shorts-factory-queue/pending/job_hf_1"
    assert fake_api.created_repos[0]["private"] is True
    # All 3 files (job.json + keyframe + narration) MUST land in ONE atomic commit
    assert len(fake_api.commits) == 1
    assert len(fake_api.commits[0]["ops"]) == 3

    # Simulate Colab placing completed job in remote repo
    remote_comp = tmp_path / "hf_remote" / "completed" / "job_hf_1"
    shutil.copytree(tmp_path / "hf_remote" / "pending" / "job_hf_1", remote_comp)
    (remote_comp / "clips").mkdir()
    (remote_comp / "clips" / "scene_01.mp4").write_bytes(b"VIDEO")

    assert backend.list_completed_job_ids() == ["job_hf_1"]
    pulled = backend.pull_completed_job("job_hf_1", tmp_path / "local_pull" / "job_hf_1")
    assert pulled.status == JobStatus.COMPLETED_GPU
    assert (tmp_path / "local_pull" / "job_hf_1" / "clips" / "scene_01.mp4").exists()

    backend.ack_completed_job("job_hf_1")
    assert backend.list_completed_job_ids() == []

    msg = backend.prune_history()
    assert "alice/shorts-factory-queue" in msg
    assert fake_api.squashed_repos == ["alice/shorts-factory-queue"]
