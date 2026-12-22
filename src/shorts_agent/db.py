"""SQLite persistence layer for topics, approval gates, and Shorts render jobs."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import re
import sqlite3
from typing import Iterator

from shorts_agent.models import JobStatus, RenderJob, utc_now_iso


def _normalize_topic(topic: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", "", topic.lower())).strip()


class JobStore:
    """Thread-safe SQLite store for ShortsFactory RenderJobs."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    topic TEXT NOT NULL,
                    topic_norm TEXT NOT NULL,
                    template TEXT NOT NULL,
                    status TEXT NOT NULL,
                    source TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_topic_norm ON jobs(topic_norm)"
            )

    def topic_exists(self, topic: str) -> bool:
        """Check whether a substantially identical topic already exists (excluding REJECTED)."""
        norm = _normalize_topic(topic)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM jobs WHERE topic_norm = ? AND status != ? LIMIT 1",
                (norm, JobStatus.REJECTED.value),
            ).fetchone()
            return row is not None

    def upsert(self, job: RenderJob) -> RenderJob:
        """Insert or update a RenderJob atomically."""
        job.updated_at = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, topic, topic_norm, template, status, source,
                    created_at, updated_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    topic = excluded.topic,
                    topic_norm = excluded.topic_norm,
                    template = excluded.template,
                    status = excluded.status,
                    source = excluded.source,
                    updated_at = excluded.updated_at,
                    payload_json = excluded.payload_json
                """,
                (
                    job.job_id,
                    job.topic,
                    _normalize_topic(job.topic),
                    job.template.value,
                    job.status.value,
                    job.source,
                    job.created_at,
                    job.updated_at,
                    job.model_dump_json(),
                ),
            )
        return job

    def get(self, job_id: str) -> RenderJob | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if row is None:
                return None
            return RenderJob.model_validate_json(row["payload_json"])

    def list_jobs(
        self,
        status: JobStatus | str | None = None,
        limit: int = 200,
    ) -> list[RenderJob]:
        query = "SELECT payload_json FROM jobs"
        params: list[object] = []
        if status is not None:
            status_val = status.value if isinstance(status, JobStatus) else str(status)
            query += " WHERE status = ?"
            params.append(status_val)
        query += " ORDER BY updated_at DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [RenderJob.model_validate_json(r["payload_json"]) for r in rows]

    def set_status(self, job_id: str, new_status: JobStatus) -> RenderJob:
        job = self.get(job_id)
        if job is None:
            raise KeyError(f"Job not found: {job_id}")
        job.status = new_status
        return self.upsert(job)

    def delete(self, job_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
            return cur.rowcount > 0
