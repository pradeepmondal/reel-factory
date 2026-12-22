"""Tests for FastAPI Web Dashboard endpoints and CLI commands."""

from pathlib import Path

from click.testing import CliRunner
from fastapi.testclient import TestClient
import yaml

from shorts_agent.cli import main as cli_main
from shorts_agent.config import AppConfig
from shorts_agent.dashboard.app import create_app


def test_dashboard_api_lifecycle_and_security(tmp_path: Path) -> None:
    cfg = AppConfig(project_root=tmp_path)
    cfg.worker.backend = "local_mock"
    cfg.ensure_dirs()

    app = create_app(cfg)
    client = TestClient(app)

    # Index HTML renders cleanly
    home = client.get("/")
    assert home.status_code == 200
    assert "Shorts Factory" in home.text

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["worker_backend"] == "local_mock"

    # Create PROPOSED job
    created = client.post(
        "/api/jobs",
        json={
            "topic": "How quantum tunneling makes the Sun shine",
            "template": "narrated",
            "niche": "physics",
            "auto_approve": False,
        },
    )
    assert created.status_code == 201
    jid = created.json()["job_id"]
    assert created.json()["status"] == "PROPOSED"

    # Duplicate topic returns 409
    dup = client.post(
        "/api/jobs",
        json={"topic": "How quantum tunneling makes the Sun shine", "template": "narrated"},
    )
    assert dup.status_code == 409

    # Approve via API
    approved = client.post(f"/api/jobs/{jid}/approve")
    assert approved.status_code == 200
    assert approved.json()["status"] == "APPROVED"

    # Serve a media file inside job_dir, reject traversal outside
    media_file = cfg.jobs_path / jid / "sample.txt"
    media_file.write_text("hello", encoding="utf-8")
    ok_media = client.get(f"/api/media/{jid}/sample.txt")
    assert ok_media.status_code == 200
    assert ok_media.text == "hello"

    bad_media = client.get(f"/api/media/{jid}/../../config.yaml")
    assert bad_media.status_code in (403, 404)


def test_cli_propose_approve_push_and_prune_local(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        yaml.safe_dump(
            {
                "worker": {"backend": "local_mock", "video_model": "ltx_2_3_fp8"},
                "storage": {
                    "db_path": str(tmp_path / "data" / "shorts.db"),
                    "jobs_dir": str(tmp_path / "data" / "jobs"),
                    "ready_dir": str(tmp_path / "data" / "ready"),
                    "local_queue_dir": str(tmp_path / "data" / "queue"),
                },
            }
        ),
        encoding="utf-8",
    )

    runner = CliRunner()
    res = runner.invoke(
        cli_main,
        [
            "--config",
            str(cfg_file),
            "propose",
            "--topic",
            "Deep sea bioluminescence secrets",
            "--template",
            "narrated",
            "--json-out",
        ],
    )
    assert res.exit_code == 0, res.output
    import json

    job = json.loads(res.output)
    jid = job["job_id"]
    assert job["status"] == "PROPOSED"

    res_app = runner.invoke(cli_main, ["--config", str(cfg_file), "approve", jid])
    assert res_app.exit_code == 0

    res_push = runner.invoke(cli_main, ["--config", str(cfg_file), "push", jid])
    assert res_push.exit_code == 0
    assert (tmp_path / "data" / "queue" / "pending" / jid / "job.json").exists()

    res_prune = runner.invoke(cli_main, ["--config", str(cfg_file), "prune-remote"])
    assert res_prune.exit_code == 0
