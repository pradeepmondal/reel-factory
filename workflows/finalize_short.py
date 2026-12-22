"""Antigravity run_workflow script: Pull completed Colab renders, assemble with FFmpeg & run multimodal QA."""

import json
from pathlib import Path
import subprocess

REPO_ROOT = Path(WORKSPACES[0]) if WORKSPACES else Path.cwd()

phase("Pull Completed GPU Jobs")
pull_proc = subprocess.run(
    ["uv", "run", "shorts-agent", "pull"],
    cwd=str(REPO_ROOT),
    capture_output=True,
    text=True,
    check=True,
)
log(pull_proc.stdout.strip())

list_proc = subprocess.run(
    ["uv", "run", "shorts-agent", "list", "--status", "COMPLETED_GPU", "--json-out"],
    cwd=str(REPO_ROOT),
    capture_output=True,
    text=True,
    check=True,
)
completed_jobs = json.loads(list_proc.stdout or "[]")

if not completed_jobs:
    print("No COMPLETED_GPU jobs awaiting assembly.")
else:
    QA_SCHEMA = {
        "type": "object",
        "properties": {
            "passed": {"type": "boolean"},
            "failed_scene_ids": {"type": "array", "items": {"type": "string"}},
            "notes": {"type": "string"},
        },
        "required": ["passed", "failed_scene_ids", "notes"],
    }

    async def assemble_and_qa(job: dict) -> str:
        jid = job["job_id"]
        job_dir = REPO_ROOT / "data" / "jobs" / jid

        log(f"Generating animated ASS captions for {jid}...")
        subprocess.run(
            ["uv", "run", "shorts-agent", "captions", jid],
            cwd=str(REPO_ROOT),
            check=True,
        )

        log(f"Assembling final 1080x1920 Short via FFmpeg for {jid}...")
        subprocess.run(
            ["uv", "run", "shorts-agent", "assemble", jid],
            cwd=str(REPO_ROOT),
            check=True,
        )

        contact_sheet = job_dir / "qa_contact_sheet.jpg"
        final_mp4 = job_dir / "final_short.mp4"

        qa = await agent(
            f"""Inspect the assembled Short for job {jid} ("{job.get('title') or job['topic']}").
Use `read_file` on:
1. {contact_sheet} (visual frame grid)
2. {final_mp4} (video + audio check)

Verify:
- 9:16 framing is clean with no black bars or severe visual corruption.
- Animated captions are legible and inside the vertical safe zone.
- Audio plays cleanly without distortion.

If everything is acceptable for a Short, return passed=true. Otherwise return passed=false and list only the specific broken scene_ids (e.g. ["scene_02"]).""",
            schema=QA_SCHEMA,
            role=f"Multimodal QA ({jid})",
            model="flash",
        )

        cmd = [
            "uv",
            "run",
            "shorts-agent",
            "record-qa",
            jid,
            "--passed" if qa["passed"] else "--failed",
            "--notes",
            qa["notes"],
        ]
        for bad_scene in qa.get("failed_scene_ids", []):
            cmd += ["--failed-scene", bad_scene]

        rec_proc = subprocess.run(
            cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=True
        )
        return rec_proc.stdout.strip()

    phase("Assemble & Multimodal QA")
    outcomes = await pipeline(completed_jobs, assemble_and_qa)
    print("Finalized jobs:", outcomes)
