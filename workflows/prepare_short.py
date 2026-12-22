"""Antigravity run_workflow script: Pre-production scripting, TTS, keyframes & HF queue push."""

import json
from pathlib import Path
import subprocess

REPO_ROOT = Path(WORKSPACES[0]) if WORKSPACES else Path.cwd()
target_job_id = args.get("job_id") if isinstance(args, dict) else None
generate_keyframes = bool(args.get("use_keyframes", True)) if isinstance(args, dict) else True

phase("Load Approved Jobs")
if target_job_id:
    proc = subprocess.run(
        ["uv", "run", "shorts-agent", "show", target_job_id],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    approved_jobs = [json.loads(proc.stdout)]
else:
    proc = subprocess.run(
        ["uv", "run", "shorts-agent", "list", "--status", "APPROVED", "--json-out"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    approved_jobs = json.loads(proc.stdout or "[]")

if not approved_jobs:
    log("No APPROVED jobs ready for pre-production.")
    print("No APPROVED jobs found. Approve a PROPOSED topic in the dashboard first.")
else:
    SCRIPT_SCHEMA = {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "description": {"type": "string"},
            "hashtags": {"type": "array", "items": {"type": "string"}},
            "hook": {"type": "string"},
            "full_script": {"type": "string"},
            "music": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["instrumental", "vocal_song"]},
                    "style_prompt": {"type": "string"},
                    "lyrics": {"type": "string"},
                    "duration_sec": {"type": "number"},
                    "bpm": {"type": "integer"},
                },
                "required": ["mode", "style_prompt", "lyrics", "duration_sec", "bpm"],
            },
            "scenes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "scene_id": {"type": "string"},
                        "duration_sec": {"type": "number"},
                        "visual_prompt": {"type": "string"},
                        "camera_motion": {"type": "string"},
                        "narration_segment": {"type": "string"},
                        "audio_reactive": {"type": "boolean"},
                    },
                    "required": [
                        "scene_id",
                        "duration_sec",
                        "visual_prompt",
                        "camera_motion",
                        "narration_segment",
                        "audio_reactive",
                    ],
                },
            },
        },
        "required": ["title", "description", "hashtags", "hook", "full_script", "music", "scenes"],
    }

    async def prepare_one(job: dict) -> str:
        jid = job["job_id"]
        tpl = job["template"]
        log(f"Scripting {jid} ({tpl}): {job['topic']}")

        script_data = await agent(
            f"""Create a complete 30-40 second vertical 9:16 Short production script for:
Topic: {job['topic']}
Template: {tpl}
Opening hook hint: {job.get('hook', '')}

Requirements:
- Produce 5 distinct scenes (`scene_01` through `scene_05`), each 5-8 seconds, with vivid visual prompts suited for vertical 9:16 AI video generation (avoid on-screen text inside visual prompts).
- If template == "narrated": write punchy spoken narration_segment lines per scene (approx 12-18 words per scene), set music.mode = "instrumental", music.lyrics = "".
- If template == "music_video": write rhythmic song lyrics (verse + chorus) in music.lyrics, set music.mode = "vocal_song", set audio_reactive = true on scenes, and leave narration_segment = "".
- Provide SEO title (<=85 chars), concise description, and 5 hashtags.""",
            schema=SCRIPT_SCHEMA,
            role=f"Scriptwriter ({jid})",
            model="inherit",
        )

        job.update(
            {
                "title": script_data["title"],
                "description": script_data["description"],
                "hashtags": script_data["hashtags"],
                "hook": script_data["hook"],
                "full_script": script_data["full_script"],
                "music": script_data["music"],
                "scenes": [
                    {**s, "needs_rerender": True} for s in script_data["scenes"]
                ],
                "status": "PRE_PROD",
            }
        )

        job_dir = REPO_ROOT / "data" / "jobs" / jid
        job_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = job_dir / "job.json"
        manifest_path.write_text(json.dumps(job, indent=2), encoding="utf-8")

        subprocess.run(
            ["uv", "run", "shorts-agent", "save-job", str(manifest_path)],
            cwd=str(REPO_ROOT),
            check=True,
        )

        if tpl == "narrated":
            log(f"Generating local M1 TTS narration for {jid}...")
            subprocess.run(
                ["uv", "run", "shorts-agent", "tts", jid],
                cwd=str(REPO_ROOT),
                check=True,
            )

        if generate_keyframes and job.get("worker", {}).get("use_keyframes", True):
            kf_dir = job_dir / "keyframes"
            kf_dir.mkdir(parents=True, exist_ok=True)
            log(f"Generating consistent 9:16 keyframes for {jid} (optional)...")
            # Delegate keyframe image generation cleanly to Antigravity's built-in image-generator
            await agent(
                f"""Generate a cohesive vertical 9:16 keyframe image for scene_01 of Short "{job['title']}".
Prompt: {job['scenes'][0]['visual_prompt']}.
Save or copy the generated PNG to {kf_dir / 'scene_01.png'} and confirm the path.""",
                schema={"type": "string"},
                role=f"Keyframe Artist ({jid})",
                type_name="self",
                model="flash",
            )

        log(f"Pushing {jid} to Hugging Face private dataset pending/ queue...")
        push_proc = subprocess.run(
            ["uv", "run", "shorts-agent", "push", jid],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        return push_proc.stdout.strip()

    phase("Pre-Production & Queue Dispatch")
    results = await pipeline(approved_jobs, prepare_one)
    print("Dispatched jobs to GPU queue:", results)
