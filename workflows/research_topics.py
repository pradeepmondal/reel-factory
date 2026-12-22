"""Antigravity run_workflow script: Daily Shorts topic research with human approval gate."""

import json
from pathlib import Path
import subprocess
import yaml

REPO_ROOT = Path(WORKSPACES[0]) if WORKSPACES else Path.cwd()
cfg_path = REPO_ROOT / "config.yaml"
if not cfg_path.exists():
    cfg_path = REPO_ROOT / "config.example.yaml"
cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

niches = cfg.get("research", {}).get("niches", ["AI and future technology"])
idea_count = int(cfg.get("research", {}).get("daily_idea_count", 3))
default_template = cfg.get("research", {}).get("default_template", "narrated")

phase("Fetch Existing Topics")
existing_proc = subprocess.run(
    ["uv", "run", "shorts-agent", "list", "--json-out"],
    cwd=str(REPO_ROOT),
    capture_output=True,
    text=True,
    check=True,
)
existing_jobs = json.loads(existing_proc.stdout or "[]")
existing_topics = [j["topic"] for j in existing_jobs]
log(f"Loaded {len(existing_topics)} existing topic(s) for deduplication.")

phase("Parallel Niche Research")
IDEA_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "topic": {"type": "string"},
            "niche": {"type": "string"},
            "template": {"type": "string", "enum": ["narrated", "music_video"]},
            "hook": {"type": "string"},
            "why_viral": {"type": "string"},
        },
        "required": ["topic", "niche", "template", "hook", "why_viral"],
    },
}

niche_batches = await parallel(
    niches,
    lambda niche: agent(
        f"""Search the web for timely, visually compelling, viral vertical Short ideas in the niche: "{niche}".
Return 2 distinct ideas optimized for 30-45 second vertical 9:16 Shorts.
Avoid any overlap with these existing topics: {json.dumps(existing_topics[-30:])}.
Pick template="music_video" if the concept shines as an AI vocal music video, otherwise "narrated".""",
        schema=IDEA_SCHEMA,
        role=f"Researcher ({niche[:20]})",
        model="flash",
    ),
)

all_candidates = [item for batch in niche_batches for item in batch]
log(f"Collected {len(all_candidates)} candidate ideas across {len(niches)} niche(s).")

phase("Curate Top Proposals")
top_ideas = await agent(
    f"""Select the top {idea_count} strongest, most distinct Short ideas from these candidates:
{json.dumps(all_candidates, indent=2)}
Ensure variety across templates where appropriate (default: {default_template}) and crisp 2-second opening hooks.""",
    schema=IDEA_SCHEMA,
    role="Editorial Curator",
    model="flash",
)

phase("Store PROPOSED Ideas (Awaiting User Approval)")
created = []
for idea in top_ideas[:idea_count]:
    proc = subprocess.run(
        [
            "uv",
            "run",
            "shorts-agent",
            "propose",
            "--topic",
            idea["topic"],
            "--template",
            idea["template"],
            "--niche",
            idea["niche"],
            "--hook",
            idea["hook"],
            "--source",
            "research_agent",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0:
        line = proc.stdout.strip()
        created.append(line)
        log("PROPOSED:", line)
    else:
        log("SKIPPED:", proc.stderr.strip())

print(
    f"Proposed {len(created)} new Short idea(s) for review in the local dashboard "
    f"(http://127.0.0.1:8765): {created}"
)
