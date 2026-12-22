---
name: shorts-factory
description: >-
  Operate the $0 end-to-end Shorts Factory multi-agent pipeline (researching
  topics, scripting narrated or music-video Shorts, generating local M1 TTS,
  pushing/pulling jobs via the private Hugging Face dataset queue, assembling
  with FFmpeg, and running multimodal QA).
---

# Shorts Factory Skill

Use this skill whenever the user asks to research Shorts ideas, approve topics,
create a vertical Short (narrated or AI music video), sync with the private
Hugging Face Colab queue, assemble completed clips, or inspect finished Shorts.

## Golden Rules
1. **Zero Paid APIs / Zero GCP Credits:** Never call paid external video/music APIs or `GEMINI_API_KEY`. All agent reasoning runs on Antigravity's Google AI Pro quota; GPU rendering runs on Google Colab via the private Hugging Face dataset queue.
2. **Human Approval Gate:** The daily Research Automation must ALWAYS insert new topics with status `PROPOSED`. Never push a `PROPOSED` job to Colab until the user explicitly approves it (`APPROVED`) via the local Web Dashboard (`http://127.0.0.1:8765`), CLI, or chat.
3. **Single Source of Truth:** Always interact with the job database and local media pipeline via `uv run shorts-agent ...`.

## Available Multi-Agent Workflows (`run_workflow`)

Run these scripts via the `run_workflow` tool with `ScriptPath`:

1. **Daily Topic Research (`workflows/research_topics.py`):**
   - Searches current trends in configured niches, deduplicates against `data/shorts.db`, and inserts top 3 topics as `PROPOSED`.
2. **Pre-Production & GPU Dispatch (`workflows/prepare_short.py`):**
   - Takes `Args={"job_id": "<id>"}` (or processes all `APPROVED` jobs).
   - Scripts scenes + music prompt, generates local M1 narration (`shorts-agent tts`), optionally generates 9:16 keyframes, and pushes to the private Hugging Face dataset `pending/` queue (`shorts-agent push`).
3. **Pull, Assemble & Multimodal QA (`workflows/finalize_short.py`):**
   - Pulls finished renders from Hugging Face `completed/` (`shorts-agent pull`), generates animated captions (`shorts-agent captions`), runs FFmpeg assembly (`shorts-agent assemble`), inspects `final_short.mp4` and `qa_contact_sheet.jpg`, and either re-queues failed scenes or marks `READY_FOR_REVIEW`.

## CLI Quick Reference

```bash
uv run shorts-agent list
uv run shorts-agent propose --topic "..." --template narrated
uv run shorts-agent approve <job_id>
uv run shorts-agent tts <job_id>
uv run shorts-agent push <job_id>
uv run shorts-agent pull
uv run shorts-agent captions <job_id>
uv run shorts-agent assemble <job_id>
uv run shorts-agent record-qa <job_id> --passed --notes "Clean framing and sync"
uv run shorts-agent prune-remote
uv run shorts-agent dashboard
```
