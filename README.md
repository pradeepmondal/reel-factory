# Shorts Factory (`video_gen_agent`)

A **\$0-extra-cost** end-to-end vertical Shorts (`1080×1920`, 9:16) generation pipeline built around:
- **Google AI Pro Antigravity quota** for multi-agent scripting, research, orchestration (`run_workflow`), and multimodal QA
- **Local SQLite + FastAPI Web Dashboard** (`http://127.0.0.1:8765`) for topic approvals and 9:16 Short previews (zero Google Drive / Google Sheets needed)
- **Private Hugging Face Dataset (100 GB free)** scoped with a single Fine-Grained Token as the isolated async render queue
- **Google Colab Pro (~200 bundled Compute Units/mo)** running **LTX-2.3 FP8 + ACE-Step 1.5** on L4 (with switchers for **Wan 2.2 5B** and **MiniMax-H3 INT8** on A100) and auto-disconnecting when idle
- **Local MacBook Air M1 (8GB)** post-production: **Kokoro-82M** (offline default) + **Edge-TTS** fallback, `faster-whisper` word-level animated `.ass` captions, and **FFmpeg** assembly

## Quick Start

1. **Install dependencies (Python 3.12 via `uv`):**
   ```bash
   uv sync --python 3.12 --extra dev
   ```
2. **Configure Hugging Face Private Dataset Queue (100 GB free):**
   - Create a private dataset repo on Hugging Face (e.g. `your-username/shorts-factory-queue`).
   - Create a **Fine-Grained Access Token** scoped *strictly* to that single repo with write permission.
   - Copy `.env.example` to `.env` and set `HF_TOKEN` and `HF_DATASET_REPO`.
3. **Launch the Local Web Dashboard:**
   ```bash
   uv run shorts-agent dashboard
   ```
   Open `http://127.0.0.1:8765` to review daily researched topics (`PROPOSED`), click **Approve**, create on-demand Shorts, and preview rendered `.mp4` videos.
4. **Run the Colab GPU Batch Worker:**
   - Upload `colab/render_worker.ipynb` to Google Colab, select an **L4** (default) or **A100** runtime, add `HF_TOKEN` and `HF_DATASET_REPO` to Colab Secrets, and click **Run All**.
   - The notebook pulls all `pending/` jobs, renders songs (**ACE-Step 1.5**) and clips (**LTX-2.3 FP8** / **Wan 2.2** / **MiniMax-H3**), uploads `completed/` back to Hugging Face in single atomic commits, and calls `runtime.unassign()` automatically when finished.
5. **Reclaim Hugging Face Git History Space Periodically:**
   ```bash
   uv run shorts-agent prune-remote
   ```

## CLI Commands

```bash
uv run shorts-agent propose --topic "Why neutron stars spin 700 times per second" --template narrated
uv run shorts-agent list
uv run shorts-agent approve <job_id>
uv run shorts-agent tts <job_id>
uv run shorts-agent push <job_id>
uv run shorts-agent pull
uv run shorts-agent captions <job_id>
uv run shorts-agent assemble <job_id>
uv run shorts-agent dashboard
uv run shorts-agent prune-remote
uv run shorts-agent upload-youtube <job_id>   # Optional: uv sync --extra youtube
```

## Optional: YouTube Shorts Private Draft Uploader

Install optional Google API client dependencies (`uv sync --extra youtube`), create a free Desktop OAuth `client_secrets.json` in Google Cloud Console (no Cloud billing needed; 10,000 free API units/day), and run `uv run shorts-agent upload-youtube <job_id>`.

## License

This project is licensed under the [MIT License](LICENSE).
