"""Optional YouTube Shorts draft uploader using the free YouTube Data API v3 quota."""

from __future__ import annotations

from pathlib import Path

from shorts_agent.config import AppConfig
from shorts_agent.models import RenderJob


YOUTUBE_UPLOAD_SCOPE = ["https://www.googleapis.com/auth/youtube.upload"]


def upload_short_draft(cfg: AppConfig, job: RenderJob) -> str:
    """
    Upload a rendered Short as a PRIVATE/UNLISTED YouTube draft.

    Requires optional dependencies (`uv sync --extra youtube`) and a free Desktop OAuth
    `client_secrets.json` (no Google Cloud billing needed; 10,000 free units/day).
    """
    if not job.output_video_path or not Path(job.output_video_path).exists():
        raise FileNotFoundError(
            f"Final video not found for job {job.job_id}: {job.output_video_path}"
        )

    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build
        from googleapiclient.http import MediaFileUpload
    except ImportError as exc:
        raise RuntimeError(
            "YouTube uploader dependencies are not installed. Run: uv sync --extra youtube"
        ) from exc

    secrets_path = cfg.resolve_path(cfg.youtube.client_secrets_path)
    token_path = cfg.resolve_path(cfg.youtube.token_path)
    if not secrets_path.exists():
        raise FileNotFoundError(
            f"Missing YouTube OAuth file: {secrets_path}. "
            "Create a free Desktop OAuth client in Google Cloud Console (no billing required)."
        )

    creds: Credentials | None = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), YOUTUBE_UPLOAD_SCOPE)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                str(secrets_path), YOUTUBE_UPLOAD_SCOPE
            )
            creds = flow.run_local_server(port=0)
        token_path.write_text(creds.to_json(), encoding="utf-8")

    youtube = build("youtube", "v3", credentials=creds)

    tags = [h.lstrip("#") for h in job.hashtags if h.strip()]
    if "shorts" not in [t.lower() for t in tags]:
        tags.append("Shorts")

    title = (job.title or job.topic)[:95]
    if "#shorts" not in title.lower():
        title = f"{title} #Shorts"[:100]

    body = {
        "snippet": {
            "title": title,
            "description": job.description or job.topic,
            "tags": tags,
            "categoryId": cfg.youtube.category_id,
        },
        "status": {
            "privacyStatus": cfg.youtube.privacy_status,
            "selfDeclaredMadeForKids": False,
        },
    }

    media = MediaFileUpload(
        str(job.output_video_path),
        mimetype="video/mp4",
        chunksize=-1,
        resumable=True,
    )
    request = youtube.videos().insert(
        part="snippet,status",
        body=body,
        media_body=media,
    )
    response = None
    while response is None:
        _, response = request.next_chunk()

    video_id = str(response["id"])
    return video_id
