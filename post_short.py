#!/usr/bin/env python3
"""Headless YouTube Data API v3 Shorts uploader.

Reads `YOUTUBE_CLIENT_ID`, `YOUTUBE_CLIENT_SECRET`, and `YOUTUBE_REFRESH_TOKEN`
from environment variables (e.g. GitHub Secrets), silently refreshes an OAuth
access token, and uploads `output/final_short.mp4` using `output/metadata.json`.

Defaults to privacyStatus="private" so you can review the first episodes safely.
Override with env var YOUTUBE_PRIVACY_STATUS ("private", "unlisted", or "public").
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
VIDEO_PATH = OUTPUT_DIR / "final_short.mp4"
METADATA_PATH = OUTPUT_DIR / "metadata.json"

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
TOKEN_URI = "https://oauth2.googleapis.com/token"
ALLOWED_PRIVACY = {"private", "unlisted", "public"}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("post_short")


def get_required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise EnvironmentError(
            f"Missing required environment variable '{name}'. "
            "Run get_youtube_token.py locally and add the printed values to GitHub Secrets."
        )
    return value


def build_youtube_client():
    client_id = get_required_env("YOUTUBE_CLIENT_ID")
    client_secret = get_required_env("YOUTUBE_CLIENT_SECRET")
    refresh_token = get_required_env("YOUTUBE_REFRESH_TOKEN")

    creds = Credentials(
        token=None,
        refresh_token=refresh_token,
        token_uri=TOKEN_URI,
        client_id=client_id,
        client_secret=client_secret,
        scopes=SCOPES,
    )
    log.info("Refreshing YouTube OAuth access token...")
    creds.refresh(Request())
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def load_metadata() -> dict:
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_PATH}. Run make_kdrama.py first."
        )
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def upload_short() -> str:
    if not VIDEO_PATH.exists():
        raise FileNotFoundError(
            f"Video file not found: {VIDEO_PATH}. Run make_kdrama.py first."
        )

    meta = load_metadata()

    title = str(meta.get("title", "Daily K-Drama Episode")).strip()
    if "#shorts" not in title.lower():
        title = f"{title[:92].rstrip()} #Shorts"
    title = title[:100]

    description = str(meta.get("description", "")).strip()
    if "#shorts" not in description.lower():
        description = f"{description}\n\n#Shorts #KDrama".strip()

    tags = [str(t).strip() for t in meta.get("tags", []) if str(t).strip()][:15]

    privacy = os.getenv("YOUTUBE_PRIVACY_STATUS", "private").strip().lower()
    if privacy not in ALLOWED_PRIVACY:
        log.warning("Invalid YOUTUBE_PRIVACY_STATUS '%s'; defaulting to 'private'.", privacy)
        privacy = "private"

    body = {
        "snippet": {
            "title": title,
            "description": description[:5000],
            "tags": tags,
            "categoryId": "24",  # Entertainment
            "defaultLanguage": "en",
            "defaultAudioLanguage": "en",
        },
        "status": {
            "privacyStatus": privacy,
            "selfDeclaredMadeForKids": False,
        },
    }

    youtube = build_youtube_client()
    media = MediaFileUpload(
        str(VIDEO_PATH),
        mimetype="video/mp4",
        chunksize=5 * 1024 * 1024,
        resumable=True,
    )

    log.info("Uploading '%s' (%s) to YouTube Shorts...", title, privacy)
    request = youtube.videos().insert(
        part="snippet,status",
        body=body,
        media_body=media,
    )

    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            log.info("Upload progress: %.1f%%", status.progress() * 100.0)

    video_id = response.get("id", "")
    url = f"https://www.youtube.com/shorts/{video_id}" if video_id else "(unknown)"
    log.info("Upload complete! Video ID: %s | URL: %s | Privacy: %s", video_id, url, privacy)
    return video_id


def main() -> int:
    try:
        upload_short()
        return 0
    except HttpError as exc:
        log.error("YouTube API error (%s): %s", exc.resp.status, exc.content.decode("utf-8", "replace"))
        return 1
    except Exception as exc:
        log.exception("Upload failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
