#!/usr/bin/env python3
"""One-time local OAuth helper to generate a YouTube Refresh Token.

Prerequisites:
1. Download your OAuth 2.0 Desktop App credentials from Google Cloud Console
   and save them as `client_secrets.json` in the project root.
2. Enable the "YouTube Data API v3" in that same Google Cloud project.
3. Run:
       python get_youtube_token.py
4. Complete the consent screen in your browser. Copy the 3 printed values
   into your GitHub repository Secrets.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from google_auth_oauthlib.flow import InstalledAppFlow

BASE_DIR = Path(__file__).resolve().parent
CLIENT_SECRETS_FILE = BASE_DIR / "client_secrets.json"
SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


def resolve_client_secrets_file() -> Path | None:
    if len(sys.argv) > 1:
        candidate = Path(sys.argv[1]).expanduser().resolve()
        return candidate if candidate.exists() else None
    if CLIENT_SECRETS_FILE.exists():
        return CLIENT_SECRETS_FILE
    matches = sorted(BASE_DIR.glob("client_secret_*.json"))
    if matches:
        return matches[0]
    return None


def main() -> int:
    secrets_path = resolve_client_secrets_file()
    if secrets_path is None:
        print(
            f"[ERROR] Could not find '{CLIENT_SECRETS_FILE}' or any 'client_secret_*.json' file.\n"
            "Download your OAuth 2.0 Desktop client JSON from Google Cloud Console and either:\n"
            "  - save it as 'client_secrets.json' in this folder, OR\n"
            "  - pass its path: python get_youtube_token.py /path/to/client_secret_xxx.json",
            file=sys.stderr,
        )
        return 1

    print(f"Using OAuth client file: {secrets_path.name}")
    flow = InstalledAppFlow.from_client_secrets_file(str(secrets_path), SCOPES)
    # access_type='offline' and prompt='consent' ensure Google always returns a refresh_token.
    creds = flow.run_local_server(
        port=0,
        access_type="offline",
        prompt="consent",
    )

    raw_cfg = json.loads(secrets_path.read_text(encoding="utf-8"))
    client_info = raw_cfg.get("installed") or raw_cfg.get("web") or {}

    client_id = creds.client_id or client_info.get("client_id", "")
    client_secret = creds.client_secret or client_info.get("client_secret", "")
    refresh_token = creds.refresh_token or ""

    if not refresh_token:
        print(
            "[ERROR] Google did not return a refresh token.\n"
            "Go to https://myaccount.google.com/permissions, revoke access for this app, "
            "and re-run this script.",
            file=sys.stderr,
        )
        return 1

    print("\n" + "=" * 72)
    print("SUCCESS! Add these 3 secrets in GitHub:")
    print("Repo Settings -> Secrets and variables -> Actions -> New repository secret")
    print("=" * 72)
    print(f"\nYOUTUBE_CLIENT_ID=\n{client_id}\n")
    print(f"YOUTUBE_CLIENT_SECRET=\n{client_secret}\n")
    print(f"YOUTUBE_REFRESH_TOKEN=\n{refresh_token}\n")
    print("=" * 72)
    print("Security reminder: NEVER commit client_secrets.json or these tokens to Git.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
