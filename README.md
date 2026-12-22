# K-Drama YouTube Shorts Autopilot

A **100% cloud-based, automated pipeline** that writes, illustrates, animates, voices, subtitles, renders, and uploads a **45-second vertical (9:16) K-drama YouTube Short** every day using GitHub Actions.

No local GPU or PC required — everything runs on GitHub's free `ubuntu-latest` runner using free-tier cloud APIs.

---

## Project Structure

```text
.
├── .github/workflows/kdrama_autopilot.yml   # Daily cron + manual GitHub Actions workflow
├── assets/                                  # Optional: drop bgm.mp3 here (mixed at 12% volume)
├── output/                                  # Generated final_short.mp4, metadata.json, subtitles.srt
├── make_kdrama.py                           # Main cloud generator script
├── post_short.py                            # Headless YouTube Data API v3 uploader
├── get_youtube_token.py                     # One-time local OAuth refresh-token helper
├── requirements.txt                         # Python dependencies
└── README.md                                # Setup guide
```

---

## How the Pipeline Works

1. **Script & Character Visual Anchors (`make_kdrama.py`)**: Calls Gemini (`gemini-2.5-flash` via `google-genai`) with structured JSON output to produce a 6-scene K-drama micro-story with a 3-second hook, cliffhanger ending, and two fixed visual anchors (`female_lead`, `male_lead`) prepended to every scene prompt.
2. **Scene Images**: Generates all 6 vertical scenes via **Cloudflare Workers AI** (`@cf/black-forest-labs/flux-1-schnell`) and automatically falls back to **Pollinations.ai** if Cloudflare fails or hits a limit.
3. **Motion**: Animates the **2 most dramatic scenes** (`animate_with_ai: true`) using **fal.ai** (`fal-ai/ltx-video/image-to-video`), and applies smooth jitter-free **FFmpeg Ken Burns zoom-in** to the remaining 4 scenes (also acts as automatic fallback if `FAL_KEY` is missing or out of credits).
4. **Multi-Character Voiceover & Subtitles**: Uses free **`edge-tts`** neural voices (`en-US-AvaNeural`, `en-US-AndrewNeural`, `en-US-BrianNeural`) and saves synced per-scene `.srt` files plus `output/subtitles.srt`.
5. **Cloud Video Assembly**: Stitches all 6 scenes into `1080x1920` (9:16, 30 fps), burns centered K-drama subtitles (soft-yellow dialogue / italic white narrator with dark outline & drop shadow, positioned inside the YouTube Shorts safe zone), and mixes `assets/bgm.mp3` at **12% volume** (or generates a soft ambient chord pad if no MP3 is present).
6. **Upload (`post_short.py`)**: Silently refreshes your OAuth access token and uploads `output/final_short.mp4` as a YouTube Short with default privacy set to **`private`** so you can review episodes before publishing.

---

## Step-by-Step Setup

### 1. Get Your Free API Keys

| Secret Name | Where to Get It | Notes |
| --- | --- | --- |
| `GEMINI_API_KEY` | [Google AI Studio](https://aistudio.google.com/apikey) | Free tier supports `gemini-2.5-flash`. |
| `CLOUDFLARE_ACCOUNT_ID` | [Cloudflare Dashboard](https://dash.cloudflare.com/) | Right sidebar of Workers & Pages / Account Home. |
| `CLOUDFLARE_API_TOKEN` | Cloudflare → *My Profile → API Tokens → Create Token* | Use **Workers AI** template (Read/Edit permission). Free tier includes daily Neurons allowance. |
| `FAL_KEY` | [fal.ai Dashboard](https://fal.ai/dashboard/keys) | Free starter credits cover `ltx-video` clips (pipeline gracefully falls back to Ken Burns zoom when credits run out). |

> **Optional Custom Music:** Place any royalty-free track at `assets/bgm.mp3` in your repo. If omitted, `make_kdrama.py` synthesizes a gentle ambient K-drama pad automatically.

---

### 2. Generate Your YouTube OAuth Secrets (One-Time)

1. Go to [Google Cloud Console](https://console.cloud.google.com/) and create a project.
2. Under **APIs & Services → Library**, enable **YouTube Data API v3**.
3. Under **APIs & Services → OAuth consent screen**:
   - Choose **External**.
   - Fill in App Name & email.
   - Add your Google/YouTube account email under **Test users** (keep app in Testing mode or publish it).
   - > **Tip:** In *Testing* mode, Google OAuth refresh tokens expire after **7 days**. Publish the consent screen (or switch to Production) so your refresh token stays valid long-term for daily automation.
4. Under **APIs & Services → Credentials → Create Credentials → OAuth client ID**:
   - Application type: **Desktop app**.
   - Download the JSON file and save it locally as **`client_secrets.json`** in this project folder.
5. Install dependencies and run the helper script **once** on your computer:
   ```bash
   pip install -r requirements.txt
   python get_youtube_token.py
   ```
6. Complete the browser sign-in flow and copy the 3 printed values:
   - `YOUTUBE_CLIENT_ID`
   - `YOUTUBE_CLIENT_SECRET`
   - `YOUTUBE_REFRESH_TOKEN`

> **Security:** Never commit `client_secrets.json` or any tokens to GitHub.

---

### 3. Add GitHub Secrets

In your GitHub repository:

**Settings → Secrets and variables → Actions → New repository secret**

Add all **7 secrets**:
1. `GEMINI_API_KEY`
2. `CLOUDFLARE_ACCOUNT_ID`
3. `CLOUDFLARE_API_TOKEN`
4. `FAL_KEY`
5. `YOUTUBE_CLIENT_ID`
6. `YOUTUBE_CLIENT_SECRET`
7. `YOUTUBE_REFRESH_TOKEN`

---

### 4. Test Manually Before Going Live

1. Open the **Actions** tab in your GitHub repository.
2. Select **K-Drama Shorts Autopilot**.
3. Click **Run workflow** (leave `privacy_status` as `private`).
4. After it finishes:
   - Download `kdrama-short-<run>` from the workflow run's **Artifacts** section to inspect `final_short.mp4`, `metadata.json`, and `subtitles.srt`.
   - Check **YouTube Studio → Content → Shorts** to confirm your private upload appeared cleanly.
5. Once you're happy with the results, update `default: "private"` (or pass `public`/`unlisted` on manual runs) in `.github/workflows/kdrama_autopilot.yml` and adjust the `cron` schedule to match your target audience timezone.

---

## Local Run (Optional)

```bash
export GEMINI_API_KEY="..."
export CLOUDFLARE_ACCOUNT_ID="..."
export CLOUDFLARE_API_TOKEN="..."
export FAL_KEY="..."
python make_kdrama.py

# Upload to YouTube (optional)
export YOUTUBE_CLIENT_ID="..."
export YOUTUBE_CLIENT_SECRET="..."
export YOUTUBE_REFRESH_TOKEN="..."
python post_short.py
```

---

## Troubleshooting

- **Cloudflare returns HTTP 401/403**: Ensure the API token has **Workers AI** permission for the account matching `CLOUDFLARE_ACCOUNT_ID`. The script automatically falls back to Pollinations.ai if Cloudflare fails.
- **fal.ai skipped or out of credits**: The script logs a warning and smoothly applies FFmpeg Ken Burns zoompan instead of failing the run.
- **YouTube `invalid_grant` error**: Your refresh token expired (common if the OAuth consent screen is still in 7-day *Testing* mode) or was revoked. Re-run `python get_youtube_token.py` and update `YOUTUBE_REFRESH_TOKEN`.
- **Subtitles appear slightly low/high**: Adjust `MarginV` (currently `260` px from bottom on `1080x1920`) inside `write_ass_from_cues()` in `make_kdrama.py`.
