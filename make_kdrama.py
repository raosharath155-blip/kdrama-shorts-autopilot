#!/usr/bin/env python3
"""Cloud-based automated K-drama YouTube Short generator (9:16, ~45 seconds).

Pipeline stages:
1. Script & visual anchor generation via Gemini API (`google-genai`).
2. Scene image generation via Cloudflare Workers AI (`flux-1-schnell`)
   with automatic fallback to Pollinations.ai.
3. Video clip generation:
   - Dramatic scenes (`animate_with_ai=True`, capped at 2) via fal.ai (`fal-ai/ltx-video/image-to-video`).
   - Remaining scenes via smooth FFmpeg Ken Burns `zoompan`.
4. Multi-character neural voiceover & synced `.srt` subtitles via `edge-tts`.
5. Final vertical 1080x1920 30fps video assembly, burned K-drama subtitles,
   and BGM mixing (or synthesized ambient pad fallback) via FFmpeg.

Outputs:
- output/final_short.mp4
- output/metadata.json
- output/subtitles.srt
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import textwrap
import time
from io import BytesIO
from pathlib import Path
from typing import List, Literal, Optional
from urllib.parse import quote

import edge_tts
import requests
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------

WIDTH = 1080
HEIGHT = 1920
FPS = 30
TARGET_SCENE_COUNT = 6
MAX_AI_ANIMATED_SCENES = 2
SCENE_TAIL_PAD_SECONDS = 0.35
MIN_SCENE_DURATION_SECONDS = 4.5
BGM_VOLUME = 0.12

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
CLOUDFLARE_FLUX_MODEL = "@cf/black-forest-labs/flux-1-schnell"
FAL_LTX_MODEL = "fal-ai/ltx-video/image-to-video"

VOICE_MAP = {
    "female_lead": "en-US-AvaNeural",
    "male_lead": "en-US-AndrewNeural",
    "narrator": "en-US-BrianNeural",
}

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
OUTPUT_DIR = BASE_DIR / "output"
WORK_DIR = OUTPUT_DIR / "_work"
BGM_PATH = ASSETS_DIR / "bgm.mp3"
FINAL_VIDEO_PATH = OUTPUT_DIR / "final_short.mp4"
METADATA_PATH = OUTPUT_DIR / "metadata.json"
COMBINED_SRT_PATH = OUTPUT_DIR / "subtitles.srt"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("kdrama")


# ---------------------------------------------------------------------------
# Structured Output Schema for Gemini
# ---------------------------------------------------------------------------

class CharacterAnchors(BaseModel):
    female_lead: str = Field(
        description=(
            "Detailed consistent visual description of the female lead: Korean woman age, "
            "hairstyle, facial features, exact outfit, colors, accessories."
        )
    )
    male_lead: str = Field(
        description=(
            "Detailed consistent visual description of the male lead: Korean man age, "
            "hairstyle, facial features, exact outfit, colors, accessories."
        )
    )


class Scene(BaseModel):
    scene_id: int = Field(description="Sequential scene number from 1 to 6.")
    speaker: Literal["female_lead", "male_lead", "narrator"] = Field(
        description="Who speaks the line in this scene."
    )
    dialogue: str = Field(
        description=(
            "Natural, emotional spoken English line (12-20 words, ~6-7.5 seconds when read aloud)."
        )
    )
    image_prompt: str = Field(
        description=(
            "Cinematic vertical 9:16 K-drama still shot description focusing on action, "
            "emotion, setting, camera angle, and lighting (do not repeat full character anchors)."
        )
    )
    motion_prompt: str = Field(
        description=(
            "Short chronological description of subtle camera and character motion for image-to-video."
        )
    )
    animate_with_ai: bool = Field(
        description=(
            "True for exactly the 2 most dramatic/emotional climax scenes; False for the other 4."
        )
    )


class KDramaScript(BaseModel):
    title: str = Field(
        description="Catchy YouTube Shorts title under 80 chars, emotional K-drama hook (without #Shorts)."
    )
    description: str = Field(
        description="Engaging 2-3 sentence description ending with a question for comments."
    )
    tags: List[str] = Field(
        description="6-10 relevant YouTube tags (no # prefix)."
    )
    character_anchors: CharacterAnchors
    scenes: List[Scene] = Field(
        min_length=TARGET_SCENE_COUNT,
        max_length=TARGET_SCENE_COUNT,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ensure_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise RuntimeError(
                f"Required binary '{tool}' not found on PATH. Install ffmpeg first."
            )


def run_cmd(cmd: List[str], *, cwd: Optional[Path] = None, desc: str = "command") -> subprocess.CompletedProcess:
    log.debug("Running %s: %s", desc, " ".join(cmd))
    result = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"{desc} failed (exit {result.returncode}):\n"
            f"CMD: {' '.join(cmd)}\n"
            f"STDERR: {result.stderr[-2000:]}"
        )
    return result


def get_media_duration(path: Path) -> float:
    result = run_cmd(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        desc=f"ffprobe duration ({path.name})",
    )
    raw = result.stdout.strip()
    if not raw:
        raise RuntimeError(f"Could not read duration for {path}")
    return float(raw)


def normalize_scene_flags(script: KDramaScript) -> KDramaScript:
    """Guarantee exactly MAX_AI_ANIMATED_SCENES scenes have animate_with_ai=True."""
    flagged = [s for s in script.scenes if s.animate_with_ai]
    if len(flagged) > MAX_AI_ANIMATED_SCENES:
        # Keep the first (hook/twist) and last (cliffhanger) flagged scenes if possible.
        keep_ids = {flagged[0].scene_id, flagged[-1].scene_id}
        for s in script.scenes:
            s.animate_with_ai = s.scene_id in keep_ids
    elif len(flagged) < MAX_AI_ANIMATED_SCENES:
        # Prioritize scene 1 (hook) and scene 6 (cliffhanger), then scene 5.
        preferred_order = [6, 1, 5, 4, 3, 2]
        by_id = {s.scene_id: s for s in script.scenes}
        for sid in preferred_order:
            if sum(1 for sc in script.scenes if sc.animate_with_ai) >= MAX_AI_ANIMATED_SCENES:
                break
            if sid in by_id:
                by_id[sid].animate_with_ai = True
    return script


def build_anchored_prompt(anchors: CharacterAnchors, scene: Scene, max_len: int = 1950) -> str:
    """Prepend both character visual anchors so faces and outfits stay consistent."""
    style_prefix = (
        "Cinematic South Korean drama still frame, photorealistic, vertical 9:16 portrait composition, "
        "shallow depth of field, soft film grain, moody Seoul lighting, emotional acting, no text, no subtitles, no watermark."
    )
    anchor_block = (
        f"Female Lead: {anchors.female_lead.strip()}. "
        f"Male Lead: {anchors.male_lead.strip()}."
    )
    scene_block = f"Scene: {scene.image_prompt.strip()}"
    prompt = f"{style_prefix} {anchor_block} {scene_block}"
    if len(prompt) > max_len:
        prompt = prompt[: max_len - 3].rstrip() + "..."
    return prompt


# ---------------------------------------------------------------------------
# Stage 1: Script Generation (Gemini API)
# ---------------------------------------------------------------------------

def generate_script() -> KDramaScript:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY is missing. Set it in your environment or GitHub Secrets."
        )

    client = genai.Client(api_key=api_key)

    system_instruction = (
        "You are an acclaimed Korean drama screenwriter crafting addictive 45-second vertical "
        "micro-dramas for YouTube Shorts. Every story must feel like a high-budget Seoul K-drama "
        "(rain-soaked streets, luxury penthouses, neon cafes, hospitals, rooftop confessions, hidden identities, "
        "betrayal, or second-chance romance). "
        "Always write a sharp 3-second hook in Scene 1 and an unforgettable cliffhanger in Scene 6."
    )

    themes = [
        "arranged marriage contract where he secretly protected her for 7 years",
        "ex-lovers reuniting during a sudden Seoul thunderstorm at a subway station",
        "quiet bookstore clerk who turns out to be the missing chaebol heir",
        "memory-loss confession at a hospital rooftop before midnight",
        "undercover bodyguard realizing the person he was hired to watch is his first love",
        "anonymous midnight letter left on a cafe table revealing a family secret",
        "fake dating at a corporate gala when the ex walks in with a ring",
    ]
    # Rotate theme daily using UTC day-of-year so consecutive runs stay fresh.
    seed_theme = themes[time.gmtime().tm_yday % len(themes)]

    prompt = f"""Write an original, emotionally gripping 45-second K-drama micro-story inspired by: "{seed_theme}".

Strict structural rules:
1. Define two ultra-consistent **character_anchors** (`female_lead` and `male_lead`) specifying exact age, Korean facial vibe, hairstyle, and exact outfit/colors/coat so image generation keeps them visually identical across all 6 scenes.
2. Create **exactly 6 scenes** (~7.5 seconds each, total ~45 seconds):
   - Scene 1: Immediate 3-second emotional hook (high tension, visual intrigue).
   - Scenes 2-4: Rising stakes, longing, confrontation, or clue revealed.
   - Scene 5: Emotional turning point / shocking realization.
   - Scene 6: Heart-stopping cliffhanger ending that begs for Part 2.
3. Mix speakers naturally across `narrator`, `female_lead`, and `male_lead`.
4. Keep every `dialogue` line punchy, poetic, and natural to speak (12-19 words per scene).
5. Write `image_prompt` as a vivid vertical 9:16 frame description (action, expression, Seoul location, lighting, camera shot). Do NOT include captions or text in the image.
6. Write `motion_prompt` describing realistic slow camera movement and subtle character motion (e.g., blinking, tears falling, coat moving in wind, turning head).
7. Mark `animate_with_ai: true` on **exactly 2** scenes (the two most dramatic moments, such as the climax and cliffhanger) and `false` on the other 4.
"""

    log.info("Generating K-drama script with Gemini model '%s'...", DEFAULT_GEMINI_MODEL)
    response = client.models.generate_content(
        model=DEFAULT_GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=KDramaScript,
            temperature=0.95,
        ),
    )

    if getattr(response, "parsed", None) is not None and isinstance(response.parsed, KDramaScript):
        script = response.parsed
    else:
        raw_text = (response.text or "").strip()
        if not raw_text:
            raise RuntimeError("Gemini returned an empty response.")
        script = KDramaScript.model_validate_json(raw_text)

    script.scenes.sort(key=lambda s: s.scene_id)
    script = normalize_scene_flags(script)
    log.info("Script ready: '%s' (%d scenes)", script.title, len(script.scenes))
    return script


# ---------------------------------------------------------------------------
# Stage 2: Image Generation (Cloudflare Workers AI + Pollinations Fallback)
# ---------------------------------------------------------------------------

def save_vertical_png(raw_bytes: bytes, dest: Path) -> None:
    """Decode generated image bytes and center-crop/resize cleanly to 1080x1920 PNG."""
    with Image.open(BytesIO(raw_bytes)) as img:
        img = img.convert("RGB")
        src_w, src_h = img.size
        target_ratio = WIDTH / HEIGHT
        src_ratio = src_w / src_h

        if src_ratio > target_ratio:
            new_w = int(round(src_h * target_ratio))
            left = (src_w - new_w) // 2
            img = img.crop((left, 0, left + new_w, src_h))
        elif src_ratio < target_ratio:
            new_h = int(round(src_w / target_ratio))
            top = (src_h - new_h) // 2
            img = img.crop((0, top, src_w, top + new_h))

        img = img.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
        dest.parent.mkdir(parents=True, exist_ok=True)
        img.save(dest, format="PNG", optimize=True)


_LAST_POLLINATIONS_REQUEST_AT: float = 0.0
POLLINATIONS_MIN_INTERVAL_SECONDS = float(os.getenv("POLLINATIONS_MIN_INTERVAL", "46"))


def has_cloudflare_config() -> bool:
    return bool(
        os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
        and os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    )


def has_fal_config() -> bool:
    return bool(os.getenv("FAL_KEY", "").strip())


def generate_image_cloudflare(prompt: str, dest: Path) -> bool:
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    api_token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    if not account_id or not api_token:
        return False

    url = (
        f"https://api.cloudflare.com/client/v4/accounts/{account_id}"
        f"/ai/run/{CLOUDFLARE_FLUX_MODEL}"
    )
    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
    }
    # Cloudflare flux-1-schnell schema accepts `prompt` (max 2048 chars) and `steps` (1..8).
    payload = {
        "prompt": prompt[:2048],
        "steps": 4,
    }

    for attempt in range(1, 3):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=90)
            if resp.status_code != 200:
                log.warning(
                    "Cloudflare Workers AI HTTP %s (attempt %d): %s",
                    resp.status_code,
                    attempt,
                    resp.text[:300],
                )
                time.sleep(2 * attempt)
                continue

            content_type = resp.headers.get("Content-Type", "")
            if content_type.startswith("image/"):
                save_vertical_png(resp.content, dest)
                return True

            data = resp.json()
            image_b64 = (data.get("result") or {}).get("image")
            if not image_b64:
                log.warning("Cloudflare JSON missing result.image: %s", str(data)[:300])
                continue

            save_vertical_png(base64.b64decode(image_b64), dest)
            return True
        except Exception as exc:
            log.warning("Cloudflare error (attempt %d): %s", attempt, exc)
            time.sleep(2 * attempt)

    return False


def _pace_pollinations_request() -> None:
    """Respect Pollinations.ai classic keyless rate limit (~1 image / 45s per IP)."""
    global _LAST_POLLINATIONS_REQUEST_AT
    if _LAST_POLLINATIONS_REQUEST_AT <= 0:
        return
    elapsed = time.time() - _LAST_POLLINATIONS_REQUEST_AT
    remaining = POLLINATIONS_MIN_INTERVAL_SECONDS - elapsed
    if remaining > 0:
        log.info("Waiting %.0fs to respect Pollinations.ai keyless rate limit...", remaining)
        time.sleep(remaining)


def generate_image_pollinations(prompt: str, dest: Path, seed: int) -> None:
    """Free image generator via Pollinations.ai (works completely keyless)."""
    global _LAST_POLLINATIONS_REQUEST_AT
    compact_prompt = " ".join(prompt.split())[:750]
    encoded = quote(compact_prompt, safe="")
    pollinations_key = os.getenv("POLLINATIONS_API_KEY", "").strip()

    if pollinations_key:
        url = (
            f"https://gen.pollinations.ai/image/{encoded}"
            f"?width=768&height=1344&nologo=true&seed={seed}&model=flux"
        )
        headers = {"Authorization": f"Bearer {pollinations_key}"}
    else:
        url = (
            f"https://image.pollinations.ai/prompt/{encoded}"
            f"?width=768&height=1344&nologo=true&seed={seed}"
        )
        headers = {"User-Agent": "kdrama-autopilot/1.0"}

    last_err: Optional[Exception] = None
    for attempt in range(1, 6):
        try:
            if not pollinations_key:
                _pace_pollinations_request()
            _LAST_POLLINATIONS_REQUEST_AT = time.time()
            resp = requests.get(url, headers=headers, timeout=120)
            if resp.status_code == 429:
                retry_after = resp.headers.get("Retry-After", "").strip()
                try:
                    wait = max(15.0, min(90.0, float(retry_after)))
                except ValueError:
                    wait = min(65.0, 20.0 * attempt)
                log.warning("Pollinations rate-limited (429, attempt %d/5). Sleeping %.0fs...", attempt, wait)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            ctype = resp.headers.get("Content-Type", "")
            if not ctype.startswith("image/") and len(resp.content) < 5000:
                raise RuntimeError(f"Unexpected Pollinations response ({ctype})")
            save_vertical_png(resp.content, dest)
            return
        except Exception as exc:
            last_err = exc
            log.warning("Pollinations error (attempt %d/5): %s", attempt, exc)
            time.sleep(min(45, 8 * attempt))

    raise RuntimeError(f"Pollinations image generation failed after retries: {last_err}")


def generate_scene_image(scene: Scene, anchors: CharacterAnchors, dest: Path) -> str:
    full_prompt = build_anchored_prompt(anchors, scene)
    if has_cloudflare_config():
        log.info("Scene %d image -> generating via Cloudflare (%s)...", scene.scene_id, CLOUDFLARE_FLUX_MODEL)
        if generate_image_cloudflare(full_prompt, dest):
            log.info("Scene %d image saved via Cloudflare -> %s", scene.scene_id, dest.name)
            return "cloudflare"
        log.info("Scene %d image -> Cloudflare failed; falling back to Pollinations.ai...", scene.scene_id)
    else:
        log.info("Scene %d image -> generating via free keyless Pollinations.ai...", scene.scene_id)

    seed = int(time.time()) % 100000 + scene.scene_id * 97
    generate_image_pollinations(full_prompt, dest, seed=seed)
    log.info("Scene %d image saved via Pollinations -> %s", scene.scene_id, dest.name)
    return "pollinations"


# ---------------------------------------------------------------------------
# Stage 3: Video Clip Animation (fal.ai LTX Video + FFmpeg Ken Burns)
# ---------------------------------------------------------------------------

def image_to_data_uri_jpeg(img_path: Path, max_dim: int = 1024, quality: int = 88) -> str:
    """Resize PNG to a compact JPEG base64 data URI for fal.ai LTX Video."""
    with Image.open(img_path) as img:
        img = img.convert("RGB")
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        # Ensure dimensions are multiples of 32 for diffusion video models.
        w = max(32, (img.width // 32) * 32)
        h = max(32, (img.height // 32) * 32)
        if (w, h) != img.size:
            img = img.resize((w, h), Image.Resampling.LANCZOS)
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=quality)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def animate_with_fal(image_path: Path, motion_prompt: str, dest: Path) -> bool:
    fal_key = os.getenv("FAL_KEY", "").strip()
    if not fal_key:
        log.warning("FAL_KEY missing; falling back to FFmpeg Ken Burns zoom.")
        return False

    headers = {
        "Authorization": f"Key {fal_key}",
        "Content-Type": "application/json",
    }
    data_uri = image_to_data_uri_jpeg(image_path)
    payload = {
        "image_url": data_uri,
        "prompt": (
            f"Cinematic Korean drama shot, subtle natural motion, smooth camera movement. "
            f"{motion_prompt.strip()}"
        ),
        "negative_prompt": (
            "low quality, worst quality, deformed, distorted, disfigured, motion smear, "
            "motion artifacts, fused fingers, bad anatomy, weird hand, text, watermark, subtitle"
        ),
        "num_inference_steps": 30,
        "guidance_scale": 3.5,
        "enable_safety_checker": True,
    }

    submit_url = f"https://queue.fal.run/{FAL_LTX_MODEL}"
    try:
        submit_resp = requests.post(submit_url, headers=headers, json=payload, timeout=60)
        if submit_resp.status_code not in (200, 201, 202):
            log.warning(
                "fal.ai submit HTTP %s: %s",
                submit_resp.status_code,
                submit_resp.text[:300],
            )
            return False

        job = submit_resp.json()
        status_url = job.get("status_url")
        response_url = job.get("response_url")
        request_id = job.get("request_id")

        if not status_url or not response_url:
            # Handle rare synchronous payload directly if returned.
            video_url = ((job.get("video") or {}).get("url"))
            if not video_url:
                log.warning("fal.ai unexpected submit response: %s", str(job)[:300])
                return False
        else:
            log.info("fal.ai job queued (%s). Waiting for render...", request_id)
            deadline = time.time() + 240
            while time.time() < deadline:
                time.sleep(5)
                st_resp = requests.get(status_url, headers=headers, timeout=30)
                st_resp.raise_for_status()
                st_data = st_resp.json()
                status = st_data.get("status", "")
                if status == "COMPLETED":
                    break
                if status in ("FAILED", "CANCELLED"):
                    log.warning("fal.ai job %s ended with status=%s", request_id, status)
                    return False
            else:
                log.warning("fal.ai job %s timed out after 240s.", request_id)
                return False

            res_resp = requests.get(response_url, headers=headers, timeout=60)
            res_resp.raise_for_status()
            res_data = res_resp.json()
            video_url = (res_data.get("video") or {}).get("url")
            if not video_url:
                log.warning("fal.ai result missing video.url: %s", str(res_data)[:300])
                return False

        dl = requests.get(video_url, timeout=120)
        dl.raise_for_status()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(dl.content)
        return True
    except Exception as exc:
        log.warning("fal.ai animation failed: %s", exc)
        return False


def conform_video_to_duration(
    raw_video: Path,
    dest: Path,
    target_duration: float,
) -> None:
    """Scale/crop AI video to 1080x1920 @30fps and smoothly stretch/trim to match audio."""
    src_duration = get_media_duration(raw_video)
    if src_duration <= 0.1:
        raise RuntimeError(f"AI video {raw_video} has invalid duration {src_duration}")

    filters = [
        f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase",
        f"crop={WIDTH}:{HEIGHT}",
        f"fps={FPS}",
    ]

    if src_duration < target_duration:
        ratio = target_duration / src_duration
        # Gently slow down up to 1.8x for cinematic motion; clone last frame if still short.
        slow_factor = min(ratio, 1.8)
        filters.append(f"setpts={slow_factor:.4f}*PTS")
        extra_needed = target_duration - (src_duration * slow_factor)
        if extra_needed > 0.02:
            filters.append(f"tpad=stop_mode=clone:stop_duration={extra_needed + 0.15:.3f}")

    filters.append("format=yuv420p")

    run_cmd(
        [
            "ffmpeg", "-y",
            "-i", str(raw_video),
            "-vf", ",".join(filters),
            "-t", f"{target_duration:.3f}",
            "-an",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "20",
            "-r", str(FPS),
            "-pix_fmt", "yuv420p",
            str(dest),
        ],
        desc=f"conform AI video ({dest.name})",
    )


def render_ken_burns_clip(
    image_path: Path,
    dest: Path,
    duration: float,
    scene_id: int,
) -> None:
    """Render a jitter-free 1080x1920 30fps Ken Burns slow zoom-in clip."""
    total_frames = max(int(round(duration * FPS)), FPS)
    # Alternate subtle focal drift so consecutive scenes feel dynamic.
    zoom_step = 0.12 / total_frames
    if scene_id % 2 == 1:
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"
    else:
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih*0.44-(ih/zoom*0.44)"

    # Upscaling 2x before zoompan eliminates integer-pixel jitter.
    vf = (
        f"scale={WIDTH * 2}:{HEIGHT * 2}:force_original_aspect_ratio=increase,"
        f"crop={WIDTH * 2}:{HEIGHT * 2},"
        f"zoompan=z='min(zoom+{zoom_step:.6f},1.14)'"
        f":x='{x_expr}':y='{y_expr}'"
        f":d={total_frames}:s={WIDTH}x{HEIGHT}:fps={FPS},"
        f"format=yuv420p"
    )

    run_cmd(
        [
            "ffmpeg", "-y",
            "-i", str(image_path),
            "-vf", vf,
            "-t", f"{duration:.3f}",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "20",
            "-r", str(FPS),
            "-pix_fmt", "yuv420p",
            str(dest),
        ],
        desc=f"Ken Burns zoompan ({dest.name})",
    )


# ---------------------------------------------------------------------------
# Stage 4: Voiceover & Synced SRT Subtitles (edge-tts)
# ---------------------------------------------------------------------------

def format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def build_cues_from_word_boundaries(
    word_events: List[tuple[float, float, str]],
    fallback_text: str,
    audio_duration: float,
    max_words_per_cue: int = 6,
) -> List[tuple[float, float, str]]:
    """Group edge-tts WordBoundary events into clean short K-drama subtitle cues."""
    if not word_events:
        # Clean proportional fallback if edge-tts emits no boundary events.
        lines = textwrap.wrap(fallback_text.strip(), width=28)
        if not lines:
            return []
        chunk_count = max(1, (len(lines) + 1) // 2)
        cues = []
        per_chunk = audio_duration / chunk_count
        for idx in range(chunk_count):
            start = idx * per_chunk
            end = min(audio_duration, (idx + 1) * per_chunk)
            text = "\n".join(lines[idx * 2 : (idx + 1) * 2])
            cues.append((start, max(start + 0.2, end), text))
        return cues

    # Restore original punctuation when word-boundary token count matches source dialogue.
    raw_tokens = fallback_text.strip().split()
    use_original_tokens = len(raw_tokens) == len(word_events)
    if use_original_tokens:
        display_words = raw_tokens
    else:
        display_words = [w for _, _, w in word_events]

    cues: List[tuple[float, float, str]] = []
    bucket: List[tuple[float, float, str]] = []

    for (start, end, _), disp_word in zip(word_events, display_words):
        bucket.append((start, end, disp_word))
        ends_sentence = disp_word.rstrip().endswith((".", "!", "?", "…", "—"))
        if len(bucket) >= max_words_per_cue or (ends_sentence and len(bucket) >= 3):
            c_start = bucket[0][0]
            c_end = max(bucket[-1][1], c_start + 0.25)
            phrase = " ".join(w for _, _, w in bucket).strip()
            wrapped = "\n".join(textwrap.wrap(phrase, width=26))
            cues.append((c_start, c_end, wrapped))
            bucket = []

    if bucket:
        c_start = bucket[0][0]
        c_end = max(bucket[-1][1], c_start + 0.25)
        phrase = " ".join(w for _, _, w in bucket).strip()
        wrapped = "\n".join(textwrap.wrap(phrase, width=26))
        cues.append((c_start, c_end, wrapped))

    # Clamp last cue to exact audio duration.
    if cues and cues[-1][1] > audio_duration:
        last_s, _, last_t = cues[-1]
        cues[-1] = (last_s, max(last_s + 0.15, audio_duration), last_t)

    return cues


def write_srt(cues: List[tuple[float, float, str]], dest: Path) -> None:
    lines: List[str] = []
    for idx, (start, end, text) in enumerate(cues, start=1):
        lines.append(str(idx))
        lines.append(f"{format_srt_timestamp(start)} --> {format_srt_timestamp(end)}")
        lines.append(text)
        lines.append("")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines), encoding="utf-8")


async def _synthesize_edge_tts_async(
    text: str,
    voice: str,
    audio_path: Path,
) -> List[tuple[float, float, str]]:
    """Stream MP3 audio and WordBoundary events from Microsoft Edge neural TTS."""
    # Slightly slower rate gives emotional K-drama pacing.
    # edge-tts>=7.0 defaults to SentenceBoundary unless boundary='WordBoundary' is passed.
    try:
        communicate = edge_tts.Communicate(
            text=text.strip(),
            voice=voice,
            rate="-4%",
            pitch="+0Hz",
            boundary="WordBoundary",
        )
    except TypeError:
        communicate = edge_tts.Communicate(
            text=text.strip(),
            voice=voice,
            rate="-4%",
            pitch="+0Hz",
        )

    word_events: List[tuple[float, float, str]] = []
    audio_chunks: List[bytes] = []

    async for chunk in communicate.stream():
        ctype = chunk.get("type")
        if ctype == "audio":
            audio_chunks.append(chunk["data"])
        elif ctype == "WordBoundary":
            # edge-tts timestamps are in 100-nanosecond ticks.
            offset_sec = chunk["offset"] / 10_000_000.0
            dur_sec = chunk["duration"] / 10_000_000.0
            token = chunk.get("text", "").strip()
            if token:
                word_events.append((offset_sec, offset_sec + dur_sec, token))

    if not audio_chunks:
        raise RuntimeError(f"edge-tts returned no audio for voice={voice}")

    audio_path.parent.mkdir(parents=True, exist_ok=True)
    audio_path.write_bytes(b"".join(audio_chunks))
    return word_events


def synthesize_scene_voice(scene: Scene, audio_path: Path, srt_path: Path) -> tuple[float, List[tuple[float, float, str]]]:
    voice = VOICE_MAP.get(scene.speaker, VOICE_MAP["narrator"])
    log.info("Scene %d TTS (%s -> %s)...", scene.scene_id, scene.speaker, voice)

    last_err: Optional[Exception] = None
    word_events: List[tuple[float, float, str]] = []
    for attempt in range(1, 4):
        try:
            word_events = asyncio.run(_synthesize_edge_tts_async(scene.dialogue, voice, audio_path))
            break
        except Exception as exc:
            last_err = exc
            log.warning("edge-tts attempt %d failed for scene %d: %s", attempt, scene.scene_id, exc)
            time.sleep(2 * attempt)
    else:
        raise RuntimeError(f"edge-tts failed for scene {scene.scene_id}: {last_err}")

    audio_duration = get_media_duration(audio_path)
    cues = build_cues_from_word_boundaries(word_events, scene.dialogue, audio_duration)
    write_srt(cues, srt_path)
    return audio_duration, cues


# ---------------------------------------------------------------------------
# Stage 5: Final Video Assembly (FFmpeg)
# ---------------------------------------------------------------------------

def attach_padded_audio(video_path: Path, audio_path: Path, dest: Path, scene_duration: float) -> None:
    """Mux voiceover audio (padded with silence to match video duration) onto a scene clip."""
    run_cmd(
        [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-i", str(audio_path),
            "-filter_complex",
            f"[1:a]aresample=48000,apad=whole_dur={scene_duration:.3f}[aout]",
            "-map", "0:v:0",
            "-map", "[aout]",
            "-t", f"{scene_duration:.3f}",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-ac", "2",
            "-ar", "48000",
            str(dest),
        ],
        desc=f"mux audio ({dest.name})",
    )


def concatenate_clips(clip_paths: List[Path], dest: Path) -> None:
    concat_file = WORK_DIR / "concat.txt"
    lines = [f"file '{p.resolve().as_posix()}'" for p in clip_paths]
    concat_file.write_text("\n".join(lines), encoding="utf-8")

    run_cmd(
        [
            "ffmpeg", "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_file),
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "20",
            "-r", str(FPS),
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            "-ac", "2",
            "-ar", "48000",
            str(dest),
        ],
        desc="concatenate 6 scene clips",
    )


def generate_ambient_pad(dest: Path, duration: float) -> bool:
    """Synthesize a soft, emotional K-drama ambient chord pad when assets/bgm.mp3 is absent."""
    try:
        # Warm Cmaj7/Am9 style drone pad (low frequencies, gentle slow swell).
        fade_out_start = max(0.5, duration - 2.5)
        af = (
            f"lowpass=f=480,"
            f"aecho=0.8:0.88:60:0.35,"
            f"afade=t=in:st=0:d=1.8,"
            f"afade=t=out:st={fade_out_start:.3f}:d=2.5,"
            f"volume=0.14"
        )
        run_cmd(
            [
                "ffmpeg", "-y",
                "-f", "lavfi",
                "-i",
                (
                    f"aevalsrc=0.18*sin(2*PI*130.81*t)+0.12*sin(2*PI*196.00*t)"
                    f"+0.10*sin(2*PI*246.94*t)+0.08*sin(2*PI*293.66*t)"
                    f":s=48000:d={duration:.3f}"
                ),
                "-af", af,
                "-ac", "2",
                "-c:a", "aac",
                "-b:a", "128k",
                str(dest),
            ],
            desc="synthesize ambient pad",
        )
        return True
    except Exception as exc:
        log.warning("Could not synthesize ambient pad (%s); continuing without BGM.", exc)
        return False


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape path for FFmpeg's libass/subtitles filter parser on Linux."""
    s = path.resolve().as_posix()
    s = s.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    return s


def format_ass_timestamp(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    hours, rem = divmod(cs_total, 360_000)
    minutes, rem = divmod(rem, 6_000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def write_ass_from_cues(
    cues: List[tuple[float, float, str, str]],
    dest: Path,
) -> None:
    """Write a native 1080x1920 ASS subtitle file with clean K-drama styling."""
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {WIDTH}
PlayResY: {HEIGHT}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Dialogue,DejaVu Sans,54,&H00B8F5FF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0.5,0,1,4,3,2,72,72,260,1
Style: Narrator,DejaVu Sans,52,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,-1,0,0,100,100,0.5,0,1,4,3,2,72,72,260,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    rows: List[str] = []
    for start, end, text, speaker in cues:
        style = "Narrator" if speaker == "narrator" else "Dialogue"
        safe_text = text.replace("{", "(").replace("}", ")").replace("\n", r"\N")
        rows.append(
            f"Dialogue: 0,{format_ass_timestamp(start)},{format_ass_timestamp(end)},"
            f"{style},,0,0,0,,{safe_text}"
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")


def finalize_short(
    joined_video: Path,
    ass_path: Path,
    dest: Path,
    total_duration: float,
) -> str:
    """Burn pixel-exact centered K-drama subtitles and mix BGM (or ambient pad)."""
    escaped_ass = escape_ffmpeg_filter_path(ass_path)
    vf = f"ass='{escaped_ass}',format=yuv420p"

    bgm_source: Optional[Path] = None
    bgm_mode = "none"
    bgm_gain = BGM_VOLUME

    if BGM_PATH.exists():
        bgm_source = BGM_PATH
        bgm_mode = "assets/bgm.mp3"
        log.info("Mixing custom BGM from %s at %.0f%% volume.", BGM_PATH, BGM_VOLUME * 100)
    else:
        pad_path = WORK_DIR / "ambient_pad.m4a"
        if generate_ambient_pad(pad_path, total_duration):
            bgm_source = pad_path
            bgm_mode = "synthesized_ambient_pad"
            bgm_gain = 1.0  # already scaled in generate_ambient_pad
            log.info("No assets/bgm.mp3 found; mixed synthesized soft ambient pad.")

    cmd = ["ffmpeg", "-y", "-i", str(joined_video)]
    if bgm_source is not None:
        fade_out_start = max(0.5, total_duration - 2.0)
        cmd.extend(["-stream_loop", "-1", "-i", str(bgm_source)])
        filter_complex = (
            f"[0:v]{vf}[vout];"
            f"[1:a]aresample=48000,volume={bgm_gain:.3f},"
            f"afade=t=out:st={fade_out_start:.3f}:d=2.0,"
            f"atrim=0:{total_duration:.3f}[bgm];"
            f"[0:a][bgm]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]"
        )
        cmd.extend([
            "-filter_complex", filter_complex,
            "-map", "[vout]",
            "-map", "[aout]",
        ])
    else:
        cmd.extend([
            "-vf", vf,
            "-map", "0:v:0",
            "-map", "0:a:0",
        ])

    cmd.extend([
        "-t", f"{total_duration:.3f}",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "20",
        "-movflags", "+faststart",
        "-r", str(FPS),
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ac", "2",
        "-ar", "48000",
        str(dest),
    ])

    run_cmd(cmd, desc="final subtitle burn + BGM mix")
    return bgm_mode


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def main() -> int:
    ensure_ffmpeg()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    cf_enabled = has_cloudflare_config()
    fal_enabled = has_fal_config()
    log.info(
        "Active providers | Script: Gemini (%s) | Images: %s | Motion: %s",
        DEFAULT_GEMINI_MODEL,
        f"Cloudflare ({CLOUDFLARE_FLUX_MODEL}) + Pollinations fallback"
        if cf_enabled
        else "Pollinations.ai (free keyless)",
        f"fal.ai ({FAL_LTX_MODEL}) + FFmpeg zoompan"
        if fal_enabled
        else "FFmpeg Ken Burns zoompan (all scenes)",
    )

    # 1. Generate K-drama script + consistent character visual anchors.
    script = generate_script()
    (WORK_DIR / "script.json").write_text(script.model_dump_json(indent=2), encoding="utf-8")

    muxed_clips: List[Path] = []
    combined_cues: List[tuple[float, float, str]] = []
    combined_ass_cues: List[tuple[float, float, str, str]] = []
    scene_reports = []
    timeline_offset = 0.0

    for scene in script.scenes:
        sid = scene.scene_id
        img_path = WORK_DIR / f"scene_{sid:02d}.png"
        audio_path = WORK_DIR / f"scene_{sid:02d}.mp3"
        srt_path = WORK_DIR / f"scene_{sid:02d}.srt"
        raw_ai_video = WORK_DIR / f"scene_{sid:02d}_ai_raw.mp4"
        visual_clip = WORK_DIR / f"scene_{sid:02d}_visual.mp4"
        muxed_clip = WORK_DIR / f"scene_{sid:02d}_muxed.mp4"

        # 2. Synthesize voiceover first so we know exact scene duration.
        audio_duration, scene_cues = synthesize_scene_voice(scene, audio_path, srt_path)
        scene_duration = max(MIN_SCENE_DURATION_SECONDS, audio_duration + SCENE_TAIL_PAD_SECONDS)

        # 3. Generate scene image (Cloudflare FLUX when configured, otherwise keyless Pollinations).
        image_provider = generate_scene_image(scene, script.character_anchors, img_path)

        # 4. Animate scene (fal.ai LTX for 2 climax scenes when FAL_KEY is set, otherwise Ken Burns).
        video_provider = "ffmpeg_zoompan"
        if scene.animate_with_ai and fal_enabled:
            log.info("Scene %d marked dramatic -> animating via fal.ai (%s)...", sid, FAL_LTX_MODEL)
            if animate_with_fal(img_path, scene.motion_prompt, raw_ai_video):
                conform_video_to_duration(raw_ai_video, visual_clip, scene_duration)
                video_provider = "fal_ltx_video"
            else:
                render_ken_burns_clip(img_path, visual_clip, scene_duration, sid)
                video_provider = "ffmpeg_zoompan_fallback"
        else:
            log.info("Scene %d -> applying smooth FFmpeg Ken Burns zoompan (%.2fs)...", sid, scene_duration)
            render_ken_burns_clip(img_path, visual_clip, scene_duration, sid)

        # 5. Attach padded audio to the visual clip.
        attach_padded_audio(visual_clip, audio_path, muxed_clip, scene_duration)
        actual_clip_duration = get_media_duration(muxed_clip)

        # Shift per-scene subtitle cues onto the global timeline.
        for c_start, c_end, text in scene_cues:
            g_start = timeline_offset + c_start
            g_end = timeline_offset + c_end
            combined_cues.append((g_start, g_end, text))
            combined_ass_cues.append((g_start, g_end, text, scene.speaker))

        timeline_offset += actual_clip_duration
        muxed_clips.append(muxed_clip)

        scene_reports.append({
            "scene_id": sid,
            "speaker": scene.speaker,
            "voice": VOICE_MAP[scene.speaker],
            "dialogue": scene.dialogue,
            "animate_with_ai": scene.animate_with_ai,
            "image_provider": image_provider,
            "video_provider": video_provider,
            "audio_duration": round(audio_duration, 3),
            "clip_duration": round(actual_clip_duration, 3),
        })

    # 6. Write combined SRT + native 1080x1920 ASS & assemble final vertical Short.
    write_srt(combined_cues, COMBINED_SRT_PATH)
    combined_ass_path = WORK_DIR / "subtitles.ass"
    write_ass_from_cues(combined_ass_cues, combined_ass_path)
    joined_video = WORK_DIR / "joined_raw.mp4"
    concatenate_clips(muxed_clips, joined_video)

    total_duration = get_media_duration(joined_video)
    bgm_mode = finalize_short(joined_video, combined_ass_path, FINAL_VIDEO_PATH, total_duration)
    final_duration = get_media_duration(FINAL_VIDEO_PATH)

    # 7. Export metadata.json for post_short.py.
    clean_title = re.sub(r"\s*#shorts\b", "", script.title, flags=re.IGNORECASE).strip()
    metadata = {
        "title": f"{clean_title} #Shorts"[:100],
        "description": (
            f"{script.description.strip()}\n\n"
            "Would you watch Part 2? Comment below!\n\n"
            "#Shorts #KDrama #KoreanDrama #StoryTime #AIDrama #Romance"
        ),
        "tags": list(dict.fromkeys([*script.tags, "Shorts", "KDrama", "Korean Drama", "Mini Drama"])),
        "duration_seconds": round(final_duration, 2),
        "resolution": f"{WIDTH}x{HEIGHT}",
        "fps": FPS,
        "bgm_mode": bgm_mode,
        "character_anchors": script.character_anchors.model_dump(),
        "scenes": scene_reports,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    elapsed = time.time() - start_time
    log.info(
        "DONE in %.1fs! Video: %s (%.1fs, %.2f MB) | Metadata: %s",
        elapsed,
        FINAL_VIDEO_PATH,
        final_duration,
        FINAL_VIDEO_PATH.stat().st_size / (1024 * 1024),
        METADATA_PATH,
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        log.exception("Fatal error in make_kdrama.py: %s", exc)
        sys.exit(1)
