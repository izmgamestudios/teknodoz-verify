"""Download a video from a validated URL with hard cost limits."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from .url_guard import check_url

MAX_FILESIZE_BYTES = int(os.getenv("TEKNODOZ_MAX_FILESIZE_MB", "100")) * 1024 * 1024
MAX_DURATION_SEC = int(os.getenv("TEKNODOZ_MAX_DURATION_SEC", "600"))


class DownloadFailed(RuntimeError):
    """Raised when the video cannot be fetched. Message is user-facing."""


def _duration_filter(info: dict, *, incomplete: bool) -> str | None:
    duration = info.get("duration")
    if info.get("is_live"):
        return "Canlı yayınlar desteklenmez."
    if duration and duration > MAX_DURATION_SEC:
        return f"Video çok uzun (en fazla {MAX_DURATION_SEC // 60} dk)."
    return None


def download_video(raw_url: str) -> Path:
    """Fetch the video behind `raw_url` into a fresh temp dir and return its path.

    The caller owns the returned file and should call `cleanup(path)` afterwards.
    """
    checked = check_url(raw_url)

    import yt_dlp

    temp_dir = Path(tempfile.mkdtemp(prefix="tdz-verify-"))
    opts = {
        "outtmpl": str(temp_dir / "video.%(ext)s"),
        # The model only looks at a 2 s clip resized to 224 px: 720p keeps
        # bandwidth and decode time low without hurting the signal.
        "format": "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]/b[height<=720]/b",
        "merge_output_format": "mp4",
        "noplaylist": True,
        "max_filesize": MAX_FILESIZE_BYTES,
        "match_filter": _duration_filter,
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": 20,
        "retries": 2,
        "restrictfilenames": True,
    }

    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([checked.url])
    except Exception as exc:  # yt-dlp raises many internal error types
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise DownloadFailed(
            "Video indirilemedi. Link herkese açık mı? Gizli/özel videolar desteklenmez."
        ) from exc

    files = sorted(p for p in temp_dir.iterdir() if p.is_file() and not p.name.endswith(".part"))
    if not files:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise DownloadFailed(
            "Video indirilemedi: boyut/süre limiti aşıldı ya da bu linkte video bulunamadı."
        )
    return files[0]


def cleanup(path: str | Path | None) -> None:
    if not path:
        return
    parent = Path(path).parent
    if parent.name.startswith("tdz-verify-"):
        shutil.rmtree(parent, ignore_errors=True)


def purge_stale(max_age_sec: int = 900) -> None:
    """Remove temp download dirs older than `max_age_sec`.

    Files are handed to Gradio after the request returns, so they cannot be
    deleted inline; each new request sweeps the old ones instead.
    """
    import time

    now = time.time()
    for entry in Path(tempfile.gettempdir()).glob("tdz-verify-*"):
        try:
            if entry.is_dir() and now - entry.stat().st_mtime > max_age_sec:
                shutil.rmtree(entry, ignore_errors=True)
        except OSError:
            continue
