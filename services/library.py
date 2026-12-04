"""Biblioteca local de episódios MP3."""

from datetime import datetime
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import stat
import subprocess

import config


_LEGACY_SUFFIX = re.compile(r"-(?:[0-9a-f]{32}|[0-9a-f]{10})$", re.IGNORECASE)
_FORBIDDEN_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_MAX_STEM_LENGTH = 80


def _format_duration_seconds(value) -> str:
    try:
        seconds = float(value)
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError
        total_seconds = round(seconds)
        return f"{total_seconds // 60:02d}:{total_seconds % 60:02d}"
    except (TypeError, ValueError):
        return "--:--"


def _formatted_duration(path: Path) -> str:
    """Retorna a duração como mm:ss sem impedir a listagem em caso de falha."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return "--:--"
    try:
        result = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return _format_duration_seconds(result.stdout.strip())
    except (OSError, ValueError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return "--:--"


def _probe_metadata(path: Path) -> dict[str, str]:
    """Lê duração, título e voz (ID3) em uma única chamada ao ffprobe."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return {"duration": "--:--", "title": "", "voice": ""}
    try:
        result = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration:format_tags=title,artist",
             "-of", "json", str(path)],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        fmt = json.loads(result.stdout).get("format") or {}
        raw_tags = fmt.get("tags") or {}
        tags = {str(key).lower(): str(value).strip() for key, value in raw_tags.items() if value is not None}
        return {
            "duration": _format_duration_seconds(fmt.get("duration")),
            "title": tags.get("title", ""),
            "voice": tags.get("artist", ""),
        }
    except (OSError, ValueError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return {"duration": "--:--", "title": "", "voice": ""}


def default_episode_title(now: datetime | None = None) -> str:
    moment = now or datetime.now()
    return f"Episódio {moment.strftime('%d-%m-%Y %Hh%M')}"


def sanitize_episode_filename(title: str | None, *, now: datetime | None = None) -> str:
    """Gera um nome de arquivo limpo (sem extensão) preservando acentos e espaços."""
    raw = title if isinstance(title, str) else ""
    cleaned = _FORBIDDEN_CHARS.sub(" ", raw)
    cleaned = " ".join(cleaned.split()).strip(" .")
    if len(cleaned) > _MAX_STEM_LENGTH:
        cleaned = cleaned[:_MAX_STEM_LENGTH].rstrip(" .")
    if not cleaned or cleaned in {".", ".."} or PureWindowsPath(cleaned).is_reserved():
        return default_episode_title(now)
    return cleaned


def publish_episode(source: Path, title: str | None, directory: Path | None = None) -> str:
    """Publica o MP3 com nome limpo, adicionando (2), (3)... somente se já existir."""
    target_dir = directory or config.PODCASTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    base = sanitize_episode_filename(title)
    index = 1
    while True:
        candidate = f"{base}.mp3" if index == 1 else f"{base} ({index}).mp3"
        target = target_dir / candidate
        try:
            with target.open("xb") as reserved:
                reservation = os.fstat(reserved.fileno())
        except FileExistsError:
            index += 1
            continue
        try:
            os.replace(source, target)
            return candidate
        except Exception:
            try:
                current = target.lstat()
                if (current.st_dev, current.st_ino) == (reservation.st_dev, reservation.st_ino):
                    target.unlink()
            except FileNotFoundError:
                pass
            raise


def display_title(filename: str, tag_title: str | None = None) -> str:
    """Escolhe um título legível para a Biblioteca, ocultando códigos hex antigos."""
    stem = Path(filename).stem
    tag = (tag_title or "").strip()
    duplicate = re.search(r" \(\d+\)$", stem)
    if tag and tag.lower() != "podcast" and not _LEGACY_SUFFIX.search(tag):
        if duplicate and not tag.endswith(duplicate.group()):
            return f"{tag}{duplicate.group()}"
        return tag
    cleaned = _LEGACY_SUFFIX.sub("", stem).strip(" -_")
    if not cleaned:
        return stem
    if "-" in cleaned and " " not in cleaned and cleaned == cleaned.lower():
        words = cleaned.replace("-", " ").strip()
        if words == "podcast":
            return "Episódio"
        return words[0].upper() + words[1:]
    if cleaned.lower() == "podcast":
        return "Episódio"
    return cleaned


def list_episodes() -> list[dict]:
    episodes = []
    for path in config.PODCASTS_DIR.glob("*"):
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if path.suffix.lower() != ".mp3" or not stat.S_ISREG(info.st_mode):
            continue
        metadata = _probe_metadata(path)
        episodes.append({"filename": path.name, "path": path.absolute(),
                         "title": display_title(path.name, metadata["title"]),
                         "voice": metadata["voice"],
                         "size_mb": round(info.st_size / 1_000_000, 2),
                         "created_at": datetime.fromtimestamp(info.st_mtime).strftime("%d/%m/%Y %H:%M"),
                         "duration": metadata["duration"],
                         "_mtime": info.st_mtime_ns})
    episodes.sort(key=lambda episode: episode["_mtime"], reverse=True)
    for episode in episodes:
        del episode["_mtime"]
    return episodes


def validate_filename(filename: str) -> str:
    if (not isinstance(filename, str) or not filename or filename in {".", ".."}
            or any(character in filename for character in "/\\\x00:")
            or Path(filename).suffix.lower() != ".mp3"):
        raise ValueError("Nome de episódio inválido.")
    return filename


def episode_file(filename: str) -> Path:
    path = config.PODCASTS_DIR / validate_filename(filename)
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("O episódio deve ser um arquivo MP3 comum, não um link.")
    return path


def delete_episode(filename: str) -> bool:
    try:
        path = episode_file(filename)
        path.unlink()
        return True
    except FileNotFoundError:
        return False
