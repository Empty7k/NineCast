"""Configurações compartilhadas do NineCast."""

import os
from pathlib import Path

from dotenv import load_dotenv


_CONFIG_DIR = Path(__file__).resolve().parent
load_dotenv(_CONFIG_DIR / ".env")

BASE_DIR = _CONFIG_DIR
DATA_DIR = Path(os.getenv("NINECAST_DATA_DIR", str(BASE_DIR / "data")))
VOICES_DIR = DATA_DIR / "voices"
PODCASTS_DIR = DATA_DIR / "podcasts"
MODELS_DIR = Path(os.getenv("NINECAST_MODELS_DIR", str(DATA_DIR / "models")))
DESKTOP = os.getenv("NINECAST_DESKTOP") == "1"
SESSION_TOKEN = os.getenv("NINECAST_SESSION_TOKEN")

TTS_MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
DEFAULT_LANGUAGE = os.getenv("DEFAULT_LANGUAGE", "pt")
MAX_TEXT_CHARS = int(os.getenv("MAX_TEXT_CHARS", "50000"))
XTTS_MAX_CHARS = int(os.getenv("XTTS_MAX_CHARS", "220"))
TTS_ENGINE = "qwen3_06b" if DESKTOP else os.getenv("TTS_ENGINE", "xtts")
QWEN_TTS_VENV_DIR = Path(os.getenv("QWEN_TTS_VENV_DIR", str(BASE_DIR / ".venv-qwen-tts")))
QWEN_PYTHON = os.getenv("NINECAST_QWEN_PYTHON")
QWEN_TTS_MODEL = os.getenv("QWEN_TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-0.6B-Base")
QWEN_TTS_MAX_CHARS = int(os.getenv("QWEN_TTS_MAX_CHARS", "220"))
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
CPU_THREADS = int(os.getenv("CPU_THREADS", "6"))
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
LLM_NUM_CTX = int(os.getenv("LLM_NUM_CTX", "4096"))
LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "600"))
LLM_MAX_SECTION_CHARS = int(os.getenv("LLM_MAX_SECTION_CHARS", "3200"))


def ensure_directories() -> None:
    """Garante a existência dos diretórios locais de trabalho."""
    for directory in (VOICES_DIR, PODCASTS_DIR, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

