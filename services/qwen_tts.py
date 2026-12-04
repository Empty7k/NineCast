"""Perfis de voz locais e execução isolada do Qwen3-TTS."""

import hashlib
import json
import math
import os
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from threading import Lock
from typing import Callable

import config
from services.voice_profiles import is_link, validate_name, voices_dir

INSTALL_COMMAND = (
    r".\ninecast.ps1 -InstallQwenTts" if os.name == "nt" else "./ninecast.sh --install-qwen-tts"
)
_INSTALL_HINT = f"Execute `{INSTALL_COMMAND}` para instalar o Qwen3-TTS."
_DEFAULT_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
_EXTRA_NAMES = ("extra_01.wav", "extra_02.wav")
_delete_lock = Lock()


def _python() -> Path:
    if config.QWEN_PYTHON:
        return Path(config.QWEN_PYTHON)
    executable = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    return config.BASE_DIR / config.QWEN_TTS_VENV_DIR / executable


def is_available() -> bool:
    """Verifica a instalação do pacote sem importar ou carregar o modelo."""
    python = _python()
    if not python.is_file() or not os.access(python, os.X_OK):
        return False
    if config.QWEN_PYTHON and os.name == "nt" and python.parent.name.lower() != "scripts":
        environment = python.parent
    else:
        environment = python.parent.parent
    if os.name == "nt":
        return (environment / "Lib/site-packages/qwen_tts/__init__.py").is_file()
    return any((environment / "lib").glob("python*/site-packages/qwen_tts/__init__.py"))


def _profiles_dir() -> Path:
    root = voices_dir() / "qwen"
    if is_link(root):
        raise ValueError("O diretório de vozes Qwen não pode ser um link simbólico.")
    return root


def _profile_path(name: str) -> Path:
    validate_name(name)
    return _profiles_dir() / name


def _read_profile(path: Path) -> dict | None:
    if is_link(path) or not path.is_dir() or not all(
        (path / filename).is_file() and not is_link(path / filename)
        for filename in ("reference.wav", "profile.json")
    ):
        return None
    try:
        metadata = json.loads((path / "profile.json").read_text(encoding="utf-8"))
    except PermissionError:
        raise
    except (OSError, ValueError):
        return None
    if not isinstance(metadata, dict):
        return None
    extras = metadata.get("extra_references", [])
    if not isinstance(extras, list) or extras != list(_EXTRA_NAMES[:len(extras)]):
        return None
    if any(not (path / name).is_file() or is_link(path / name) for name in extras):
        return None
    return metadata


def _has_profile(path: Path) -> bool:
    try:
        return _read_profile(path) is not None
    except PermissionError:
        return False


def reference_file(name: str) -> Path:
    path = _profile_path(name)
    if _read_profile(path) is None:
        raise FileNotFoundError("Referência de voz não encontrada.")
    return path / "reference.wav"


def delete_voice(name: str):
    with _delete_lock:
        profile = reference_file(name).parent
        files = list(profile.iterdir())
        if any(is_link(file) or not file.is_file() for file in files):
            raise ValueError("Perfil de voz inválido.")
        # Guarde os arquivos até que todos possam ser removidos, inclusive no Windows.
        with tempfile.TemporaryDirectory(dir=profile.parent, prefix=".excluir-") as temporary:
            moved = []
            try:
                for file in files:
                    staged = Path(temporary) / file.name
                    file.rename(staged)
                    moved.append((staged, file))
                profile.rmdir()
            except OSError:
                for staged, file in reversed(moved):
                    staged.rename(file)
                raise


def list_available_voices() -> list[str]:
    """Lista apenas perfis publicados e completos do Qwen."""
    root = _profiles_dir()
    if not root.is_dir():
        return []
    return sorted(path.name for path in root.iterdir()
                  if not path.name.startswith(".") and _has_profile(path))


def _wav_source(reference_wav: Path) -> Path:
    source = Path(reference_wav)
    if source.suffix.lower() != ".wav":
        raise ValueError("Selecione um arquivo WAV de referência.")
    return source


def register_voice(voice_name: str, reference_wavs: Path | Sequence[Path],
                   ref_text: str | None = None) -> str:
    """Publica as referências e a transcrição do primeiro WAV."""
    from services import voice

    path = _profile_path(voice_name)
    if ref_text is not None and not isinstance(ref_text, str):
        raise ValueError("A transcrição deve ser um texto.")
    if isinstance(reference_wavs, (str, os.PathLike)):
        reference_wavs = [reference_wavs]
    if not 1 <= len(reference_wavs) <= 3:
        raise ValueError("Selecione de 1 a 3 arquivos WAV para o Qwen3-TTS.")
    sources = [_wav_source(item) for item in reference_wavs]
    extras = list(_EXTRA_NAMES[:len(sources) - 1])
    if path.exists() or path.is_symlink():
        raise FileExistsError("Já existe uma voz com esse nome. Escolha outro nome.")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(prefix=".cadastro-", dir=path.parent) as temporary:
        staged = Path(temporary)
        reference = staged / "reference.wav"
        metadata = staged / "profile.json"
        fingerprints = []
        for source, filename in zip(sources, ["reference.wav", *extras], strict=True):
            with source.open("rb") as raw:
                fingerprints.append(hashlib.file_digest(raw, "sha256").hexdigest())
            prepared = staged / filename
            voice._prepare_reference(source, prepared, highpass_hz=75)
            prepared.chmod(0o600)
        transcript = (ref_text or "").strip() or _transcribe_prepared(reference)
        metadata.write_text(json.dumps({"ref_text": transcript, "sha256": fingerprints[0],
                                        "extra_references": extras, "reference_hashes": fingerprints},
                                       ensure_ascii=False) + "\n", encoding="utf-8")
        metadata.chmod(0o600)
        # Diretórios publicados são não vazios, inclusive se outro cadastro vencer a corrida.
        staged.rename(path)
    return transcript


def _model_source() -> str:
    from services.model_setup import installed_model

    model = config.QWEN_TTS_MODEL
    if model == _DEFAULT_MODEL:
        if local := installed_model("qwen3-tts"):
            return str(local)
        cached = config.DATA_DIR / "benchmarks/tts-cloning-v05/cache/qwen"
        if all((cached / filename).is_file() for filename in (
            "config.json", "model.safetensors", "speech_tokenizer/model.safetensors",
        )):
            return str(cached)
    return model


def _run_worker(job: dict, on_event: Callable[[dict], None]) -> None:
    from services import voice

    transcribing = job["action"] == "transcribe"
    engine = "Whisper" if transcribing else "Qwen3-TTS"
    command = [str(_python()), "-I", "-u", str(Path(__file__).with_name("qwen_tts_worker.py"))]
    payload = json.dumps(job)
    with voice.reserve_memory_for_llm():
        try:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       text=True, encoding="utf-8")
        except OSError as exc:
            raise RuntimeError(_INSTALL_HINT) from exc
        with process:
            try:
                try:
                    with process.stdin:
                        process.stdin.write(payload)
                except BrokenPipeError:
                    pass
                for line in process.stdout:
                    try:
                        event = json.loads(line)
                        if not isinstance(event, dict):
                            raise ValueError
                    except ValueError as exc:
                        raise RuntimeError(f"Resposta inválida do processo do {engine}.") from exc
                    error = event.get("error")
                    if error == "memory":
                        raise MemoryError(f"Memória insuficiente para executar o {engine}.")
                    if error == "installation":
                        if transcribing:
                            raise RuntimeError("faster-whisper indisponível. " + _INSTALL_HINT)
                        raise RuntimeError(_INSTALL_HINT)
                    if error == "no_speech":
                        raise ValueError("A referência não contém fala transcritível. Escolha outro WAV ou informe a transcrição.")
                    if "error" in event:
                        raise RuntimeError(f"Falha no {engine}. Confira o cache local do modelo "
                                           "ou a conexão para o primeiro download.")
                    on_event(event)
                code = process.wait()
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
    if code == -9:
        raise MemoryError(f"O processo do {engine} foi interrompido. Confira a memória disponível.")
    if code:
        raise RuntimeError(f"O processo do {engine} terminou com erro.")


def _transcribe_prepared(reference: Path) -> str:
    from services.model_setup import installed_model

    result = ""

    def save_text(event: dict) -> None:
        nonlocal result
        text = event.get("text")
        if not isinstance(text, str) or not text.strip() or result:
            raise RuntimeError("Resposta inválida do processo do Whisper.")
        result = text.strip()

    download_root = config.MODELS_DIR / "whisper"
    job = {
        "action": "transcribe", "reference": str(reference.absolute()),
        "model": str(installed_model("whisper-small") or config.WHISPER_MODEL)
        if config.WHISPER_MODEL == "small" else config.WHISPER_MODEL,
        "language": config.DEFAULT_LANGUAGE,
        "threads": config.CPU_THREADS, "download_root": str(download_root),
    }
    _run_worker(job, save_text)
    if not result:
        raise RuntimeError("O processo do Whisper terminou sem retornar a transcrição.")
    return result


def transcribe_reference(reference_wav: Path) -> str:
    """Transcreve uma cópia preparada da referência no processo isolado."""
    from services import voice

    source = _wav_source(reference_wav)
    with tempfile.TemporaryDirectory(prefix="ninecast_whisper_") as temporary:
        reference = Path(temporary) / "reference.wav"
        voice._prepare_reference(source, reference, highpass_hz=75)
        return _transcribe_prepared(reference)


def synthesize_chunks(
    chunks: list[str],
    voice_name: str,
    output_paths: list[Path],
    progress_callback: Callable[[int, int], None] | None = None,
) -> list[dict]:
    """Executa um único worker por episódio e encaminha o progresso."""
    import soundfile as sf

    if not chunks or len(chunks) != len(output_paths):
        raise ValueError("Informe um caminho de saída para cada trecho do Qwen3-TTS.")
    if progress_callback is not None and not callable(progress_callback):
        raise TypeError("progress_callback deve ser uma função ou None.")
    if not is_available():
        raise RuntimeError(_INSTALL_HINT)
    profile = _profile_path(voice_name)
    metadata = _read_profile(profile)
    if metadata is None:
        raise FileNotFoundError("Perfil do Qwen3-TTS ausente ou inválido. Cadastre a voz com os WAVs de referência.")
    ref_text = metadata.get("ref_text")
    if not isinstance(ref_text, str) or not ref_text.strip():
        raise ValueError("Transcrição inválida no perfil do Qwen3-TTS.")
    paths = [Path(path).absolute() for path in output_paths]
    if len(set(paths)) != len(paths):
        raise ValueError("Cada trecho do Qwen3-TTS precisa de uma saída distinta.")
    if any(path.exists() or path.is_symlink() for path in paths):
        raise FileExistsError("Um arquivo de saída do Qwen3-TTS já existe.")
    job = {
        "action": "synthesize", "model": _model_source(), "threads": config.CPU_THREADS,
        "reference": str((profile / "reference.wav").absolute()), "ref_text": ref_text,
        "extra_references": [str((profile / name).absolute()) for name in metadata.get("extra_references", [])],
        "chunks": chunks, "outputs": [str(path) for path in paths],
    }
    metrics = []

    def update_progress(event: dict) -> None:
        elapsed = event.get("synthesis_seconds")
        if (event.get("current") != len(metrics) + 1 or len(metrics) == len(chunks)
                or type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0):
            raise RuntimeError("Evento de progresso inválido do Qwen3-TTS.")
        metrics.append({"synthesis_seconds": elapsed})
        if progress_callback is not None:
            progress_callback(len(metrics), len(chunks))

    _run_worker(job, update_progress)
    if len(metrics) != len(chunks):
        raise RuntimeError("O processo do Qwen3-TTS terminou antes de gerar todos os trechos.")
    for path, result in zip(paths, metrics):
        try:
            info = sf.info(path)
        except (OSError, RuntimeError) as exc:
            raise RuntimeError("O Qwen3-TTS não produziu um WAV legível para um dos trechos.") from exc
        if (info.format, info.subtype, info.samplerate, info.channels) != ("WAV", "PCM_16", 24000, 1) or not info.frames:
            raise RuntimeError("O Qwen3-TTS gerou um trecho WAV incompatível.")
        result.update(audio_duration=info.duration, output_path=str(path))
    return metrics
