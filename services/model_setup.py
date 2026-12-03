"""Instala os pesos oficiais em versões fixadas e valida a integridade."""

import hashlib
import shutil
from pathlib import Path

import config


QWEN_FILES = (
    "config.json", "generation_config.json", "merges.txt", "model.safetensors",
    "preprocessor_config.json", "speech_tokenizer/config.json", "speech_tokenizer/configuration.json",
    "speech_tokenizer/model.safetensors", "speech_tokenizer/preprocessor_config.json",
    "tokenizer_config.json", "vocab.json",
)
WHISPER_FILES = ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt")
MODELS = (
    ("qwen3-tts", "Qwen/Qwen3-TTS-12Hz-0.6B-Base", "5d83992436eae1d760afd27aff78a71d676296fc", QWEN_FILES),
    ("whisper-small", "Systran/faster-whisper-small", "536b0662742c02347bc0e980a01041f333bce120", WHISPER_FILES),
)
DOWNLOAD_SIZE_GB = 3


def installed_model(name):
    for folder, _, revision, files in MODELS:
        if folder == name:
            path = config.MODELS_DIR / folder
            marker = path / ".ninecast-revision"
            try:
                if marker.read_text(encoding="ascii").strip() == revision and all(
                    (path / item).is_file() for item in files
                ):
                    return path
            except OSError:
                pass
    return None


def _valid_file(path: Path, entry):
    try:
        size = path.stat().st_size
        if entry.size != size:
            return False
        with path.open("rb") as file:
            if entry.lfs:
                return hashlib.file_digest(file, "sha256").hexdigest() == entry.lfs.sha256
            digest = hashlib.sha1(f"blob {size}\0".encode("ascii"), usedforsecurity=False)
            return hashlib.file_digest(file, lambda: digest).hexdigest() == entry.blob_id
    except FileNotFoundError:
        return False


def download_models(progress):
    from huggingface_hub import HfApi, hf_hub_download

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    client = HfApi()
    current = 0
    total = sum(len(files) for _, _, _, files in MODELS)
    for name, repo, revision, files in MODELS:
        if installed_model(name):
            current += len(files)
            progress(current, total, f"{name} instalado")
            continue
        path = config.MODELS_DIR / name
        path.mkdir(exist_ok=True)
        details = {item.rfilename: item for item in client.model_info(
            repo, revision=revision, files_metadata=True, token=False,
        ).siblings}
        pending = [filename for filename in files if not _valid_file(path / filename, details[filename])]
        required = sum(details[filename].size for filename in pending)
        if required > shutil.disk_usage(path).free:
            raise RuntimeError("Espaço insuficiente para instalar os modelos de voz.")
        for filename in files:
            if filename in pending:
                progress(current, total, f"Baixando {name}: {Path(filename).name}")
                downloaded = Path(hf_hub_download(repo, filename, revision=revision, local_dir=path, token=False))
                if not _valid_file(downloaded, details[filename]):
                    downloaded = Path(hf_hub_download(repo, filename, revision=revision, local_dir=path,
                                                      token=False, force_download=True))
                    if not _valid_file(downloaded, details[filename]):
                        raise RuntimeError(f"A verificação de {Path(filename).name} falhou. Tente novamente.")
            current += 1
            progress(current, total, f"Verificando {name}")
        staged = path / ".ninecast-revision.tmp"
        staged.write_text(revision, encoding="ascii")
        staged.replace(path / ".ninecast-revision")
    return {"ready": True}
