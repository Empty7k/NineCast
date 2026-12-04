"""Instala os pesos oficiais em versões fixadas e valida a integridade."""

import errno
import hashlib
import json
import logging
import os
import shutil
import ssl
import time
from dataclasses import dataclass
from http.client import HTTPException
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import config

if TYPE_CHECKING:
    from huggingface_hub._local_folder import LocalDownloadFilePaths
    from huggingface_hub.hf_api import RepoSibling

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
_RETRY_DELAYS = (2, 5, 10, 20)
_REQUEST_TIMEOUT = 15
_DISK_ERROR = "Espaço insuficiente para instalar os modelos de voz."
_LOG = logging.getLogger(__name__)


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


def _hub_errors():
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

    errors = [HfHubHTTPError, LocalEntryNotFoundError, URLError, HTTPException, ssl.SSLError,
              ConnectionError, TimeoutError]
    # O runtime desktop usa Requests e o ambiente de desenvolvimento usa HTTPX2.
    for module, exception in (("requests.exceptions", "RequestException"), ("httpx2", "HTTPError"),
                              ("urllib3.exceptions", "HTTPError")):
        try:
            errors.append(getattr(import_module(module), exception))
        except ImportError:
            continue
    return tuple(errors)


def _partial_size(path):
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


def _hub_request(request, errors, report, message, partial=None):
    failures = 0
    restarted = False
    report(message)
    while True:
        before = _partial_size(partial) if partial is not None else 0
        try:
            return request()
        except (*errors, OSError) as exc:
            tls_error = exc.reason if isinstance(exc, URLError) else exc
            if isinstance(tls_error, ssl.SSLCertVerificationError):
                _LOG.warning("Falha na verificação do certificado HTTPS dos modelos", exc_info=True)
                raise RuntimeError(
                    "Não foi possível verificar o certificado HTTPS do servidor de modelos. "
                    "Confira a data e a hora do sistema e os certificados da sua rede antes de tentar novamente."
                ) from exc
            consistency_error = isinstance(exc, OSError) and exc.errno is None and "Consistency check failed" in str(exc)
            if not isinstance(exc, errors) and not consistency_error:
                raise
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if isinstance(exc, HTTPError):
                status = exc.code
                exc.close()
            _LOG.warning("Falha no acesso aos modelos do NineCast", exc_info=True)
            if status == 416 and partial is not None and not restarted:
                partial.unlink(missing_ok=True)
                restarted = True
                failures = 0
                report(f"Reiniciando arquivo parcial inválido. {message}")
                continue
            if status is not None and status < 500 and status not in (408, 429):
                raise RuntimeError("O servidor de modelos recusou o download. Tente novamente mais tarde.") from exc
            if partial is not None and _partial_size(partial) > before:
                failures = 0
            if failures == len(_RETRY_DELAYS):
                raise RuntimeError(
                    "A conexão com o servidor de modelos não se restabeleceu. "
                    "Confira sua internet e clique em Baixar modelos para continuar."
                ) from exc
            delay = _RETRY_DELAYS[failures]
            failures += 1
            report(f"Conexão interrompida. Nova tentativa em {delay} s. {message}")
            time.sleep(delay)
            report(f"Tentando retomar ({failures} de {len(_RETRY_DELAYS)}) · {message}")


def _ssl_context():
    if os.environ.get("SSL_CERT_FILE"):
        return ssl.create_default_context()
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def _model_details(endpoint, repo, revision):
    from huggingface_hub import ModelInfo

    url = f"{endpoint}/api/models/{repo}/revision/{revision}?blobs=true"
    with urlopen(url, timeout=_REQUEST_TIMEOUT, context=_ssl_context()) as response:
        try:
            data = json.load(response)
        except json.JSONDecodeError as exc:
            raise OSError("Consistency check failed: metadados de download incompletos.") from exc
    return ModelInfo(**data)


def _transfer(url, partial, size, on_progress=None):
    offset = _partial_size(partial)
    if offset == size:
        return
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with urlopen(Request(url, headers=headers), timeout=_REQUEST_TIMEOUT, context=_ssl_context()) as response:
        if response.status == 206:
            content_range = response.headers.get("Content-Range", "")
            if not content_range.startswith(f"bytes {offset}-") or not content_range.endswith(f"/{size}"):
                raise OSError("Consistency check failed: intervalo retornado pelo servidor inválido.")
        else:
            offset = 0
        with partial.open("ab" if offset else "wb") as output:
            last_report = time.monotonic()
            while chunk := response.read1(256 * 1024):
                offset += len(chunk)
                if offset > size:
                    raise OSError("Consistency check failed: resposta maior que o arquivo esperado.")
                output.write(chunk)
                if on_progress and time.monotonic() - last_report >= 0.35:
                    on_progress(offset)
                    last_report = time.monotonic()
    if offset != size:
        raise OSError("Consistency check failed: resposta incompleta.")


@dataclass
class PendingFile:
    url: str
    paths: "LocalDownloadFilePaths"
    partial: Path
    entry: "RepoSibling"
    written: int


def _megabytes(size):
    if 0 < size < 1_000_000:
        return "<1 MB"
    return f"{size // 1_000_000:,} MB".replace(",", ".")


def _download_file(file, errors, progress, base, total, message):
    from filelock import FileLock

    paths, partial, entry = file.paths, file.partial, file.entry

    def report(status, offset=None):
        if offset is None:
            offset = _partial_size(partial)
        current = base + min(entry.size, offset)
        percent = current * 100 // total if total else 0
        progress(current, total, f"{status} · {_megabytes(current)} de {_megabytes(total)} ({percent}%)")

    with FileLock(paths.lock_path):
        if _valid_file(paths.file_path, entry):
            report(message, entry.size)
            return
        if _partial_size(partial) > entry.size:
            partial.unlink()
        for verification in range(2):
            _hub_request(lambda: _transfer(file.url, partial, entry.size, lambda offset: report(message, offset)),
                         errors, report, message, partial)
            report(f"Verificando {paths.file_path.name}")
            if _valid_file(partial, entry):
                partial.replace(paths.file_path)
                return
            partial.unlink(missing_ok=True)
            paths.file_path.unlink(missing_ok=True)
        raise RuntimeError(f"A verificação de {paths.file_path.name} falhou. Tente novamente.")


def download_models(progress):
    try:
        return _download_models(progress)
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            raise RuntimeError(_DISK_ERROR) from exc
        raise


def _download_models(progress):
    from huggingface_hub import HfApi, hf_hub_url
    from huggingface_hub._local_folder import get_local_download_paths

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    endpoint = HfApi().endpoint.rstrip("/")
    errors = _hub_errors()
    plans = []
    total = 0
    received = 0
    for name, repo, revision, files in MODELS:
        if installed_model(name):
            continue
        path = config.MODELS_DIR / name
        path.mkdir(exist_ok=True)
        info = _hub_request(
            lambda: _model_details(endpoint, repo, revision),
            errors, lambda message: progress(0, 0, message), f"Consultando arquivos de {name}.",
        )
        details = {item.rfilename: item for item in info.siblings}
        pending = {}
        for filename in files:
            entry = details[filename]
            if _valid_file(path / filename, entry):
                continue
            # Reutiliza as transferências iniciadas pelas versões anteriores do aplicativo.
            etag = entry.lfs.sha256 if entry.lfs else entry.blob_id
            paths = get_local_download_paths(path, filename)
            partial = paths.incomplete_path(etag)
            written = _partial_size(partial)
            if written > entry.size:
                written = 0
            url = hf_hub_url(repo, filename, revision=revision, endpoint=endpoint)
            pending[filename] = PendingFile(url, paths, partial, entry, written)
            total += entry.size
            received += written
        plans.append((name, path, revision, pending))
    if total - received > shutil.disk_usage(config.MODELS_DIR).free:
        raise RuntimeError(_DISK_ERROR)
    for name, path, revision, pending in plans:
        for filename, file in pending.items():
            base = received - file.written
            _download_file(file, errors, progress, base, total, f"Baixando {name} · {filename}")
            received = base + file.entry.size
        staged = path / ".ninecast-revision.tmp"
        staged.write_text(revision, encoding="ascii")
        staged.replace(path / ".ninecast-revision")
    return {"ready": True}
