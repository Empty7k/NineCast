"""Prepara os recursos instaláveis do NineCast no sistema de compilação."""

import hashlib
import os
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from functools import partial
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent.parent
TAURI = ROOT / "src-tauri"
PYTHON = "3.12.16"
WINDOWS = os.name == "nt"
MAX_RUNTIME_PATH = 145
MAX_INSTALL_DIR = 100  # Também definido em src-tauri/nsis/install-path.nsh.
WINDOWS_PATH_LIMIT = 255  # Limite de segurança exclusivo, antes do MAX_PATH.
PACKED_IMPORTS = """
import certifi, fastapi, filelock, gradio, librosa, pymupdf, soundfile, torch, torchaudio
import qwen_tts
from qwen_tts import Qwen3TTSModel
from faster_whisper import WhisperModel
from scipy import signal
from torchaudio.functional import highpass_biquad, resample
audio = highpass_biquad(torch.zeros(80), 8000, 80)
assert resample(audio, 8000, 16000).shape == (160,)
"""
FFMPEG_RELEASE = "autobuild-2026-12-02-15-56"
FFMPEG = (
    ("ffmpeg-n8.1.4-win64-lgpl-8.1.zip", "d4ca52e4afaf52a2714c53dcc7531cf48d6800263c22fc8c88aeaff7b745ebae")
    if WINDOWS else
    ("ffmpeg-n8.1.4-linux64-lgpl-8.1.tar.xz", "ec56679fa54ada2d798e059e5daa1cdd569ab2d40a4b38ce96794abcc13b02f5")
)


def omit_build_files(directory, names, *, installed):
    relative = Path(directory).relative_to(installed)
    if any(part.endswith(".dist-info") for part in relative.parts):
        return set()
    ignored = {"__pycache__"}
    if relative == Path("torch"):
        ignored.update({"include", "share", "test"})
    if relative == Path("torch/lib"):
        # As bibliotecas estáticas servem para compilar extensões.
        ignored.update(name for name in names if name.endswith((".lib", ".a")))
    if not WINDOWS and relative == Path("torchaudio/lib"):
        # O app usa SoundFile para WAV e o executável FFmpeg para MP3.
        ignored.update({"_torchaudio_sox.so", "libtorchaudio_sox.so"})
    if not WINDOWS and relative == Path("torio/lib"):
        ignored.update(name for name in names if name.endswith(".so"))
    if relative == Path("gradio"):
        ignored.update({"test", "test_data"})
    if relative == Path("gradio/templates"):
        # Gradio importa o módulo templates, mas o NineCast não serve a interface dele.
        ignored.update({"frontend", "node"})
    return ignored.intersection(name for name in names if not name.endswith(".dist-info"))


def check_runtime_paths(runtime):
    # Mede o caminho distribuído, incluindo "runtime/", em unidades UTF-16 do Windows.
    paths = (path.relative_to(runtime.parent).as_posix() for path in runtime.rglob("*"))
    length, longest = max(((len(path.encode("utf-16-le")) // 2, path) for path in paths),
                          default=(len(runtime.name), runtime.name))
    print(f"Maior caminho relativo do runtime ({length} caracteres): {longest}", flush=True)
    if WINDOWS:
        margin = WINDOWS_PATH_LIMIT - 2 - length
        print(f"Pasta de instalação: até {margin} caracteres para este runtime. "
              f"O instalador permite até {MAX_INSTALL_DIR}.", flush=True)
        if length > MAX_RUNTIME_PATH or margin < MAX_INSTALL_DIR:
            raise RuntimeError(f"Caminho relativo excede o teto seguro de {MAX_RUNTIME_PATH} caracteres "
                               f"para o instalador Windows ({length}): {longest}")


def smoke_test_python(target):
    packed_python = target / ("python.exe" if WINDOWS else "bin/python3.12")
    # Não adicione ao instalador caches de bytecode gerados por esta verificação.
    subprocess.run([str(packed_python), "-I", "-B", "-c", PACKED_IMPORTS], check=True)


def stage_python(target, work):
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("Instale uv para preparar o pacote desktop.")
    find = [uv, "python", "find", "--system", "--managed-python", PYTHON]
    found = subprocess.run(find, capture_output=True, text=True)
    if found.returncode:
        subprocess.run([uv, "python", "install", "--no-bin", PYTHON], check=True)
        found = subprocess.run(find, check=True, capture_output=True, text=True)
    binary = Path(found.stdout.strip())
    standalone = binary.parent if WINDOWS else binary.parent.parent
    if (standalone / "pyvenv.cfg").exists():
        raise RuntimeError("Selecione uma instalação gerenciada do Python para o pacote.")
    shutil.copytree(standalone, target, symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))
    environment = work / "venv"
    subprocess.run([uv, "sync", "--locked", "--project", str(ROOT / "desktop"), "--python", str(binary)],
                   env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(environment)}, check=True)
    packages = Path("Lib/site-packages" if WINDOWS else "lib/python3.12/site-packages")
    installed = environment / packages

    shutil.copytree(installed, target / packages, dirs_exist_ok=True,
                    ignore=partial(omit_build_files, installed=installed))
    smoke_test_python(target)


def stage_ffmpeg(target, work):
    filename, digest = FFMPEG
    archive = work / filename
    url = f"https://github.com/BtbN/FFmpeg-Builds/releases/download/{FFMPEG_RELEASE}/{filename}"
    with urlopen(url, timeout=60) as response, archive.open("wb") as output:
        shutil.copyfileobj(response, output)
    with archive.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != digest:
            raise RuntimeError("O hash do build de FFmpeg não confere.")
    unpacked = work / "ffmpeg"
    if WINDOWS:
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(unpacked)
    else:
        with tarfile.open(archive) as bundle:
            bundle.extractall(unpacked, filter="data")
    name = "ffmpeg.exe" if WINDOWS else "ffmpeg"
    build = next(unpacked.glob("*/bin/" + name)).parent.parent
    shutil.copytree(build, target)
    encoders = subprocess.check_output([str(target / "bin" / name), "-hide_banner", "-encoders"], text=True)
    if "libmp3lame" not in encoders:
        raise RuntimeError("O FFmpeg empacotado precisa incluir o codificador libmp3lame.")


def main():
    destination = TAURI / "runtime"
    if destination.exists():
        raise FileExistsError(f"Remova o staging anterior em {destination} para compilar de novo.")
    with tempfile.TemporaryDirectory(prefix="stage-", dir=TAURI) as temporary:
        work = Path(temporary)
        runtime = work / "runtime"
        runtime.mkdir()
        stage_python(runtime / "python", work)
        stage_ffmpeg(runtime / "ffmpeg", work)
        backend = runtime / "backend"
        backend.mkdir()
        for name in ("api.py", "api_work.py", "config.py", "desktop_server.py"):
            shutil.copy2(ROOT / name, backend / name)
        for name in ("services", "frontend"):
            shutil.copytree(ROOT / name, backend / name, ignore=shutil.ignore_patterns("__pycache__"))
        for name in ("LICENSE", "NOTICE.md"):
            shutil.copy2(ROOT / name, runtime / name)
        check_runtime_paths(runtime)
        runtime.rename(destination)


if __name__ == "__main__":
    main()
