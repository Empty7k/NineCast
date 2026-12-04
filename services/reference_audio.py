"""Prepara os uploads de referência no diretório temporário da tarefa."""

import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path


_DEMUXERS = {".mp3": "mp3", ".m4a": "mov", ".ogg": "ogg", ".opus": "ogg"}
EXTENSIONS = {".wav", *_DEMUXERS}


@contextmanager
def wav_references(files, work):
    with tempfile.TemporaryDirectory(prefix="referencias-", dir=work) as temporary:
        references = []
        for index, file in enumerate(files):
            source = Path(file)
            extension = source.suffix.lower()
            if extension == ".wav":
                references.append(source)
                continue
            if extension not in _DEMUXERS:
                raise ValueError("Selecione amostras WAV, MP3, M4A, OGG ou OPUS.")
            output = Path(temporary) / f"{index}.wav"
            try:
                subprocess.run([
                    "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror",
                    "-protocol_whitelist", "file", "-f", _DEMUXERS[extension], "-i", str(source),
                    "-map", "0:a:0", "-vn", "-sn", "-dn", "-ac", "1", "-c:a", "pcm_s16le", str(output),
                ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except FileNotFoundError as exc:
                raise RuntimeError("FFmpeg indisponível. Confira a instalação do NineCast para converter esta amostra.") from exc
            except subprocess.CalledProcessError as exc:
                raise ValueError("Não foi possível ler a amostra. Confira se o arquivo contém áudio e está íntegro.") from exc
            references.append(output)
        yield references
