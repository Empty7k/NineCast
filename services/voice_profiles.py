"""Nomes e caminhos locais dos perfis compartilhados pelos motores."""

from pathlib import Path, PureWindowsPath

import config


def validate_name(name: str):
    if (not isinstance(name, str) or not name or name != name.strip()
            or name.startswith(".") or name.endswith(".") or len(name.encode("utf-8")) > 255
            or any(c in '<>:"/\\|?*' or ord(c) < 32 for c in name)
            or PureWindowsPath(name).is_reserved()):
        raise ValueError("Informe um nome de voz válido, sem caracteres reservados.")


def is_link(path: Path):
    return path.is_symlink() or path.is_junction()


def voices_dir():
    if is_link(config.VOICES_DIR):
        raise ValueError("O diretório de vozes não pode ser um link.")
    return config.VOICES_DIR
