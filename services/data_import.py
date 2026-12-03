"""Importação de arquivos da biblioteca da v0.5.0 para o diretório atual."""

import os
import shutil
import tempfile
from pathlib import Path

import config


def import_library(source: Path, progress):
    if not source.is_absolute() or not source.is_dir():
        raise ValueError("Informe o caminho completo da antiga pasta data.")
    if source.resolve() == config.DATA_DIR.resolve():
        raise ValueError("A pasta informada já é a biblioteca atual.")
    config.ensure_directories()
    files = [(path, config.PODCASTS_DIR / path.name) for path in (source / "podcasts").glob("*")
             if path.is_file() and not path.is_symlink() and path.suffix.lower() == ".mp3"]
    if not config.DESKTOP:
        files.extend((path, config.VOICES_DIR / path.name) for path in (source / "voices").glob("*.latents.pt")
                     if path.is_file() and not path.is_symlink())
    directories = []
    voices = source / "voices" / "qwen"
    for path in voices.iterdir() if voices.is_dir() else ():
        if path.name.startswith(".") or path.is_symlink() or not path.is_dir() or path.is_junction():
            continue
        names = {item.name for item in path.iterdir() if item.is_file() and not item.is_symlink()}
        if {"profile.json", "reference.wav"} <= names:
            directories.append((path, config.VOICES_DIR / "qwen" / path.name))

    imported = skipped = 0
    items = files + directories
    for position, (path, target) in enumerate(items, 1):
        if target.exists() or target.is_symlink():
            skipped += 1
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".import-", dir=target.parent) as temporary:
                staged = Path(temporary) / "item"
                if path.is_file():
                    shutil.copy2(path, staged)
                    if not target.exists() and not target.is_symlink():
                        os.replace(staged, target)
                        imported += 1
                    else:
                        skipped += 1
                else:
                    staged.mkdir()
                    for name in ("reference.wav", "profile.json", "extra_01.wav", "extra_02.wav"):
                        reference = path / name
                        if reference.is_file() and not reference.is_symlink():
                            shutil.copy2(reference, staged / name)
                    if not target.exists() and not target.is_symlink():
                        staged.rename(target)
                        imported += 1
                    else:
                        skipped += 1
        progress(position, len(items), "Importando biblioteca")
    return {"imported": imported, "skipped": skipped}
