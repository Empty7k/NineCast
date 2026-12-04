"""Rascunho e pontos de retomada privados do aplicativo local."""

import logging
import os
import tempfile
from pathlib import Path
from typing import Annotated

from filelock import FileLock
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError

import config
from services import library


MAX_POSITIONS = 256
MAX_BODY_BYTES = 6 * config.MAX_TEXT_CHARS + 512 * 1024
Filename = Annotated[str, Field(max_length=255), AfterValidator(library.validate_filename)]
Seconds = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(max_length=160)
    text: str = Field(max_length=config.MAX_TEXT_CHARS)


class StateUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    draft: Draft | None = None
    positions: dict[Filename, Seconds | None] = Field(default_factory=dict, max_length=MAX_POSITIONS)


class State(BaseModel):
    draft: Draft = Field(default_factory=lambda: Draft(title="", text=""))
    positions: dict[Filename, Seconds] = Field(default_factory=dict, max_length=MAX_POSITIONS)


def _state_path():
    return config.DATA_DIR / "ui" / "ui-state.json"


def _lock():
    # Diretório próprio para que o Windows também crie uma ACL privada.
    folder = _state_path().parent
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    return FileLock(folder / "ui-state.lock", mode=0o600)


def _read():
    try:
        data = _state_path().read_bytes()
    except FileNotFoundError:
        return State()
    try:
        return State.model_validate_json(data)
    except ValidationError:
        logging.getLogger(__name__).warning("Estado local inválido. Abrindo com o estado inicial.")
        return State()


def load():
    with _lock():
        return _read()


def _write(state):
    # NamedTemporaryFile cria um arquivo privado no mesmo volume do destino.
    path = _state_path()
    output = tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    staged = Path(output.name)
    try:
        with output:
            output.write(state.model_dump_json().encode("utf-8"))
            output.flush()
            os.fsync(output.fileno())
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def update(patch: StateUpdate):
    with _lock():
        state = _read()
        if patch.draft is not None:
            state.draft = patch.draft
        for filename, seconds in patch.positions.items():
            state.positions.pop(filename, None)
            if seconds:
                try:
                    library.episode_file(filename)
                except FileNotFoundError:
                    continue  # Uma gravação atrasada pode chegar após a exclusão.
                state.positions[filename] = seconds
        while len(state.positions) > MAX_POSITIONS:
            del state.positions[next(iter(state.positions))]
        _write(state)


def delete_episode(filename):
    with _lock():
        state = _read()
        if filename not in state.positions:
            return library.delete_episode(filename)
        seconds = state.positions.pop(filename)
        _write(state)
        try:
            return library.delete_episode(filename)
        except (ValueError, OSError):
            state.positions[filename] = seconds
            _write(state)
            raise
