"""Rotas para vozes, tarefas e reprodução de episódios."""

import tempfile
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool

import config
from services import library, model_setup, ui_state
from services.jobs import Job
from services.reference_audio import EXTENSIONS
from services.voice_profiles import validate_name


router = APIRouter(prefix="/api")
Engine = Literal["xtts", "qwen3_06b"]
AUDIO_LIMIT = 25 * 1024 * 1024


class Script(BaseModel):
    text: str = Field(min_length=1, max_length=config.MAX_TEXT_CHARS)


class EpisodeRequest(Script):
    engine: Engine
    name: str = Field(min_length=1, max_length=100)
    title: str = Field(default="", max_length=160)
    accept_license: bool = False


class ScriptRequest(Script):
    mode: Literal["didatico", "resumo"]
    model: str | None = Field(default=None, max_length=200)


class ImportRequest(BaseModel):
    source: str = Field(min_length=1, max_length=4096)


def _engine(engine):
    if config.DESKTOP and engine == "xtts":
        raise HTTPException(404, "Motor indisponível nesta distribuição.")
    if engine == "qwen3_06b":
        from services import qwen_tts

        return qwen_tts
    from services import voice

    return voice


def _ready_engine(engine, accept_license=False):
    service = _engine(engine)
    if engine == "qwen3_06b":
        if not service.is_available():
            raise HTTPException(409, f"Instale o Qwen3-TTS com {service.INSTALL_COMMAND}.")
        if config.DESKTOP and not all(model_setup.installed_model(name) for name, *_ in model_setup.MODELS):
            raise HTTPException(409, "Instale os modelos de voz antes de continuar.")
    elif not accept_license:
        raise HTTPException(422, "Confirme o aceite da licença CPML para usar o XTTS-v2.")
    return service


def _submit_uploads(request, kind, payload, files):
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    directory = tempfile.TemporaryDirectory(prefix=".voice-upload-", dir=config.DATA_DIR)
    try:
        paths = []
        for index, file in enumerate(files, 1):
            extension = Path(file.filename or "").suffix.lower()
            if extension not in EXTENSIONS:
                raise HTTPException(422, "Selecione amostras WAV, MP3, M4A, OGG ou OPUS.")
            with (Path(directory.name) / f"reference-{index}{extension}").open("wb") as output:
                copied = 0
                while chunk := file.file.read(1024 * 1024):
                    copied += len(chunk)
                    if copied > AUDIO_LIMIT:
                        raise HTTPException(413, "Cada amostra de áudio deve ter até 25 MiB.")
                    output.write(chunk)
                if not copied:
                    raise HTTPException(422, "Uma das amostras de áudio está vazia.")
                paths.append(output.name)
        return request.state.jobs.submit(kind, {**payload, "files": paths}, directory)
    except BaseException:
        directory.cleanup()
        raise


@router.get("/setup")
def setup_status():
    from services import qwen_tts

    ready = all(model_setup.installed_model(name) for name, *_ in model_setup.MODELS)
    return {"installed": bool(ready), "engine_available": qwen_tts.is_available(), "desktop": config.DESKTOP,
            "download_size_gb": model_setup.DOWNLOAD_SIZE_GB, "max_text_chars": config.MAX_TEXT_CHARS}


@router.post("/setup/models", status_code=202)
def start_setup(request: Request) -> Job:
    from services import qwen_tts

    if not qwen_tts.is_available():
        raise HTTPException(409, f"Instale o Qwen3-TTS com {qwen_tts.INSTALL_COMMAND}.")
    return request.state.jobs.submit("models", {}, reuse_active=True)


@router.post("/library/import", status_code=202)
def import_library(request: Request, payload: ImportRequest) -> Job:
    return request.state.jobs.submit("import", payload.model_dump())


@router.get("/tts/engines/{engine}/voices")
def list_voices(engine: Engine) -> list[str]:
    try:
        return _engine(engine).list_available_voices()
    except (ValueError, OSError) as exc:
        raise HTTPException(409, "Não foi possível abrir a biblioteca de vozes.") from exc


@router.post("/tts/engines/{engine}/voices", status_code=202)
def register_voice(
    request: Request, engine: Engine, files: Annotated[list[UploadFile], File()],
    name: Annotated[str, Form(max_length=100)], authorized: Annotated[bool, Form()],
    transcript: Annotated[str, Form(max_length=5000)] = "", accept_license: Annotated[bool, Form()] = False,
) -> Job:
    service = _ready_engine(engine, accept_license)
    try:
        validate_name(name)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if not authorized:
        raise HTTPException(422, "Confirme que você tem autorização para usar essa voz.")
    limit = 3 if engine == "qwen3_06b" else 5
    if not 1 <= len(files) <= limit:
        raise HTTPException(422, f"Selecione de 1 a {limit} amostras de áudio.")
    if name in service.list_available_voices():
        raise HTTPException(409, "Já existe uma voz com esse nome.")
    return _submit_uploads(request, "voice", {
        "engine": engine, "name": name, "transcript": transcript, "accept_license": accept_license,
    }, files)


@router.post("/tts/engines/qwen3_06b/transcribe", status_code=202)
def transcribe(request: Request, file: Annotated[UploadFile, File()], authorized: Annotated[bool, Form()]) -> Job:
    _ready_engine("qwen3_06b")
    if not authorized:
        raise HTTPException(422, "Confirme que você tem autorização para usar essa voz.")
    return _submit_uploads(request, "transcribe", {"engine": "qwen3_06b"}, [file])


@router.get("/tts/engines/qwen3_06b/voices/{name}/reference")
def voice_reference(name: str):
    from services import qwen_tts

    try:
        path = qwen_tts.reference_file(name)
    except (ValueError, FileNotFoundError, NotADirectoryError, PermissionError) as exc:
        raise HTTPException(404, "Referência de voz não encontrada.") from exc
    return FileResponse(path, media_type="audio/wav", headers={"Cache-Control": "no-store"})


@router.delete("/tts/engines/{engine}/voices/{name}", status_code=204)
def delete_voice(engine: Engine, name: str):
    try:
        _engine(engine).delete_voice(name)
    except (ValueError, FileNotFoundError, NotADirectoryError) as exc:
        raise HTTPException(404, "Voz não encontrada.") from exc
    except PermissionError as exc:
        raise HTTPException(409, "Feche a referência de áudio e tente excluir a voz novamente.") from exc
    return Response(status_code=204)


@router.post("/scripts/metrics")
def script_metrics(payload: Script, engine: Engine):
    from services import tts_text

    if config.DESKTOP and engine == "xtts":
        raise HTTPException(404, "Motor indisponível nesta distribuição.")
    words = len(payload.text.split())
    normalized = tts_text.normalize_text_for_tts(payload.text)
    maximum = config.QWEN_TTS_MAX_CHARS if engine == "qwen3_06b" else config.XTTS_MAX_CHARS
    return {"words": words, "chunks": len(tts_text.split_text_into_chunks(normalized, maximum)) if normalized.strip() else 0,
            "minutes": words / 150}


@router.post("/scripts/prepare", status_code=202)
def prepare_script(request: Request, payload: ScriptRequest) -> Job:
    return request.state.jobs.submit("script", payload.model_dump())


@router.post("/ollama/models", status_code=202)
def refresh_ollama_models(request: Request) -> Job:
    return request.state.jobs.submit("ollama_models", {})


@router.post("/jobs", status_code=202)
def create_episode(request: Request, payload: EpisodeRequest) -> Job:
    service = _ready_engine(payload.engine, payload.accept_license)
    if not payload.text.strip():
        raise HTTPException(422, "Escreva um texto para gerar o podcast.")
    if payload.name not in service.list_available_voices():
        raise HTTPException(422, "Cadastre e selecione uma voz do motor escolhido.")
    return request.state.jobs.submit("episode", payload.model_dump())


@router.get("/jobs/{job_id}")
def job_status(request: Request, job_id: str) -> Job:
    job = request.state.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Tarefa não encontrada.")
    return job


@router.get("/jobs")
def list_jobs(request: Request) -> list[Job]:
    return request.state.jobs.list()


@router.get("/state")
def get_state(response: Response) -> ui_state.State:
    response.headers["Cache-Control"] = "no-store"
    return ui_state.load()


@router.put("/state", status_code=204)
async def save_state(request: Request):
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > ui_state.MAX_BODY_BYTES:
            raise HTTPException(413, "O estado enviado excede o tamanho permitido.")
        data.extend(chunk)
    try:
        patch = ui_state.StateUpdate.model_validate_json(data)
    except ValidationError as exc:
        raise HTTPException(422, "Revise o tamanho do rascunho e as posições dos episódios.") from exc
    try:
        await run_in_threadpool(ui_state.update, patch)
    except ValueError as exc:
        raise HTTPException(422, "Estado ou nome de episódio inválido.") from exc
    return Response(status_code=204)


@router.post("/jobs/{job_id}/cancel")
def cancel_job(request: Request, job_id: str) -> Job:
    job = request.state.jobs.cancel(job_id)
    if job is None:
        raise HTTPException(404, "Tarefa não encontrada.")
    return job


@router.get("/episodes/{filename}/audio")
def episode_audio(filename: str, download: bool = False):
    try:
        path = library.episode_file(filename)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, "Episódio não encontrado.") from exc
    return FileResponse(path, media_type="audio/mpeg", filename=path.name,
                        content_disposition_type="attachment" if download else "inline")


@router.delete("/episodes/{filename}", status_code=204)
def delete_episode(filename: str):
    try:
        deleted = ui_state.delete_episode(filename)
    except ValueError as exc:
        raise HTTPException(404, "Episódio não encontrado.") from exc
    except PermissionError as exc:
        raise HTTPException(409, "Pare a reprodução antes de excluir o episódio.") from exc
    if not deleted:
        raise HTTPException(404, "Episódio não encontrado.")
    return Response(status_code=204)
