"""API HTTP local do NineCast."""

import asyncio
import hmac
import json
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from api_work import router
import config
from services import library, qwen_tts, tts_catalog
from services.jobs import JobQueue


MAX_PDF_BYTES = 25 * 1024 * 1024


class TtsEngine(BaseModel):
    id: str
    available: bool
    label: str
    perfil: str
    velocidade_cpu: str
    ram_estimada: str
    licenca: str
    requires_cpml: bool
    requires_transcript: bool
    vantagens: str
    desvantagens: str
    recomendado_para: str


class TtsCatalog(BaseModel):
    default_engine: str
    engines: list[TtsEngine]


class Episode(BaseModel):
    filename: str
    title: str
    voice: str = ""
    size_mb: float
    created_at: str
    duration: str


class ExtractedScript(BaseModel):
    text: str


@asynccontextmanager
async def lifespan(_: FastAPI):
    jobs = JobQueue()
    try:
        yield {"pdf_slot": asyncio.Semaphore(1), "jobs": jobs}
    finally:
        jobs.close()


app = FastAPI(title="NineCast", lifespan=lifespan, openapi_url=None if config.DESKTOP else "/openapi.json")
if config.DESKTOP:
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1"])
app.include_router(router)


def session_matches(value):
    return bool(config.SESSION_TOKEN and hmac.compare_digest(value.encode("utf-8"), config.SESSION_TOKEN.encode("utf-8")))


@app.middleware("http")
async def local_session(request, call_next):
    path = request.url.path
    if path.startswith("/api/") and path != "/api/health":
        if config.DESKTOP and not session_matches(request.cookies.get("ninecast_session", "")):
            return JSONResponse({"detail": "Abra o NineCast pelo aplicativo instalado."}, status_code=401)
        origin = request.headers.get("origin")
        if request.method not in {"GET", "HEAD", "OPTIONS"} and origin and origin != f"{request.url.scheme}://{request.url.netloc}":
            return JSONResponse({"detail": "Origem da requisição não autorizada."}, status_code=403)
    response = await call_next(request)
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.get("/session/{token}", include_in_schema=False)
def start_session(token: str):
    if not config.DESKTOP or not session_matches(token):
        raise HTTPException(404)
    response = RedirectResponse("/", status_code=303)
    response.set_cookie("ninecast_session", token, httponly=True, samesite="strict")
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/tts/engines")
def list_tts_engines() -> TtsCatalog:
    default = config.TTS_ENGINE if config.TTS_ENGINE in tts_catalog.TTS_ENGINES else "xtts"
    return TtsCatalog(default_engine=default, engines=[
        TtsEngine(
            id=engine,
            available=engine != "qwen3_06b" or qwen_tts.is_available(),
            **tts_catalog.describe_tts_engine(engine),
        )
        for engine in tts_catalog.TTS_ENGINES
        if not config.DESKTOP or engine == "qwen3_06b"
    ])


@app.get("/api/episodes")
def list_episodes() -> list[Episode]:
    return [Episode.model_validate(episode) for episode in library.list_episodes()]


@app.post(
    "/api/scripts/extract-pdf",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/pdf": {"schema": {"type": "string", "format": "binary"}}},
        },
    },
    responses={
        413: {"description": "Arquivo acima do limite de 25 MiB."},
        415: {"description": "Tipo de conteúdo incompatível."},
        422: {"description": "PDF inválido ou sem texto extraível."},
    },
)
async def extract_pdf(request: Request) -> ExtractedScript:
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type != "application/pdf":
        raise HTTPException(status_code=415, detail="Envie o documento como application/pdf.")

    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_PDF_BYTES:
            raise HTTPException(status_code=413, detail="O PDF excede o limite de 25 MiB.")
        data.extend(chunk)

    async with request.state.pdf_slot:
        # PyMuPDF roda em um processo com sua própria entrada padrão.
        worker = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "services.content",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        )
        try:
            output, _ = await asyncio.wait_for(worker.communicate(bytes(data)), timeout=90)
        except TimeoutError as exc:
            raise HTTPException(504, "A extração do PDF excedeu o tempo de espera.") from exc
        finally:
            if worker.returncode is None:
                worker.kill()
                await worker.wait()
    if worker.returncode:
        raise HTTPException(500, "Não foi possível extrair o texto do PDF.")
    result = json.loads(output)
    if "error" in result:
        raise HTTPException(422, result["error"])
    return ExtractedScript(text=result["text"])


FRONTEND = config.BASE_DIR / "frontend"
app.mount("/assets", StaticFiles(directory=FRONTEND), name="assets")


@app.get("/", include_in_schema=False)
def show_app():
    return FileResponse(FRONTEND / "index.html", headers={
        "Cache-Control": "no-cache",
        "Content-Security-Policy": "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
    })
