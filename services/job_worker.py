"""Executa uma tarefa enviada pela fila e envia eventos JSON pelo stdout."""

import json
import os
import sys
from pathlib import Path


def run_job(job, progress):
    kind = job["kind"]
    if kind == "models":
        from services.model_setup import download_models

        return download_models(progress)
    if kind == "import":
        from services.data_import import import_library

        return import_library(Path(job["source"]), progress)
    if kind in {"script", "ollama_models"}:
        from services import llm

        if kind == "ollama_models":
            return {"models": llm.list_local_models(start_server=True)}
        return llm.generate_study_script(job["text"], job["mode"], job["model"], progress)

    from services import audio, qwen_tts, voice

    uses_qwen = job["engine"] == "qwen3_06b"
    voice_service = qwen_tts if uses_qwen else voice
    if not uses_qwen and not job.get("accept_license"):
        raise ValueError("Confirme o aceite da licença CPML para usar o XTTS-v2.")
    if not uses_qwen:
        os.environ["COQUI_TOS_AGREED"] = "1"
    if uses_qwen and not qwen_tts.is_available():
        raise RuntimeError(f"Qwen3-TTS indisponível. Execute {qwen_tts.INSTALL_COMMAND}.")
    if kind in {"voice", "transcribe"}:
        from services.reference_audio import wav_references

        if kind == "voice" and job["name"] in voice_service.list_available_voices():
            raise ValueError("Já existe uma voz com esse nome.")
        with wav_references(job["files"], job["work"]) as paths:
            if kind == "transcribe":
                return {"text": qwen_tts.transcribe_reference(paths[0])}
            if uses_qwen:
                transcript = qwen_tts.register_voice(job["name"], paths, job["transcript"])
                return {"name": job["name"], "transcript": transcript}
            voice.get_or_create_voice_latents(job["name"], paths)
            return {"name": job["name"]}
    if kind == "episode":
        from services import library

        if job["name"] not in voice_service.list_available_voices():
            raise ValueError("Cadastre e selecione uma voz do motor escolhido.")
        title = (job["title"] or "").strip() or library.default_episode_title()
        result = audio.generate_podcast(
            job["text"], job["name"], Path(job["work"]) / "episode.mp3", progress,
            episode_title=title, engine=job["engine"],
        )
        del result["output_path"]
        result["title"] = title
        return result
    raise ValueError("Tipo de tarefa desconhecido.")


def main():
    # Bibliotecas de síntese também escrevem em stdout. O protocolo tem seu próprio descritor.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as channel:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

        def emit(event):
            print(json.dumps(event), file=channel, flush=True)

        def progress(current, total, message="Processando"):
            emit({"current": current, "total": total, "message": message})

        try:
            emit({"result": run_job(json.load(sys.stdin), progress)})
        except MemoryError:
            emit({"error": "Memória insuficiente para executar a tarefa."})
            return 1
        except (ValueError, OSError, RuntimeError) as exc:
            emit({"error": str(exc)})
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
