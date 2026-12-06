"""Fila local de tarefas que podem ser canceladas durante a execução."""

import json
import os
import queue
import sys
import tempfile
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from threading import Lock, Thread
from uuid import uuid4

import config
from services import library
from services.process_tree import ProcessTree


@dataclass
class Job:
    id: str
    kind: str
    status: str = "queued"
    current: int = 0
    total: int = 0
    message: str = "Na fila"
    result: dict | None = None
    error: str | None = None


class JobQueue:
    def __init__(self, command=None):
        self._command = command or [sys.executable, "-u", "-m", "services.job_worker"]
        self._lock = Lock()
        self._jobs: dict[str, Job] = {}
        self._pending = queue.Queue()
        self._active = None
        self._closed = False
        self._thread = Thread(target=self._run_queue, daemon=True)
        self._thread.start()

    def submit(self, kind, payload, uploads=None, *, reuse_active=False):
        with self._lock:
            if self._closed:
                raise RuntimeError("A fila está encerrando.")
            if reuse_active:
                for existing in reversed(self._jobs.values()):
                    if existing.kind == kind and existing.status in {"queued", "running"}:
                        return self._copy(existing)
            job = Job(uuid4().hex, kind)
            self._jobs[job.id] = job
            self._pending.put((job, payload, uploads))
            return self._copy(job)

    @staticmethod
    def _copy(job):
        return deepcopy(job)

    def list(self):
        with self._lock:
            recent = []
            finished = 0
            for job in reversed(self._jobs.values()):
                if job.status not in {"queued", "running"}:
                    if finished >= 6:
                        continue
                    finished += 1
                recent.append(self._copy(job))
            return recent[::-1]

    def get(self, job_id):
        with self._lock:
            job = self._jobs.get(job_id)
            return self._copy(job) if job else None

    def cancel(self, job_id):
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            self._cancel(job)
            return self._copy(job)

    def _cancel(self, job):
        if job.status in {"queued", "running"}:
            if self._active is not None and self._active[0] is job:
                self._active[1].kill()
            job.status = "cancelled"
            job.message = "Cancelado"

    def close(self):
        with self._lock:
            self._closed = True
            for job in self._jobs.values():
                self._cancel(job)
            self._pending.put(None)
        self._thread.join()

    def _run_queue(self):
        while (item := self._pending.get()) is not None:
            job, payload, uploads = item
            try:
                self._run_job(job, payload)
            except Exception as exc:
                with self._lock:
                    if job.status != "cancelled":
                        job.status = "failed"
                        job.message = "Falha na tarefa"
                        job.error = str(exc) or "Falha ao executar a tarefa."
            finally:
                if uploads is not None:
                    uploads.cleanup()

    def _run_job(self, job, payload):
        with self._lock:
            if job.status == "cancelled":
                return
            job.status = "running"
            job.message = "Preparando"

        config.PODCASTS_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".ninecast_job_", dir=config.PODCASTS_DIR) as work:
            with self._lock:
                if job.status == "cancelled":
                    return
                tree = ProcessTree(self._command)
                self._active = (job, tree)
            try:
                result = self._communicate(job, tree.process, {**payload, "kind": job.kind, "work": work})
                with self._lock:
                    if job.status != "cancelled":
                        if job.kind == "episode":
                            title = result.pop("title", None)
                            slug = result.pop("slug", None)
                            filename = library.publish_episode(
                                Path(work) / "episode.mp3",
                                title if title is not None else slug,
                                config.PODCASTS_DIR,
                            )
                            result["filename"] = filename
                        job.result = result
                        job.status = "succeeded"
                        job.message = "Concluído"
            finally:
                with self._lock:
                    self._active = None
                tree.close()

    def _communicate(self, job, process, payload):
        with process.stdin:
            process.stdin.write(json.dumps(payload))
        result = None
        error = None
        for line in process.stdout:
            event = json.loads(line)
            if "result" in event:
                result = event["result"]
            elif "error" in event:
                error = event["error"]
            else:
                with self._lock:
                    if job.status == "running":
                        job.current = event["current"]
                        job.total = event["total"]
                        job.message = event["message"]
        if process.wait() or result is None:
            raise RuntimeError(error or "O processo terminou antes de concluir a tarefa.")
        return result
