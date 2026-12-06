"""A fila publica somente saídas completas e encerra subprocessos."""

import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import config
import api
from fastapi.testclient import TestClient
from services.jobs import JobQueue


WORKER = r"""
import json, subprocess, sys, time
from pathlib import Path
job = json.load(sys.stdin)
work = Path(job['work'])
(work / 'episode.mp3').write_bytes(b'ID3 synthetic test')
if job.get('slow'):
    child = subprocess.Popen([sys.executable, '-c', 'import time; from pathlib import Path; import sys; time.sleep(1.5); Path(sys.argv[1]).touch()', job['sentinel']])
    print(json.dumps({'current': 1, 'total': 2, 'message': 'Sintetizando'}), flush=True)
    child.wait()
    time.sleep(30)
elif job.get('fail'):
    print(json.dumps({'error': 'Falhou'}), flush=True)
    sys.exit(1)
print(json.dumps({'result': {'slug': 'teste'}}), flush=True)
"""


class JobTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(directory)
        self.podcasts = self.root / "podcasts"
        self.enterContext(patch.object(config, "PODCASTS_DIR", self.podcasts))
        self.queue = JobQueue([sys.executable, "-u", "-c", WORKER])
        self.addCleanup(self.queue.close)

    def wait_job(self, job, predicate):
        for _ in range(120):
            state = self.queue.get(job.id)
            if predicate(state):
                return state
            time.sleep(.05)
        self.fail(f"A tarefa não chegou ao estado esperado: {state}")

    def test_success_publishes_one_file_after_the_worker_finishes(self):
        job = self.queue.submit("episode", {})
        result = self.wait_job(job, lambda state: state.status == "succeeded")
        self.assertEqual(result.result["filename"], "teste.mp3")
        audio = self.podcasts / result.result["filename"]
        self.assertEqual(audio.read_bytes(), b"ID3 synthetic test")
        self.assertEqual(list(self.podcasts.glob("*.mp3")), [audio])
        second = self.wait_job(self.queue.submit("episode", {}), lambda state: state.status == "succeeded")
        self.assertEqual(second.result["filename"], "teste (2).mp3")

    def test_api_lists_recent_finished_and_all_active_jobs_as_snapshots(self):
        completed = [self.queue.submit("episode", {}) for _ in range(7)]
        self.wait_job(completed[-1], lambda job: job.status == "succeeded")
        active = self.queue.submit("episode", {"slow": True, "sentinel": str(self.root / "child")})
        self.wait_job(active, lambda job: job.current == 1)
        queued = self.queue.submit("episode", {})
        self.queue.list()[0].result.clear()
        with patch.object(api, "JobQueue", return_value=self.queue), TestClient(api.app) as client:
            response = client.get("/api/jobs")
            self.assertEqual(response.status_code, 200)
            rows = response.json()
            self.assertEqual([row["id"] for row in rows], [job.id for job in [*completed[1:], active, queued]])
            self.assertIn("filename", rows[0]["result"])
            self.assertEqual([row["status"] for row in rows[-2:]], ["running", "queued"])

    def test_cancel_kills_descendants_and_skips_pending_jobs(self):
        sentinel = self.root / "child-survived"
        job = self.queue.submit("episode", {"slow": True, "sentinel": str(sentinel)})
        self.wait_job(job, lambda state: state.current == 1)
        queued = self.queue.submit("episode", {})
        self.assertEqual(queued.status, "queued")
        self.assertEqual(self.queue.cancel(queued.id).status, "cancelled")
        self.assertEqual(self.queue.cancel(job.id).status, "cancelled")
        self.assertEqual(list(self.podcasts.glob("*.mp3")), [])
        time.sleep(1.6)
        self.assertFalse(sentinel.exists())
        self.assertEqual(list(self.podcasts.iterdir()), [])

    def test_failure_does_not_publish_partial_audio(self):
        job = self.queue.submit("episode", {"fail": True})
        result = self.wait_job(job, lambda state: state.status == "failed")
        self.assertEqual(result.error, "Falhou")
        self.assertEqual(list(self.podcasts.glob("*.mp3")), [])

    def test_models_job_is_reused_and_can_be_cancelled_during_backoff(self):
        worker = """
import json, sys
from pathlib import Path
from unittest.mock import patch
from services import model_setup

job = json.load(sys.stdin)
if job["kind"] == "models":
    def progress(current, total, message):
        print(json.dumps({"current": current, "total": total, "message": message}), flush=True)
    with patch.object(model_setup.config, "MODELS_DIR", Path(job["models"])), \\
         patch.object(model_setup, "_model_details", side_effect=ConnectionError()), \\
         patch.object(model_setup, "_RETRY_DELAYS", (30,)):
        model_setup.download_models(progress)
else:
    print(json.dumps({"result": {}}), flush=True)
"""
        self.queue = JobQueue([sys.executable, "-u", "-c", worker])
        self.addCleanup(self.queue.close)
        models = self.root / "models"
        job = self.queue.submit("models", {"models": str(models)}, reuse_active=True)
        self.assertEqual(self.queue.submit("models", {}, reuse_active=True).id, job.id)
        self.wait_job(job, lambda state: "Nova tentativa em 30 s" in state.message)
        self.assertEqual(self.queue.submit("models", {}, reuse_active=True).id, job.id)

        self.assertEqual(self.queue.cancel(job.id).status, "cancelled")
        following = self.queue.submit("import", {})
        self.wait_job(following, lambda state: state.status == "succeeded")
        self.assertFalse(list(models.rglob(".ninecast-revision")))
