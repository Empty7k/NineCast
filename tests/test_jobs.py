"""A fila publica somente saídas completas e encerra subprocessos."""

import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import config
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
        audio = self.podcasts / result.result["filename"]
        self.assertEqual(audio.read_bytes(), b"ID3 synthetic test")
        self.assertEqual(list(self.podcasts.glob("*.mp3")), [audio])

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
