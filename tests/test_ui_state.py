import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import api
import config
from services import ui_state


class UiStateTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(config, "DATA_DIR", self.root))
        self.enterContext(patch.object(config, "PODCASTS_DIR", self.root / "episodes"))
        config.PODCASTS_DIR.mkdir()
        (config.PODCASTS_DIR / "ação.mp3").touch()
        self.client = self.enterContext(TestClient(api.app))

    def save(self, **patch):
        return self.client.put("/api/state", json=patch)

    def read(self):
        return self.client.get("/api/state").json()

    def test_state_survives_new_session_and_deletion_cleans_only_that_position(self):
        empty = {"title": "", "text": ""}
        self.assertEqual(self.read(), {"draft": empty, "positions": {}})
        draft = {"title": "Ação", "text": "Roteiro\n" * 500}
        with ThreadPoolExecutor(2) as pool:
            writes = [pool.submit(self.save, draft=draft), pool.submit(self.save, positions={"ação.mp3": 12.5})]
            self.assertEqual([task.result().status_code for task in writes], [204, 204])
        with TestClient(api.app) as reopened:
            self.assertEqual(reopened.get("/api/state").json(), {"draft": draft, "positions": {"ação.mp3": 12.5}})
        self.assertEqual(self.save(positions={"ação.mp3": None}).status_code, 204)
        self.assertEqual(self.read()["positions"], {})
        self.save(positions={"ação.mp3": 22})
        self.assertEqual(self.client.delete("/api/episodes/ação.mp3").status_code, 204)
        self.save(positions={"ação.mp3": 23})
        self.assertEqual(self.read(), {"draft": draft, "positions": {}})
        self.save(draft=empty)
        self.assertEqual(self.read()["draft"], empty)

    def test_invalid_or_oversized_updates_preserve_saved_draft(self):
        draft = {"title": "", "text": "Original"}
        self.save(draft=draft)
        for invalid in ({"draft": {"title": "a" * 161, "text": ""}},
                        {"draft": {"title": "", "text": "a" * (config.MAX_TEXT_CHARS + 1)}},
                        {"positions": {"../nome.mp3": 1}}, {"positions": {"ação.mp3": -1}},
                        {"positions": {"ação.mp3": "3"}}, {"positions": {"a.txt": 2}},
                        {"positions": {f"{i}.mp3": 1 for i in range(ui_state.MAX_POSITIONS + 1)}}):
            self.assertEqual(self.save(**invalid).status_code, 422)
        with patch.object(ui_state, "MAX_BODY_BYTES", 12):
            response = self.client.put("/api/state", content=iter([b" " * 8, b" " * 8]))
            self.assertEqual(response.status_code, 413)
        self.assertEqual(self.read(), {"draft": draft, "positions": {}})

    def test_corrupt_or_incompatible_state_allows_opening_and_deleting(self):
        path = ui_state._state_path()
        path.parent.mkdir()
        for data in (b"{", b'{"draft":{"title":"","text":"' + b"a" * (config.MAX_TEXT_CHARS + 1) + b'"}}'):
            path.write_bytes(data)
            (config.PODCASTS_DIR / "ação.mp3").touch()
            with self.assertLogs("services.ui_state", "WARNING"):
                self.assertEqual(self.read(), {"draft": {"title": "", "text": ""}, "positions": {}})
                self.assertEqual(self.client.delete("/api/episodes/ação.mp3").status_code, 204)

    def test_failed_atomic_replace_leaves_previous_private_file_intact(self):
        draft = {"title": "", "text": "Original"}
        self.save(draft=draft)
        path = self.root / "ui" / "ui-state.json"
        if os.name == "posix":
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        with patch.object(ui_state.os, "replace", side_effect=PermissionError()) as replace:
            with self.assertRaises(PermissionError):
                ui_state.update(ui_state.StateUpdate(draft=ui_state.Draft(title="", text="Novo")))
            source, destination = replace.call_args.args
            self.assertEqual((source.parent, source.suffix, destination), (path.parent, ".tmp", path))
        self.assertEqual(self.read()["draft"], draft)
        self.assertFalse(list(path.parent.glob("*.tmp")))

    def test_desktop_routes_require_session_and_reject_foreign_origin(self):
        with patch.object(config, "DESKTOP", True), patch.object(config, "SESSION_TOKEN", "local"):
            self.assertEqual(self.client.get("/api/state").status_code, 401)
            self.assertEqual(self.save(positions={}).status_code, 401)
            self.assertEqual(self.client.get("/api/jobs").status_code, 401)
            self.client.get("/session/local")
            response = self.client.put("/api/state", json={}, headers={"Origin": "https://example.com"})
            self.assertEqual(response.status_code, 403)

    def test_failed_deletion_preserves_the_episode_and_position(self):
        self.save(positions={"ação.mp3": 7})
        with patch.object(ui_state.library, "delete_episode", side_effect=PermissionError()):
            self.assertEqual(self.client.delete("/api/episodes/ação.mp3").status_code, 409)
        with patch.object(ui_state, "_write", side_effect=PermissionError()):
            with self.assertRaises(PermissionError):
                ui_state.delete_episode("ação.mp3")
        self.assertTrue((config.PODCASTS_DIR / "ação.mp3").exists())
        self.assertEqual(self.read()["positions"], {"ação.mp3": 7})
