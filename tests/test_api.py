"""Testes do contrato HTTP local sem baixar modelos."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf
from fastapi.testclient import TestClient

import api
import config
from services import library


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = self.enterContext(TestClient(api.app))

    def test_health_and_openapi(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})
        schema = self.client.get("/openapi.json").json()["paths"]
        upload = schema["/api/scripts/extract-pdf"]["post"]["requestBody"]["content"]
        self.assertEqual(upload["application/pdf"]["schema"]["format"], "binary")

    def test_catalog_lists_configured_default_and_engine_availability(self):
        from services import qwen_tts, voice

        with patch.object(config, "TTS_ENGINE", "qwen3_06b"), \
             patch.object(qwen_tts, "is_available", return_value=False), \
             patch.object(voice, "_get_model") as load_model:
            response = self.client.get("/api/tts/engines")

        self.assertEqual(response.status_code, 200)
        catalog = response.json()
        self.assertEqual(catalog["default_engine"], "qwen3_06b")
        engines = {engine["id"]: engine for engine in catalog["engines"]}
        self.assertTrue(engines["xtts"]["available"])
        self.assertTrue(engines["xtts"]["requires_cpml"])
        self.assertFalse(engines["qwen3_06b"]["available"])
        load_model.assert_not_called()

    def test_catalog_falls_back_to_xtts_for_unknown_setting(self):
        with patch.object(config, "TTS_ENGINE", "desconhecido"):
            response = self.client.get("/api/tts/engines")
        self.assertEqual(response.json()["default_engine"], "xtts")

    def test_lists_existing_episodes_without_absolute_paths(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(config, "PODCASTS_DIR", Path(directory)), \
             patch.object(library, "_probe_metadata", return_value={
                 "duration": "01:23", "title": "Episódio de Teste", "voice": "Clara",
             }):
            self.assertEqual(self.client.get("/api/episodes").json(), [])
            (config.PODCASTS_DIR / "episódio.mp3").write_bytes(b"ID3 test")
            (config.PODCASTS_DIR / "notas.txt").touch()
            response = self.client.get("/api/episodes")

        self.assertEqual(response.status_code, 200)
        episode, = response.json()
        self.assertEqual(set(episode), {"filename", "title", "voice", "size_mb", "created_at", "duration"})
        self.assertEqual(episode["filename"], "episódio.mp3")
        self.assertEqual(episode["title"], "Episódio de Teste")
        self.assertEqual(episode["voice"], "Clara")
        self.assertEqual(episode["duration"], "01:23")

    def test_extracts_text_from_an_actual_pdf(self):
        with pymupdf.open() as document:
            document.new_page().insert_text((72, 72), "Introdução à álgebra")
            data = document.tobytes()
        response = self.client.post("/api/scripts/extract-pdf", content=data,
                                    headers={"Content-Type": "application/pdf"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"text": "Introdução à álgebra"})

    def test_invalid_pdf_returns_a_friendly_error(self):
        response = self.client.post("/api/scripts/extract-pdf", content=b"invalido",
                                    headers={"Content-Type": "application/pdf"})
        self.assertEqual(response.status_code, 422)
        self.assertIn("corrompido", response.json()["detail"])

    def test_rejects_requests_with_the_wrong_content_type(self):
        response = self.client.post("/api/scripts/extract-pdf", json={"pdf": "text"})
        self.assertEqual(response.status_code, 415)

    def test_rejects_an_oversized_pdf(self):
        with patch.object(api, "MAX_PDF_BYTES", 4):
            response = self.client.post("/api/scripts/extract-pdf", content=b"12345",
                                        headers={"Content-Type": "application/pdf"})
        self.assertEqual(response.status_code, 413)

    def test_media_supports_range_download_and_delete(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(config, "DATA_DIR", Path(directory)), \
             patch.object(config, "PODCASTS_DIR", Path(directory)):
            (config.PODCASTS_DIR / "demo.mp3").write_bytes(b"0123456789")
            partial = self.client.get("/api/episodes/demo.mp3/audio", headers={"Range": "bytes=2-5"})
            self.assertEqual(partial.status_code, 206)
            self.assertEqual(partial.content, b"2345")
            self.assertEqual(self.client.get("/api/episodes/demo.mp3/audio?download=true").headers[
                "content-disposition"], 'attachment; filename="demo.mp3"')
            self.assertEqual(self.client.delete("/api/episodes/demo.mp3").status_code, 204)
            self.assertEqual(self.client.get("/api/episodes/demo.mp3/audio").status_code, 404)

    def test_desktop_requires_session_and_accepts_the_bootstrap_cookie(self):
        with patch.object(config, "DESKTOP", True), patch.object(config, "SESSION_TOKEN", "test-session"):
            self.assertEqual(self.client.get("/api/episodes").status_code, 401)
            self.assertEqual(self.client.get("/session/wrong").status_code, 404)
            self.assertEqual(self.client.get("/session/test-session").status_code, 200)
            self.assertEqual(self.client.get("/api/episodes").status_code, 200)
            self.assertEqual(self.client.post("/api/setup/models", headers={"Origin": "https://example.com"}).status_code, 403)
