"""Gestão de perfis e importação de referências, isoladas da biblioteca do usuário."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import soundfile as sf
from fastapi.testclient import TestClient

import api
import api_work
import config
from services import job_worker, qwen_tts, voice
from services.reference_audio import wav_references


class VoiceManagementTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.voices = self.root / "voices"
        self.enterContext(patch.object(config, "VOICES_DIR", self.voices))
        self.enterContext(patch.object(config, "DATA_DIR", self.root))
        self.enterContext(patch.object(config, "MODELS_DIR", self.root / "models"))
        self.enterContext(patch.object(config, "PODCASTS_DIR", self.root / "podcasts"))
        self.enterContext(patch.object(config, "DESKTOP", False))
        self.client = self.enterContext(TestClient(api.app))
        self.profile = self.voices / "qwen" / "Voz A"
        self.profile.mkdir(parents=True)
        (self.profile / "profile.json").write_text("{}")
        (self.profile / "reference.wav").write_bytes(b"wave fixture")
        self.cache = self.voices / "Voz A.latents.pt"
        self.cache.write_bytes(b"latentes")
        self.qwen = "/api/tts/engines/qwen3_06b/voices"
        self.xtts = "/api/tts/engines/xtts/voices"

    def test_preview_and_delete_only_the_selected_engine_profile(self):
        reference = self.client.get(self.qwen + "/Voz A/reference")
        self.assertEqual((reference.status_code, reference.headers["content-type"], reference.content),
                         (200, "audio/wav", b"wave fixture"))
        self.assertEqual(self.client.get(self.xtts + "/Voz A/reference").status_code, 404)
        self.assertEqual(self.client.delete(self.qwen + "/Voz A").status_code, 204)
        self.assertFalse(self.profile.exists())
        self.assertTrue(self.cache.exists())
        self.assertEqual(self.client.delete(self.xtts + "/Voz A").status_code, 204)
        self.assertFalse(self.cache.exists())
        for name in ("Voz A", ".oculta", "CON", "voz:1"):
            self.assertEqual(self.client.get(self.qwen + f"/{name}/reference").status_code, 404)
            for engine in (self.qwen, self.xtts):
                self.assertEqual(self.client.delete(engine + "/" + name).status_code, 404)

    def test_locked_files_return_conflict_and_preserve_profile(self):
        original = Path.rename

        def locked(path, target):
            if path == self.profile / "reference.wav":
                raise PermissionError()
            return original(path, target)

        with patch.object(Path, "rename", locked):
            self.assertEqual(self.client.delete(self.qwen + "/Voz A").status_code, 409)
        with patch.object(Path, "unlink", side_effect=PermissionError()):
            self.assertEqual(self.client.delete(self.xtts + "/Voz A").status_code, 409)
        if os.name == "nt":
            with (self.profile / "reference.wav").open("rb"), self.cache.open("rb"):
                for engine in (self.qwen, self.xtts):
                    self.assertEqual(self.client.delete(engine + "/Voz A").status_code, 409)
        self.assertEqual(self.client.get(self.qwen + "/Voz A/reference").status_code, 200)
        self.assertTrue(self.cache.is_file())

    def test_profile_directory_link_is_refused_including_windows_junction(self):
        linked = self.profile.parent / "Atalho"
        if os.name == "nt":
            # A API do Windows permite criar junctions sem privilégios de administrador.
            import _winapi
            _winapi.CreateJunction(str(self.profile), str(linked))
        else:
            linked.symlink_to(self.profile, target_is_directory=True)
        self.assertEqual(self.client.get(self.qwen + "/Atalho/reference").status_code, 404)
        self.assertEqual(self.client.delete(self.qwen + "/Atalho").status_code, 404)
        self.assertTrue((self.profile / "reference.wav").exists())

    def test_file_symlinks_are_refused_and_targets_survive(self):
        outside = self.root / "outra-amostra"
        outside.write_bytes(b"original")
        for file in (self.profile / "reference.wav", self.cache):
            file.unlink()
            try:
                file.symlink_to(outside)
            except OSError as exc:
                if getattr(exc, "winerror", None) == 1314:
                    self.skipTest("Windows sem permissão para criar symlinks de arquivos.")
                raise
        self.assertEqual(self.client.get(self.qwen + "/Voz A/reference").status_code, 404)
        for engine in (self.qwen, self.xtts):
            self.assertEqual(self.client.delete(engine + "/Voz A").status_code, 404)
        self.assertEqual(outside.read_bytes(), b"original")

    def test_invalid_uploads_leave_no_staging_directory(self):
        with patch.object(qwen_tts, "is_available", return_value=True), patch.object(api_work, "AUDIO_LIMIT", 3):
            for filename, content, status in (("a.flac", b"x", 422), ("a.MP3", b"", 422), ("a.ogg", b"1234", 413)):
                response = self.client.post(self.qwen, data={"name": "Nova", "authorized": "true"},
                                            files={"files": (filename, content)})
                self.assertEqual(response.status_code, status)
                self.assertFalse(list(self.root.glob(".voice-upload-*")))

    @unittest.skipUnless(shutil.which("ffmpeg"), "Requer FFmpeg.")
    def test_real_audio_conversion_in_registration_and_transcription(self):
        work = self.root / "work"
        work.mkdir()

        def inspect(path):
            info = sf.info(path)
            self.assertEqual((info.format, info.subtype, info.channels), ("WAV", "PCM_16", 1))
            self.assertGreater(info.frames, 0)
            self.assertTrue(path.is_relative_to(work))

        for extension, codec in (("mp3", "libmp3lame"), ("ogg", "libvorbis"), ("m4a", "aac"), ("opus", "libopus")):
            source = self.root / f"amostra.{extension}"
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                            "sine=frequency=330:duration=1", "-ac", "2", "-c:a", codec, str(source)], check=True)
            job = {"engine": "qwen3_06b", "name": extension, "work": str(work), "files": [str(source)],
                   "transcript": "Texto da amostra."}
            with self.subTest(extension=extension), patch.object(qwen_tts, "is_available", return_value=True), \
                 patch.object(qwen_tts, "transcribe_reference", side_effect=inspect) as transcribe:
                job_worker.run_job({**job, "kind": "transcribe"}, None)
                self.assertFalse(transcribe.call_args.args[0].exists())
                result = job_worker.run_job({**job, "kind": "voice"}, None)
                self.assertEqual(result["name"], extension)
                self.assertTrue(qwen_tts.reference_file(extension).is_file())
            with patch.object(voice, "get_or_create_voice_latents", side_effect=lambda name, paths: inspect(paths[0])), \
                 patch.dict(os.environ):
                job_worker.run_job({**job, "engine": "xtts", "accept_license": True, "kind": "voice"}, None)
            self.assertEqual(list(work.iterdir()), [])

    def test_unreadable_audio_does_not_publish_profile_or_keep_converted_files(self):
        source = self.root / "ruim.ogg"
        source.write_bytes(b"invalido")
        work = self.root / "work"
        work.mkdir()
        with patch("services.reference_audio.subprocess.run", side_effect=FileNotFoundError()), \
             self.assertRaisesRegex(RuntimeError, "FFmpeg indisponível"):
            with wav_references([source], work):
                self.fail("Conversão deveria falhar")
        if shutil.which("ffmpeg"):
            with patch.object(qwen_tts, "is_available", return_value=True), self.assertRaisesRegex(ValueError, "contém áudio"):
                job_worker.run_job({"kind": "voice", "engine": "qwen3_06b", "name": "Ruim", "files": [str(source)],
                                    "work": str(work), "transcript": "Texto"}, None)
        self.assertFalse((self.profile.parent / "Ruim").exists())
        self.assertEqual(list(work.iterdir()), [])
