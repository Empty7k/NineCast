from datetime import datetime
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import config
from services import library


class LibraryTests(unittest.TestCase):
    def test_list_order_and_safe_delete(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "podcasts"
            folder.mkdir()
            old, new = folder / "antigo.mp3", folder / "novo.mp3"
            old.write_bytes(b"a")
            new.write_bytes(b"bb")
            os.utime(old, (1000000000, 1000000000))
            outside = root / "outside.mp3"
            outside.write_bytes(b"privado")
            link = folder / "link.mp3"
            with self.subTest("Episódio é um link simbólico"):
                try:
                    link.symlink_to(outside)
                except OSError as exc:
                    if getattr(exc, "winerror", None) != 1314:
                        raise
                    self.skipTest("Windows sem permissão para criar links simbólicos.")
                with mock.patch.object(config, "PODCASTS_DIR", folder), self.assertRaises(ValueError):
                    library.delete_episode(link.name)
            (folder / "texto.txt").write_text("teste")
            with mock.patch.object(config, "PODCASTS_DIR", folder):
                episodes = library.list_episodes()
                self.assertEqual([e["filename"] for e in episodes], ["novo.mp3", "antigo.mp3"])
                self.assertEqual(episodes[0]["path"], new)
                self.assertEqual(episodes[0]["duration"], "--:--")
                for bad in ("../outside.mp3", "/tmp/outside.mp3", "x\\outside.mp3", "texto.txt"):
                    with self.assertRaises(ValueError):
                        library.delete_episode(bad)
                self.assertTrue(library.delete_episode("novo.mp3"))
                self.assertFalse(library.delete_episode("novo.mp3"))
                self.assertEqual(outside.read_bytes(), b"privado")

    def test_duration_format_and_safe_fallback(self):
        completed = mock.Mock(stdout="125.4\n")
        with mock.patch.object(library.shutil, "which", return_value="/usr/bin/ffprobe"), \
             mock.patch.object(library.subprocess, "run", return_value=completed):
            self.assertEqual(library._formatted_duration(Path("episodio.mp3")), "02:05")
        with mock.patch.object(library.shutil, "which", return_value=None):
            self.assertEqual(library._formatted_duration(Path("episodio.mp3")), "--:--")
        with mock.patch.object(library.shutil, "which", return_value="ffprobe"), \
             mock.patch.object(library.subprocess, "run", side_effect=OSError("falha")):
            self.assertEqual(library._formatted_duration(Path("episodio.mp3")), "--:--")

    def test_clean_episode_filenames_and_duplicate_numbering(self):
        fixed = datetime(2026, 12, 4, 11, 5)
        self.assertEqual(library.sanitize_episode_filename("Introdução a bancos: parte 1/2", now=fixed),
                         "Introdução a bancos parte 1 2")
        self.assertEqual(library.sanitize_episode_filename("", now=fixed), "Episódio 04-12-2026 11h05")
        self.assertEqual(library.sanitize_episode_filename("CON", now=fixed), "Episódio 04-12-2026 11h05")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first_src = root / "src1.mp3"
            second_src = root / "src2.mp3"
            first_src.write_bytes(b"ep1")
            second_src.write_bytes(b"ep2")
            first = library.publish_episode(first_src, "Álgebra & Café", root / "out")
            second = library.publish_episode(second_src, "Álgebra & Café", root / "out")
            self.assertEqual(first, "Álgebra & Café.mp3")
            self.assertEqual(second, "Álgebra & Café (2).mp3")
            self.assertEqual((root / "out" / first).read_bytes(), b"ep1")
            self.assertEqual((root / "out" / second).read_bytes(), b"ep2")

    def test_display_title_uses_id3_and_hides_legacy_uuid_codes(self):
        self.assertEqual(library.display_title("introducao-0123456789abcdef0123456789abcdef.mp3", "Introdução"),
                         "Introdução")
        self.assertEqual(library.display_title("Introdução (2).mp3", "Introdução"), "Introdução (2)")
        self.assertEqual(library.display_title("banco-de-dados-0123456789abcdef0123456789abcdef.mp3", "Podcast"),
                         "Banco de dados")
        self.assertEqual(library.display_title("podcast-0123456789.mp3", ""), "Episódio")

    def test_probe_metadata_parses_json_and_falls_back_safely(self):
        payload = json.dumps({"format": {"duration": "93.2", "tags": {"TITLE": "Resumo", "artist": "Marina"}}})
        with mock.patch.object(library.shutil, "which", return_value="ffprobe"), \
             mock.patch.object(library.subprocess, "run", return_value=mock.Mock(stdout=payload)):
            self.assertEqual(library._probe_metadata(Path("ep.mp3")),
                             {"duration": "01:33", "title": "Resumo", "voice": "Marina"})
        with mock.patch.object(library.shutil, "which", return_value=None):
            self.assertEqual(library._probe_metadata(Path("ep.mp3")),
                             {"duration": "--:--", "title": "", "voice": ""})


if __name__ == "__main__":
    unittest.main()
