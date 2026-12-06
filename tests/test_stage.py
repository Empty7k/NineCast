import io
import json
import re
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path
from unittest.mock import patch

from desktop import stage


class StageTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_prune_gradio_assets_preserves_imports_and_license_metadata(self):
        installed = self.root / "site-packages"
        removed = (
            "gradio/templates/node/build/index.js", "gradio/templates/frontend/assets/index.js",
            "gradio/test/fixture", "gradio/test_data/fixture", "gradio/__pycache__/utils.pyc",
            "torch/include/torch.h", "torch/lib/torch.lib",
        )
        preserved = (
            "gradio/__init__.py", "gradio/templates/hooks.mjs", "gradio/node_server.py",
            "gradio-6.17.3.dist-info/licenses/LICENSE", "gradio-6.17.3.dist-info/METADATA",
            "qwen_tts-0.1.1.dist-info/RECORD", "torch/lib/torch.dll",
        )
        for filename in (*removed, *preserved):
            file = installed / filename
            file.parent.mkdir(parents=True, exist_ok=True)
            file.touch()
        target = self.root / "packed"
        shutil.copytree(installed, target, ignore=partial(stage.omit_build_files, installed=installed))
        self.assertFalse(any((target / filename).exists() for filename in removed))
        self.assertTrue(all((target / filename).is_file() for filename in preserved))

    def test_windows_path_limit_counts_runtime_prefix_and_utf16(self):
        runtime = self.root / "runtime"
        runtime.mkdir()
        filename = "a" * (stage.MAX_RUNTIME_PATH - len("runtime/"))
        (runtime / filename).touch()
        log = io.StringIO()
        with patch.object(stage, "WINDOWS", True), redirect_stdout(log):
            stage.check_runtime_paths(runtime)
            self.assertIn(f"({stage.MAX_RUNTIME_PATH} caracteres): runtime/{filename}", log.getvalue())
            self.assertIn(f"O instalador permite até {stage.MAX_INSTALL_DIR}", log.getvalue())
            # O nome tem o mesmo número de caracteres Python, mas uma unidade UTF-16 a mais.
            long_directory = runtime / (filename[:-1] + "🌊")
            long_directory.mkdir()
            with self.assertRaisesRegex(RuntimeError, f"teto seguro de {stage.MAX_RUNTIME_PATH}"):
                stage.check_runtime_paths(runtime)

    def test_nsis_hook_guards_directory_page_and_preinstall_with_same_budget(self):
        config = json.loads((stage.TAURI / "tauri.conf.json").read_text(encoding="utf-8"))
        hook = stage.TAURI / config["bundle"]["windows"]["nsis"]["installerHooks"]
        source = hook.read_text(encoding="utf-8")
        limit = re.search(r"^!define NINECAST_MAX_INSTALL_DIR (\d+)$", source, re.MULTILINE)
        self.assertEqual(int(limit[1]), stage.MAX_INSTALL_DIR)
        self.assertLess(stage.MAX_INSTALL_DIR + 1 + stage.MAX_RUNTIME_PATH, stage.WINDOWS_PATH_LIMIT)
        self.assertIn("MUI_DIRECTORYPAGE_TEXT_TOP", source)
        self.assertRegex(source, r"Function \.onVerifyInstDir\s+Call NineCastCheckInstallPath")
        self.assertRegex(source, r"!macro NSIS_HOOK_PREINSTALL\s+Call NineCastCheckInstallPath")
