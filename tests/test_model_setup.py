import errno
import hashlib
import os
import ssl
import sys
import tempfile
import threading
import unittest
from contextlib import nullcontext
from http.client import HTTPException, IncompleteRead
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from unittest.mock import Mock, patch

from requests.exceptions import ChunkedEncodingError

from services import model_setup


class ModelDownloadTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model = self.root / "voz"
        self.model.mkdir()
        self.contents = {"config.json": b"{}", "model.bin": b"model weights"}
        self.entries = [
            SimpleNamespace(rfilename=name, size=len(data),
                            lfs=SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()))
            for name, data in self.contents.items()
        ]
        self.enterContext(patch.object(model_setup.config, "MODELS_DIR", self.root))
        self.enterContext(patch.object(model_setup, "MODELS",
                                       (("voz", "example/voice", "revision", tuple(self.contents)),)))
        self.enterContext(patch.object(model_setup, "_RETRY_DELAYS", (0, 0)))
        self.info = self.enterContext(patch.object(model_setup, "_model_details"))
        self.info.return_value = SimpleNamespace(siblings=self.entries)
        self.real_transfer = model_setup._transfer
        self.download = self.enterContext(patch.object(model_setup, "_transfer"))
        self.progress = Mock()

    def test_resumes_after_interruption_and_keeps_verified_files(self):
        (self.model / "config.json").write_bytes(self.contents["config.json"])
        failures = iter((IncompleteRead(b"m", 12), ChunkedEncodingError("broken connection"),
                         OSError("Consistency check failed: short file")))

        def transfer(url, partial, size, on_progress):
            self.assertTrue(url.endswith("/model.bin"))
            received = model_setup._partial_size(partial)
            error = next(failures, None)
            with partial.open("ab") as stream:
                data = self.contents["model.bin"]
                stream.write(data[received:received + 1] if error else data[received:])
            if error:
                raise error

        self.download.side_effect = transfer
        with self.assertLogs(model_setup._LOG, "WARNING"):
            self.assertEqual(model_setup.download_models(self.progress), {"ready": True})
        self.assertEqual(self.download.call_count, 4)
        self.assertEqual(model_setup.installed_model("voz"), self.model)
        messages = [call.args[2] for call in self.progress.call_args_list]
        self.assertEqual(sum(message.startswith("Baixando") for message in messages), 1)
        self.assertEqual(sum("Tentando retomar (1 de 2)" in message for message in messages), 3)

    def test_persistent_connection_failure_has_actionable_message(self):
        self.info.side_effect = TimeoutError("raw transport error")
        with self.assertLogs(model_setup._LOG, "WARNING"):
            with self.assertRaisesRegex(RuntimeError, "clique em Baixar modelos"):
                model_setup.download_models(self.progress)
        self.assertEqual(self.info.call_count, 3)
        self.download.assert_not_called()
        self.assertIsNone(model_setup.installed_model("voz"))

    def test_byte_progress_counts_partials_across_models_and_throttles_stream_events(self):
        from huggingface_hub._local_folder import get_local_download_paths

        data = b"a" * 2_000_000
        entry = SimpleNamespace(rfilename="model.bin", size=len(data),
                                lfs=SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()))
        self.info.return_value = SimpleNamespace(siblings=[entry])
        models = [(name, "example/voice", "rev", ("model.bin",)) for name in ("voz", "outra")]
        for name, initial in (("voz", 1_000_000), ("outra", 500_000)):
            paths = get_local_download_paths(self.root / name, "model.bin")
            paths.incomplete_path(entry.lfs.sha256).write_bytes(data[:initial])
        offsets = []

        def response(request, **kwargs):
            offset = int(request.get_header("Range")[6:-1])
            offsets.append(offset)
            return nullcontext(SimpleNamespace(status=206, headers={
                "Content-Range": f"bytes {offset}-{len(data)-1}/{len(data)}",
            }, read1=BytesIO(data[offset:]).read1))

        ticks = iter(i * .1 for i in range(100))
        self.download.side_effect = self.real_transfer
        with patch.object(model_setup, "MODELS", models), patch.object(model_setup, "_ssl_context"), \
             patch.object(model_setup, "urlopen", side_effect=response), \
             patch.object(model_setup, "time", SimpleNamespace(monotonic=lambda: next(ticks))):
            model_setup.download_models(self.progress)
        self.assertEqual(offsets, [1_000_000, 500_000])
        events = [call.args for call in self.progress.call_args_list]
        self.assertEqual([total for _, total, _ in events[:2]], [0, 0])
        downloading = events[2:]
        self.assertEqual({total for _, total, _ in downloading}, {4_000_000})
        self.assertEqual(downloading[0][0], 1_500_000)
        self.assertEqual(downloading[-1][0], 4_000_000)
        self.assertTrue(any(2_500_000 < current < total and "MB de 4 MB" in message
                            for current, total, message in downloading))
        self.assertLess(len(downloading), 10)
        self.assertIn("(100%)", downloading[-1][2])

    def test_no_disk_space_is_translated_and_not_retried(self):
        self.download.side_effect = OSError(errno.ENOSPC, "No space left on device")
        with self.assertRaisesRegex(RuntimeError, "Espaço insuficiente"):
            model_setup.download_models(self.progress)
        self.download.assert_called_once()
        self.assertIsNone(model_setup.installed_model("voz"))

    def test_internal_runtime_error_is_not_retried(self):
        self.info.side_effect = RuntimeError("erro interno")
        with self.assertRaisesRegex(RuntimeError, "erro interno"):
            model_setup.download_models(self.progress)
        self.info.assert_called_once()

    def test_certificate_errors_are_explained_without_retrying(self):
        invalid_certificate = ssl.SSLCertVerificationError(1, "certificate verify failed")
        for error in (invalid_certificate, URLError(invalid_certificate)):
            with self.subTest(error=type(error).__name__), self.assertLogs(model_setup._LOG, "WARNING"), \
                 patch.object(model_setup.time, "sleep") as sleep:
                request = Mock(side_effect=error)
                with self.assertRaisesRegex(RuntimeError, "Não foi possível verificar o certificado HTTPS"):
                    model_setup._hub_request(request, model_setup._hub_errors(), self.progress, "Baixando")
                request.assert_called_once()
                sleep.assert_not_called()

    def test_http_errors_follow_the_retry_policy(self):
        for status in (403, 404, 408, 429, 503):
            with self.subTest(status=status), self.assertLogs(model_setup._LOG, "WARNING"):
                request = Mock(side_effect=http_error(status))
                with self.assertRaisesRegex(RuntimeError, "recusou" if status in (403, 404) else "continuar"):
                    model_setup._hub_request(request, model_setup._hub_errors(), self.progress, "Baixando")
                self.assertEqual(request.call_count, 1 if status in (403, 404) else 3)

    def test_range_error_resets_only_the_affected_partial_once(self):
        partial = self.model / "model.bin.incomplete"
        other = self.model / "other.incomplete"
        partial.write_bytes(b"partial")
        other.write_bytes(b"keep")
        attempts = []

        def request():
            attempts.append(model_setup._partial_size(partial))
            raise http_error(416)

        with self.assertLogs(model_setup._LOG, "WARNING"), self.assertRaisesRegex(RuntimeError, "recusou"):
            model_setup._hub_request(request, model_setup._hub_errors(), self.progress, "Baixando", partial)
        self.assertEqual(attempts, [7, 0])
        self.assertEqual(other.read_bytes(), b"keep")

    def test_integrity_fallback_preserves_new_partial_and_accounts_for_disk_space(self):
        from huggingface_hub._local_folder import get_local_download_paths

        (self.model / "config.json").write_bytes(self.contents["config.json"])
        corrupt = self.model / "model.bin"
        corrupt.write_bytes(b"invalid")
        etag = self.entries[1].lfs.sha256
        partial = get_local_download_paths(self.model, "model.bin").incomplete_path(etag)
        partial.write_bytes(b"wrong")
        offsets = []

        def transfer(url, path, size, on_progress):
            offset = model_setup._partial_size(path)
            offsets.append(offset)
            if len(offsets) == 1:
                with path.open("ab") as stream:
                    stream.write(b"!" * (size - offset))
            elif len(offsets) == 2:
                self.assertFalse(corrupt.exists())
                path.write_bytes(b"model ")
                raise ConnectionError()
            else:
                with path.open("ab") as stream:
                    stream.write(b"weights")

        self.download.side_effect = transfer
        with patch.object(model_setup.shutil, "disk_usage",
                          return_value=SimpleNamespace(free=len(self.contents["model.bin"]) - 5)), \
             self.assertLogs(model_setup._LOG, "WARNING"):
            model_setup.download_models(self.progress)
        self.assertEqual(offsets, [5, 0, 6])
        self.assertEqual(corrupt.read_bytes(), self.contents["model.bin"])


def http_error(status):
    return HTTPError("http://localhost/model.bin", status, "test response", {}, None)


class ModelTransferTests(unittest.TestCase):
    def test_streaming_tls_and_http_errors_keep_partial_bytes(self):
        url = "https://example.com/model.bin"
        errors = (ssl.SSLEOFError(8, "unexpected EOF"), HTTPException("interrupted response"))
        for error in errors:
            first = SimpleNamespace(status=200, read1=Mock(side_effect=[b"abc", error]))
            second = SimpleNamespace(status=206, headers={"Content-Range": "bytes 3-5/6"},
                                     read1=Mock(side_effect=[b"def", b""]))
            with self.subTest(error=type(error).__name__), tempfile.TemporaryDirectory() as directory, \
                 patch.object(model_setup, "_ssl_context"), patch.object(model_setup.time, "sleep"), \
                 patch.object(model_setup, "urlopen", side_effect=[nullcontext(first), nullcontext(second)]) as open_url, \
                 self.assertLogs(model_setup._LOG, "WARNING"):
                partial = Path(directory) / "model.incomplete"
                model_setup._hub_request(lambda: model_setup._transfer(url, partial, 6),
                                         model_setup._hub_errors(), Mock(), "Baixando", partial)
                self.assertEqual(partial.read_bytes(), b"abcdef")
                self.assertEqual(open_url.call_count, 2)
                self.assertEqual(open_url.call_args.args[0].get_header("Range"), "bytes=3-")

    def test_metadata_and_streaming_use_the_ssl_context(self):
        base = "https://example.com"
        metadata = BytesIO(b'{"id":"example/voice","siblings":[]}')
        stream = SimpleNamespace(status=200, read1=Mock(side_effect=[b"abc", b""]))
        with tempfile.TemporaryDirectory() as directory, patch.object(model_setup, "_ssl_context") as context, \
             patch.object(model_setup, "urlopen", side_effect=[nullcontext(metadata), nullcontext(stream)]) as open_url:
            model_setup._model_details(base, "example/voice", "revision")
            model_setup._transfer(base + "/model.bin", Path(directory) / "model.incomplete", 3)
            self.assertEqual(open_url.call_count, 2)
            for call in open_url.call_args_list:
                self.assertIs(call.kwargs["context"], context.return_value)
                self.assertEqual(call.kwargs["timeout"], 15)

    def test_ssl_context_uses_certifi_without_an_explicit_ca_file(self):
        import certifi

        with patch.dict(os.environ, {"SSL_CERT_FILE": ""}), patch.object(ssl, "create_default_context") as create:
            self.assertIs(model_setup._ssl_context(), create.return_value)
            create.assert_called_once_with(cafile=certifi.where())

    def test_ssl_context_uses_system_defaults_with_explicit_ca_or_without_certifi(self):
        with patch.dict(os.environ, {"SSL_CERT_FILE": "custom.pem"}), patch.object(ssl, "create_default_context") as create:
            self.assertIs(model_setup._ssl_context(), create.return_value)
            create.assert_called_once_with()
        with patch.dict(os.environ, {"SSL_CERT_FILE": ""}), patch.dict(sys.modules, {"certifi": None}), \
             patch.object(ssl, "create_default_context") as create:
            self.assertIs(model_setup._ssl_context(), create.return_value)
            create.assert_called_once_with()

    def test_http_transfer_resumes_after_a_truncated_response(self):
        data = b"voice-data" * 1024
        for content_length in (True, False):
            offsets = []

            class Handler(BaseHTTPRequestHandler):
                def do_GET(self):
                    offset = int(self.headers.get("Range", "bytes=0-")[6:-1])
                    offsets.append(offset)
                    self.send_response(206 if offset else 200)
                    if content_length or offset:
                        self.send_header("Content-Length", str(len(data) - offset))
                    if offset:
                        self.send_header("Content-Range", f"bytes {offset}-{len(data) - 1}/{len(data)}")
                    self.end_headers()
                    self.wfile.write(data[offset:] if offset else data[:1234])

                def log_message(self, *args):
                    pass

            with self.subTest(content_length=content_length), tempfile.TemporaryDirectory() as directory, \
                 ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    url = f"http://127.0.0.1:{server.server_port}/model.bin"
                    partial = Path(directory) / "model.incomplete"
                    with patch.object(model_setup, "_RETRY_DELAYS", (0,)), self.assertLogs(model_setup._LOG, "WARNING"):
                        model_setup._hub_request(lambda: model_setup._transfer(url, partial, len(data)),
                                                 model_setup._hub_errors(), Mock(), "Baixando", partial)
                    self.assertEqual(offsets, [0, 1234])
                    self.assertEqual(partial.read_bytes(), data)
                finally:
                    server.shutdown()
                    thread.join()
