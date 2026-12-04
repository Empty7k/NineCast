"""Servidor local iniciado pela janela do NineCast."""

import json
import os
import secrets
import socket
import sys
from threading import Thread

import uvicorn
from filelock import FileLock, Timeout


def main():
    os.environ["NINECAST_DESKTOP"] = "1"
    token = secrets.token_urlsafe(32)
    os.environ["NINECAST_SESSION_TOKEN"] = token

    import config

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(config.MODELS_DIR / "huggingface"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    try:
        with FileLock(config.DATA_DIR / ".ninecast.lock", timeout=0), socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]

            class DesktopServer(uvicorn.Server):
                async def startup(self, sockets=None):
                    await super().startup(sockets=sockets)
                    if self.started:
                        print(json.dumps({"port": port, "token": token}), flush=True)

            settings = uvicorn.Config("api:app", host="127.0.0.1", port=port, access_log=False,
                                      timeout_graceful_shutdown=3)
            server = DesktopServer(settings)

            def wait_for_window():
                while os.read(sys.stdin.fileno(), 1):
                    pass
                server.should_exit = True

            Thread(target=wait_for_window, daemon=True).start()
            server.run(sockets=[listener])
            return 0
    except Timeout:
        print('Outro NineCast já está aberto para esta biblioteca.', file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
