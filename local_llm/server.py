from __future__ import annotations

import signal
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import IO

from .config import ServerConfig


class ServerStartupError(RuntimeError):
    pass


class LocalLLMServer:
    """Start, monitor, and stop a local mlx_vlm server as a subprocess."""

    def __init__(self, config: ServerConfig | None = None):
        self.config = config or ServerConfig()
        self._proc: subprocess.Popen | None = None
        self._log_handle: IO | None = None

    @property
    def base_url(self) -> str:
        return self.config.base_url

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc else None

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self, wait_ready: bool = True, ready_timeout: float = 180.0) -> None:
        if self.is_running():
            raise ServerStartupError(f"Server already running (pid={self.pid})")
        if _port_in_use(self.config.host, self.config.port):
            raise ServerStartupError(
                f"Port {self.config.port} is already in use on {self.config.host}"
            )

        if self.config.log_path:
            Path(self.config.log_path).parent.mkdir(parents=True, exist_ok=True)
            self._log_handle = open(self.config.log_path, "w")  # noqa: SIM115 — closed in stop()
            stdout = stderr = self._log_handle
        else:
            stdout = stderr = subprocess.PIPE

        self._proc = subprocess.Popen(
            self.config.command(),
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )

        if wait_ready:
            self.wait_ready(timeout=ready_timeout)

    def wait_ready(self, timeout: float = 180.0, interval: float = 0.5) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._proc and self._proc.poll() is not None:
                raise ServerStartupError(
                    f"Server exited prematurely with code {self._proc.returncode}"
                )
            if _port_in_use(self.config.host, self.config.port):
                return
            time.sleep(interval)
        raise TimeoutError(
            f"Server did not become ready on {self.config.host}:{self.config.port} "
            f"within {timeout}s"
        )

    def stop(self, timeout: float = 15.0) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.send_signal(signal.SIGTERM)
            try:
                self._proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        self._proc = None
        if self._log_handle:
            self._log_handle.close()
            self._log_handle = None

    def __enter__(self) -> LocalLLMServer:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


@contextmanager
def running_server(config: ServerConfig | None = None):
    server = LocalLLMServer(config)
    server.start()
    try:
        yield server
    finally:
        server.stop()


def _port_in_use(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False
