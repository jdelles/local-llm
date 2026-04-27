from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ServerConfig:
    """Configuration for an mlx_vlm OpenAI-compatible server process."""

    model: str = "mlx-community/gemma-4-e4b-it-4bit"
    host: str = "127.0.0.1"
    port: int = 8080
    max_kv_size: int | None = None
    kv_bits: int | None = None
    extra_args: list[str] = field(default_factory=list)
    log_path: Path | None = None
    python_executable: str = sys.executable

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    def command(self) -> list[str]:
        cmd = [
            self.python_executable,
            "-m",
            "mlx_vlm",
            "server",
            "--model",
            self.model,
            "--host",
            self.host,
            "--port",
            str(self.port),
        ]
        if self.max_kv_size is not None:
            cmd += ["--max-kv-size", str(self.max_kv_size)]
        if self.kv_bits is not None:
            cmd += ["--kv-bits", str(self.kv_bits)]
        cmd += self.extra_args
        return cmd


DEFAULT_CONFIG = ServerConfig()
