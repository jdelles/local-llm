from __future__ import annotations

from openai import OpenAI

from .config import ServerConfig


def make_client(config: ServerConfig | None = None) -> OpenAI:
    """Return an OpenAI SDK client pointed at the local mlx_vlm server.

    The mlx_vlm server ignores the api_key but the SDK requires one to be set.
    """
    config = config or ServerConfig()
    return OpenAI(base_url=config.base_url, api_key="not-needed")
