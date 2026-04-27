"""Shared pytest fixtures.

The `server` fixture is session-scoped: start once, reuse across all tests.
Loading the model takes ~10s and ~5GB of RAM, so we don't want to repeat it.
"""

import pytest

from local_llm import LocalLLMServer, ServerConfig, make_client


@pytest.fixture(scope="session")
def config() -> ServerConfig:
    return ServerConfig(log_path="/tmp/mlx_server_test.log", port=8090)


@pytest.fixture(scope="session")
def server(config: ServerConfig):
    srv = LocalLLMServer(config)
    srv.start(ready_timeout=180)
    yield srv
    srv.stop()


@pytest.fixture
def client(server, config: ServerConfig):
    return make_client(config)
