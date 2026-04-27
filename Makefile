.PHONY: help install server stop test lint format fix check example-chat example-stream example-tools clean

.DEFAULT_GOAL := help

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

install:  ## Install/sync dependencies via uv
	uv sync

server:  ## Run the local MLX server in the foreground (Ctrl-C to stop)
	uv run python examples/run_server.py

stop:  ## Kill any running mlx_vlm server processes
	@pkill -f "mlx_vlm server" 2>/dev/null && echo "Stopped." || echo "No server running."

test:  ## Run the pytest suite (starts/stops its own server on port 8090)
	uv run pytest

lint:  ## Lint with ruff
	uv run ruff check .

format:  ## Format with ruff
	uv run ruff format .

fix:  ## Lint with autofix and then format
	uv run ruff check --fix .
	uv run ruff format .

check: lint test  ## Run lint then tests

example-chat:  ## Basic chat completion (server must be running)
	uv run python examples/01_basic_chat.py

example-stream:  ## Streaming completion (server must be running)
	uv run python examples/02_streaming.py

example-tools:  ## Tool-calling example (server must be running)
	uv run python examples/03_tool_calling.py

clean:  ## Remove caches (keeps .venv)
	rm -rf .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
