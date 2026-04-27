"""Start the local server and block until Ctrl-C.

Use this when you want a long-running server you can hit from other terminals
or notebooks. For one-off scripts, prefer the context-manager form:

    with running_server() as server:
        ...
"""

import signal

from local_llm import LocalLLMServer, ServerConfig


def main() -> None:
    config = ServerConfig(log_path="/tmp/mlx_server.log")
    server = LocalLLMServer(config)
    print(f"Starting {config.model} on {config.base_url} ...", flush=True)
    server.start()
    print(f"Ready (pid={server.pid}). Logs: {config.log_path}", flush=True)
    print("Ctrl-C to stop.", flush=True)

    def _shutdown(_signum, _frame):
        print("\nStopping ...")
        server.stop()
        raise SystemExit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)
    signal.pause()


if __name__ == "__main__":
    main()
