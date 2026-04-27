"""Basic non-streaming chat completion against the local server.

Assumes the server is already running. Start it with:
    uv run python -m examples.run_server
or programmatically via local_llm.LocalLLMServer.
"""

from local_llm import ServerConfig, make_client


def main() -> None:
    config = ServerConfig()
    client = make_client(config)

    response = client.chat.completions.create(
        model=config.model,
        messages=[
            {"role": "system", "content": "You are a terse assistant. One sentence max."},
            {"role": "user", "content": "Name three primary colors."},
        ],
        max_tokens=60,
        temperature=0.0,
    )

    print(response.choices[0].message.content)
    print(f"\n[tokens in/out: {response.usage.prompt_tokens}/{response.usage.completion_tokens}]")


if __name__ == "__main__":
    main()
