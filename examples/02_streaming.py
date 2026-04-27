"""Streaming chat completion — tokens print as they arrive."""

from local_llm import ServerConfig, make_client


def main() -> None:
    config = ServerConfig()
    client = make_client(config)

    stream = client.chat.completions.create(
        model=config.model,
        messages=[
            {"role": "user", "content": "Write a haiku about Apple Silicon."},
        ],
        max_tokens=80,
        temperature=0.7,
        stream=True,
    )

    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            print(delta, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
