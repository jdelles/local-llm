"""End-to-end tests for the LocalLLMServer + OpenAI-compatible endpoint.

These are integration tests: they download (if needed) and load the model.
First run can be slow; subsequent runs hit the HF cache.
"""

import json


def test_server_is_running(server):
    assert server.is_running()
    assert server.pid is not None


def test_basic_completion(client, config):
    response = client.chat.completions.create(
        model=config.model,
        messages=[{"role": "user", "content": "Say the single word 'pong' and nothing else."}],
        max_tokens=10,
        temperature=0.0,
    )
    text = response.choices[0].message.content.strip().lower()
    assert "pong" in text


def test_streaming_completion(client, config):
    stream = client.chat.completions.create(
        model=config.model,
        messages=[{"role": "user", "content": "Count from 1 to 5."}],
        max_tokens=40,
        temperature=0.0,
        stream=True,
    )
    chunks = []
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            chunks.append(delta)
    full = "".join(chunks)
    assert len(chunks) > 1, "Expected multiple streaming chunks"
    for n in ("1", "2", "3"):
        assert n in full


def test_tool_calling_emits_call(client, config):
    """The capability gate for agent use: does the model produce a tool_call?"""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    response = client.chat.completions.create(
        model=config.model,
        messages=[{"role": "user", "content": "What's the weather in Tokyo? Use the tool."}],
        tools=tools,
        tool_choice="auto",
        max_tokens=200,
        temperature=0.0,
    )
    msg = response.choices[0].message
    assert msg.tool_calls, f"No tool call emitted. content={msg.content!r}"
    call = msg.tool_calls[0]
    assert call.function.name == "get_weather"
    args = json.loads(call.function.arguments)
    assert "city" in args
    assert "tokyo" in args["city"].lower()
