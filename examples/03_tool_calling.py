"""Tool-calling smoke test — the gating capability for agent work.

We define a fake `get_weather` tool, ask a question that should provoke a tool
call, then feed the result back and ask the model to summarize.

IMPORTANT: mlx_vlm's chat template does NOT correctly render OpenAI-style
`role: "tool"` messages back to the model. We confirmed empirically that:
  - Sending the tool result via {"role": "tool", ...} → the model never sees
    the result and either calls the same tool again or says it has no data.
  - tool_choice="none" on the follow-up call is also ignored by the server.

The workaround used here: after executing the tool locally, splice the result
into a synthetic user message. Real agent loops on top of mlx_vlm will need
this same pattern (or a fork of mlx_vlm with proper tool-message rendering).
"""

import json

from local_llm import ServerConfig, make_client

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, e.g. 'Paris'"},
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature unit",
                    },
                },
                "required": ["city"],
            },
        },
    }
]


def fake_weather(city: str, unit: str = "celsius") -> dict:
    return {"city": city, "temperature": 18, "unit": unit, "conditions": "Partly cloudy"}


def main() -> None:
    config = ServerConfig()
    client = make_client(config)

    user_question = "What's the weather in Paris in celsius? Use the tool."
    messages = [{"role": "user", "content": user_question}]

    first = client.chat.completions.create(
        model=config.model,
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
        max_tokens=200,
        temperature=0.0,
    )

    msg = first.choices[0].message
    print(f"[turn 1: finish_reason={first.choices[0].finish_reason}]")
    print(f"[turn 1: tool_calls={msg.tool_calls}]")

    if not msg.tool_calls:
        print("\nModel did NOT emit a tool call. Bad sign for agent use.")
        return

    call = msg.tool_calls[0]
    args = json.loads(call.function.arguments)
    result = fake_weather(**args)
    print(f"\n[locally executed {call.function.name}({args}) = {result}]")

    # Workaround: do not use {"role": "tool"}. Splice into a user turn instead.
    followup = (
        f"(Tool {call.function.name} returned: {json.dumps(result)}.) "
        "Now answer my original question using this result."
    )
    messages = [
        {"role": "user", "content": user_question},
        {"role": "assistant", "content": f"I will call {call.function.name}."},
        {"role": "user", "content": followup},
    ]

    second = client.chat.completions.create(
        model=config.model,
        messages=messages,
        max_tokens=200,
        temperature=0.0,
    )
    print(f"\nFinal answer: {second.choices[0].message.content}")


if __name__ == "__main__":
    main()
