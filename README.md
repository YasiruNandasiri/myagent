# myagent

A minimal AI agent built from scratch — no agentic frameworks.

This project strips the "agent loop" down to its bare essentials so you can see exactly how it works. Only two third-party libraries are used, and neither is an agent framework:

- **`openai`** — transport only. Sends HTTP requests to Azure OpenAI and returns the response. It does not loop, call tools, or manage state.
- **`pydantic`** — turns ordinary Python functions into self-describing, validated tools and enforces structured output.

Everything that makes this an agent — the loop, tool dispatch, schema generation, guardrails, and structured output — is hand-written in ~330 lines.

## How it works

```
user query
    │
    ▼
┌─────────────────────────────────────────┐
│ 1. send conversation + tool list to model│ ◄──────────┐
└─────────────────────────────────────────┘           │
    │                                                  │
    ▼                                                  │
2. did the model request a tool call?                 │
    │                        │                         │
   yes                       no                        │
    │                        │                         │
    ▼                        ▼                         │
3a. run the tool(s),   3b. model's text IS the         │
    append results ────►    final answer → return       │
    to conversation                                    │
    │                                                  │
    └──────────────────────────────────────────────────┘
```

An agent is a `while` loop around a chat model where the model can ask for tool calls and you keep feeding the results back until it's done. Frameworks hide this loop; here it's the centrepiece.

## Features

- **`@tool` decorator** — wraps any Python function into a tool. Name, description, and JSON Schema are auto-derived from the function signature and docstring. Arguments are validated by Pydantic before the function is called.
- **Input & output guardrails** — plug in any callable `(str) -> str | None`. Return a reason string to block the request, or `None` to allow it.
- **Structured output** — pass a Pydantic model as `output_schema` and the agent returns a validated instance instead of raw text.
- **Configurable limits** — `max_iterations` prevents infinite loops; `max_tokens` caps spend per call.
- **Verbose mode** — prints each iteration, tool call, and result to stdout.

## Project structure

```
agent.py    # Tool, Agent, guardrail helpers — the whole implementation
main.py     # Example usage
.env        # Azure OpenAI credentials (not committed)
```

## Setup

**Prerequisites:** Python 3.12+, [uv](https://github.com/astral-sh/uv)

```bash
git clone https://github.com/YasiruNandasiri/myagent.git
cd myagent
uv sync
```

Create a `.env` file in the project root:

```env
AZURE_OPENAI_API_KEY=your_api_key_here
AZURE_OPENAI_ENDPOINT=https://your-resource-name.openai.azure.com/
API_VERSION=2024-02-01
AZURE_DEPLOYMENT=gpt-4o
```

## Usage

```bash
uv run main.py
```

### Defining tools

```python
from agent import Agent, tool

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a given city."""
    ...

@tool
def add_numbers(a: float, b: float) -> float:
    """Add two numbers together."""
    return a + b

agent = Agent(
    system_prompt="You are a helpful assistant. Use tools when needed.",
    tools=[get_weather, add_numbers],
    max_iterations=6,
    verbose=True,
)

result = agent.run("What's the weather in London? Also, what is 42 plus 58?")
print(result)
```

### Guardrails

```python
def no_profanity(text: str):
    if "badword" in text.lower():
        return "Profanity is not allowed."

agent = Agent(
    system_prompt="...",
    guardrails=[no_profanity],        # checked against the user input
    output_guardrails=[no_profanity], # checked against the model's answer
)
```

### Structured output

```python
from pydantic import BaseModel

class WeatherReport(BaseModel):
    city: str
    temperature: str
    conditions: str

agent = Agent(
    system_prompt="...",
    tools=[get_weather],
    output_schema=WeatherReport,
)

report: WeatherReport = agent.run("What's the weather in Tokyo?")
print(report.temperature)
```

## Dependencies

| Package | Purpose |
|---|---|
| `openai` | Azure OpenAI API client |
| `pydantic` | Tool schema generation and validation |
| `python-dotenv` | Load credentials from `.env` |
