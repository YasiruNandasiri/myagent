"""
A minimal AI agent, built from scratch — no agentic frameworks.

Only two third-party libraries are used, and *neither* of them is an "agent"
framework:

  - `openai`   : the official Azure OpenAI client. This is TRANSPORT ONLY. It
                  sends an HTTP request to the model and hands back the reply.
                  It does not loop, does not call tools, does not manage state.
  - `pydantic`  : used to turn ordinary Python functions into self-describing,
                  *validated* tools, and to validate structured output.

Everything that makes this an "agent" — the loop, deciding when to stop,
dispatching tool calls, generating tool schemas, enforcing guardrails,
coercing structured output — is hand-written below.

THE CORE IDEA (the agent loop):

    user query
        │
        ▼
   ┌────────────────────────────────────────────┐
   │ 1. send the conversation-so-far + the list  │ ◄──────────────┐
   │    of tools to the model                     │                │
   └────────────────────────────────────────────┘                │
        │                                                          │
        ▼                                                          │
   2. did the model ask to call a tool?                           │
        │                              │                           │
       yes                             no                          │
        │                              │                           │
        ▼                              ▼                           │
   3a. run the tool(s),         3b. the model's text IS the        │
       append the results  ─────►    final answer → return         │
       to the conversation                                         │
        │                                                          │
        └──────────────────────────────────────────────────────────┘
              (loop again, up to `max_iterations` times)

That's it. An agent is a `while` loop around a chat model where the model is
allowed to ask for tool calls and you keep feeding the results back until it's
satisfied. Frameworks hide this loop; here it's the centerpiece.
"""

from __future__ import annotations

import inspect
import json
import os
from typing import Any, Callable, Optional, Type, get_type_hints

from openai import AzureOpenAI
from pydantic import BaseModel, create_model


# --------------------------------------------------------------------------- #
# Errors — so callers can catch specific failure modes.
# --------------------------------------------------------------------------- #
class GuardrailViolation(Exception):
    """Raised when an input or output fails a guardrail check."""


class MaxIterationsError(Exception):
    """Raised when the agent loops `max_iterations` times without finishing."""


# A guardrail is just a function that looks at a string and returns either
# None (it's fine) or a short reason string (it's blocked). Dead simple, and
# you can plug in anything: a regex, a banned-word list, even another model.
Guardrail = Callable[[str], Optional[str]]


# --------------------------------------------------------------------------- #
# Tool: wrap a normal Python function so the model can call it.
# --------------------------------------------------------------------------- #
class Tool:
    """
    Wraps a plain Python function and auto-derives everything the model needs:

      - name         : the function name
      - description   : the function's docstring (this is what the model reads
                        to decide *when* to use the tool, so write good ones)
      - input_schema  : a JSON Schema describing the arguments, generated from
                        the function's type hints via Pydantic. This is the
                        "detect the inputs" part — you never hand-write a schema.

    It also *validates* whatever the model sends back before calling your code,
    so a hallucinated or malformed argument is caught instead of blowing up
    deep inside your function.
    """

    def __init__(self, func: Callable, *, name: str = None, description: str = None):
        self.func = func
        self.name = name or func.__name__
        self.description = description or (inspect.getdoc(func) or "").strip()
        # Build a Pydantic model that mirrors the function's parameters. This
        # single object gives us BOTH the JSON schema AND runtime validation.
        self._args_model = self._build_args_model(func)
        self.input_schema = self._build_input_schema(self._args_model)

    @staticmethod
    def _build_args_model(func: Callable) -> Type[BaseModel]:
        """Inspect the function signature and synthesize a Pydantic model."""
        sig = inspect.signature(func)
        # get_type_hints resolves string annotations (e.g. from `__future__`).
        hints = get_type_hints(func, include_extras=True)

        fields: dict[str, tuple] = {}
        for pname, param in sig.parameters.items():
            if pname in ("self", "cls"):
                continue
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                continue  # *args / **kwargs can't be described by a schema
            annotation = hints.get(pname, str)  # default to str if unhinted
            # `...` (Ellipsis) marks a required field in Pydantic; otherwise we
            # carry through the function's own default value.
            default = ... if param.default is inspect.Parameter.empty else param.default
            fields[pname] = (annotation, default)

        model_name = "".join(p.capitalize() for p in func.__name__.split("_")) + "Args"
        return create_model(model_name, **fields)

    @staticmethod
    def _build_input_schema(model: Type[BaseModel]) -> dict:
        schema = model.model_json_schema()
        schema.pop("title", None)  # cosmetic; the API doesn't need it
        return schema

    def run(self, raw_input: dict) -> Any:
        """Validate the model-supplied args, then call the real function."""
        validated = self._args_model(**(raw_input or {}))
        return self.func(**validated.model_dump())

    def to_api(self) -> dict:
        """The exact shape the OpenAI API expects in its `tools` list."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema,
            },
        }


def tool(func: Callable = None, *, name: str = None, description: str = None):
    """
    Decorator form. Use it directly:

        @tool
        def get_weather(city: str) -> str:
            "Return the current weather for a city."
            ...

    or with overrides:

        @tool(name="weather", description="...")
        def get_weather(city: str) -> str: ...
    """
    def wrap(f: Callable) -> Tool:
        return Tool(f, name=name, description=description)

    return wrap(func) if func is not None else wrap


# --------------------------------------------------------------------------- #
# Agent: the loop that ties everything together.
# --------------------------------------------------------------------------- #
class Agent:
    def __init__(
        self,
        *,
        system_prompt: str,
        tools: list[Tool] = None,
        guardrails: list[Guardrail] = None,          # checked against the input
        output_guardrails: list[Guardrail] = None,   # checked against the answer
        output_schema: Type[BaseModel] = None,        # for structured output
        model: str = None,                            # Azure deployment name
        max_iterations: int = 10,
        max_tokens: int = 2048,
        verbose: bool = False,
        # Azure OpenAI config — falls back to env vars loaded from .env
        api_key: str = None,
        azure_endpoint: str = None,
        api_version: str = None,
    ):
        self.client = AzureOpenAI(
            api_key=api_key or os.environ["AZURE_OPENAI_API_KEY"],
            azure_endpoint=azure_endpoint or os.environ["AZURE_OPENAI_ENDPOINT"],
            api_version=api_version or os.environ.get("API_VERSION", "2023-07-01-preview"),
        )
        self.model = model or os.environ.get("AZURE_OPENAI_MODEL", "gpt-4o")
        self.system_prompt = system_prompt
        self.tools: dict[str, Tool] = {t.name: t for t in (tools or [])}
        self.guardrails = guardrails or []
        self.output_guardrails = output_guardrails or []
        self.output_schema = output_schema
        self.max_iterations = max_iterations
        self.max_tokens = max_tokens
        self.verbose = verbose

    # ----- public entry point ----------------------------------------------- #
    def run(self, user_query: str) -> Any:
        """Run the agent to completion and return the final answer.

        Returns a string normally, or an instance of `output_schema` if one
        was provided.
        """
        self._check_guardrails(user_query, self.guardrails, stage="input")

        # The conversation is the agent's entire memory. Each turn we append to
        # it and resend the whole thing — the model itself is stateless.
        # The system prompt goes as the first message in the OpenAI format.
        messages: list[dict] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_query},
        ]

        for iteration in range(1, self.max_iterations + 1):
            self._log(f"\n── iteration {iteration}/{self.max_iterations} ──")

            response = self._call_model(messages)
            choice = response.choices[0]
            message = choice.message

            # Always record what the model said. Convert to a plain dict so the
            # messages list stays serializable and consistent.
            msg_dict: dict = {"role": "assistant", "content": message.content}
            if message.tool_calls:
                msg_dict["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in message.tool_calls
                ]
            messages.append(msg_dict)

            # finish_reason == "tool_calls" means: "I want to call a tool, run
            # it and get back to me." Anything else means it's done talking.
            if choice.finish_reason != "tool_calls":
                final_text = message.content or ""
                self._log(f"final answer: {final_text}")
                self._check_guardrails(final_text, self.output_guardrails, stage="output")
                if self.output_schema is not None:
                    return self._coerce_structured(messages)
                return final_text

            # --- run every tool the model asked for this turn ----------------
            for tc in message.tool_calls or []:
                self._log(f"  → tool call: {tc.function.name}({tc.function.arguments})")
                raw_input = json.loads(tc.function.arguments)
                result = self._dispatch(tc.function.name, raw_input)
                self._log(f"  ← result: {result}")
                # Tool results go back as role="tool" messages, one per call.
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": self._stringify(result),
                })

        raise MaxIterationsError(
            f"Agent did not finish within {self.max_iterations} iterations."
        )

    # ----- internals --------------------------------------------------------- #
    def _call_model(self, messages):
        kwargs = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=messages,
        )
        if self.tools:
            kwargs["tools"] = [t.to_api() for t in self.tools.values()]
            kwargs["tool_choice"] = "auto"
        return self.client.chat.completions.create(**kwargs)

    def _dispatch(self, name: str, raw_input: dict) -> Any:
        """Find and run a tool. Errors are returned to the model (not raised)
        so it can read the error and try to correct itself."""
        if name not in self.tools:
            return f"Error: unknown tool '{name}'."
        try:
            return self.tools[name].run(raw_input)
        except Exception as exc:  # validation error, runtime error, anything
            return f"Error running tool '{name}': {exc}"

    def _coerce_structured(self, messages) -> BaseModel:
        """Force the model to emit its answer in `output_schema`'s shape.

        Trick: expose the schema as a single tool and use tool_choice to FORCE
        the model to call it. Tool inputs are already validated JSON, so this
        is far more reliable than asking for "JSON in your reply" and parsing
        free text. We then validate it through Pydantic for a real object.
        """
        schema = self.output_schema.model_json_schema()
        schema.pop("title", None)
        out_tool = {
            "type": "function",
            "function": {
                "name": "final_response",
                "description": "Return the final answer in the required structure.",
                "parameters": schema,
            },
        }
        response = self.client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=messages + [{"role": "user", "content": "Provide the final structured answer."}],
            tools=[out_tool],
            tool_choice={"type": "function", "function": {"name": "final_response"}},
        )
        for tc in response.choices[0].message.tool_calls or []:
            if tc.function.name == "final_response":
                return self.output_schema(**json.loads(tc.function.arguments))
        raise RuntimeError("Model failed to return structured output.")

    def _check_guardrails(self, text, guardrails, stage):
        for gr in guardrails:
            problem = gr(text)
            if problem:
                raise GuardrailViolation(f"[{stage}] {problem}")

    @staticmethod
    def _stringify(value) -> str:
        if isinstance(value, str):
            return value
        try:
            return json.dumps(value, default=str)
        except TypeError:
            return str(value)

    def _log(self, msg: str):
        if self.verbose:
            print(msg)


# --------------------------------------------------------------------------- #
# Example usage — runs only when you execute this file directly.
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    @tool
    def get_weather(city: str) -> str:
        """Get the current weather for a given city."""
        fake = {"colombo": "31°C and humid", "london": "14°C and drizzling"}
        return fake.get(city.lower(), "Weather data unavailable.")

    @tool
    def calculator(a: float, b: float, op: str = "add") -> float:
        """Do basic arithmetic. op is one of: add, sub, mul, div."""
        return {"add": a + b, "sub": a - b, "mul": a * b, "div": a / b}[op]

    class TripAdvice(BaseModel):
        city: str
        should_bring_umbrella: bool
        summary: str

    def no_secrets(text: str) -> Optional[str]:
        return "Request mentions a password." if "password" in text.lower() else None

    agent = Agent(
        system_prompt="You are a concise travel assistant. Use tools when useful.",
        tools=[get_weather, calculator],
        guardrails=[no_secrets],
        output_schema=TripAdvice,
        max_iterations=6,
        verbose=True,
    )

    result = agent.run("What's the weather in Colombo, and should I pack an umbrella?")
    print("\nSTRUCTURED RESULT:", result)
