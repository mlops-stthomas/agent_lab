"""
LLM Provider - Thin wrapper around Google's Gemini API.

PRE-BUILT. You do not need to modify this file.

The provider's `generate()` accepts a system_prompt, a list of role-tagged
messages, and a list of tool schemas, and returns an LLMResponse holding
any text reply and any tool calls the model wants the harness to execute.

  generate(system_prompt, messages, tools) -> LLMResponse

Where messages is a list of role-tagged dicts:
  {"role": "user",  "text": "..."}
  {"role": "model", "text": "...",
                    "tool_calls": [{"name": ..., "args": ...}],
                    "raw": <provider Content>}    # for round-trip
  {"role": "tool",  "tool_name": "...", "result": ...}

The "raw" field on a model message is the provider's underlying Content
object. The agent passes it through unchanged on follow-up calls so
provider-specific metadata (e.g. Gemini's thought_signature) is preserved.
"""

import os
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    name: str
    args: dict


@dataclass
class LLMResponse:
    text: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    # Provider-specific raw content for round-tripping. The agent stores
    # this on the 'model' message it appends and passes it back on the
    # next generate() call. Gemini-3 requires this to preserve
    # thought_signatures across turns.
    raw: object = None


class GeminiProvider:
    """Calls the Google Gemini API with native function calling.

    Requires GEMINI_API_KEY in the environment (or .env file).
    Set GEMINI_MODEL to override the default model.
    """

    def __init__(self):
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY not set.\n"
                "Get a free key at https://aistudio.google.com/apikey, "
                "then add it to your .env file."
            )
        from google import genai
        self.client = genai.Client(api_key=api_key)
        self.model = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite-preview")

    def generate(self, system_prompt: str, messages: list[dict],
                 tools: list[dict] | None = None) -> LLMResponse:
        from google.genai import types

        contents = self._messages_to_contents(messages, types)
        config_kwargs = {"system_instruction": system_prompt}
        if tools:
            config_kwargs["tools"] = [
                types.Tool(function_declarations=[
                    types.FunctionDeclaration(
                        name=t["name"],
                        description=t["description"],
                        parameters=t["parameters"],
                    )
                    for t in tools
                ])
            ]

        response = self.client.models.generate_content(
            model=self.model,
            contents=contents,
            config=types.GenerateContentConfig(**config_kwargs),
        )

        return self._parse_response(response)

    def _messages_to_contents(self, messages: list[dict], types) -> list:
        contents = []
        for msg in messages:
            role = msg["role"]
            if role == "user":
                contents.append(types.Content(
                    role="user",
                    parts=[types.Part(text=msg["text"])],
                ))
            elif role == "model":
                # If we have the raw Content from the original response,
                # replay it directly so provider-specific metadata (like
                # thought_signatures on Gemini-3) is preserved.
                if msg.get("raw") is not None:
                    contents.append(msg["raw"])
                    continue
                parts = []
                if msg.get("text"):
                    parts.append(types.Part(text=msg["text"]))
                for tc in msg.get("tool_calls", []):
                    parts.append(types.Part(function_call=types.FunctionCall(
                        name=tc["name"], args=tc["args"],
                    )))
                contents.append(types.Content(role="model", parts=parts))
            elif role == "tool":
                contents.append(types.Content(
                    role="user",
                    parts=[types.Part(function_response=types.FunctionResponse(
                        name=msg["tool_name"],
                        response={"result": msg["result"]},
                    ))],
                ))
        return contents

    def _parse_response(self, response) -> LLMResponse:
        text_parts = []
        tool_calls = []
        candidate = response.candidates[0]
        for part in candidate.content.parts:
            if getattr(part, "text", None):
                text_parts.append(part.text)
            fc = getattr(part, "function_call", None)
            if fc and fc.name:
                tool_calls.append(ToolCall(
                    name=fc.name,
                    args=dict(fc.args) if fc.args else {},
                ))
        return LLMResponse(
            text="".join(text_parts) if text_parts else None,
            tool_calls=tool_calls,
            raw=candidate.content,
        )
