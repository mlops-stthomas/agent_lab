"""
Tool Agent - the single-step pattern.

This is a working implementation. Read it, run it (via main.py), and
experiment with the test prompts in the README.

The agent:
  1. Builds a one-message conversation: [{"role": "user", "text": prompt}].
  2. Sends that to the LLM along with the tool registry (TOOLS_SCHEMA).
  3. The model returns either:
       - text only (a direct answer; happens for greetings, refusals, etc), or
       - one or more tool_calls (the tools it wants to invoke).
  4. The harness dispatches each tool_call locally via tools.dispatch().
  5. In `run_with_synthesis`, the harness sends the tool results BACK to
     the model in a second call so it can produce a natural-language reply
     using the results.

What this agent does NOT do: loop. After the second call, if the model
emits more tool_calls, they are ignored. That's the single-step
limitation — the next sub-lab (ReAct) wraps the same tools in a loop to
fix it.
"""

from src import tools


class ToolAgent:
    def __init__(self, provider, system_prompt: str):
        self.provider = provider
        self.system_prompt = system_prompt

    def run_one_shot(self, user_prompt: str) -> dict:
        """Single LLM call. Dispatch tool_calls and return raw results."""
        messages = [{"role": "user", "text": user_prompt}]
        response = self.provider.generate(
            self.system_prompt, messages, tools=tools.TOOLS_SCHEMA
        )
        tool_results = [
            {
                "name": tc.name,
                "args": tc.args,
                "result": tools.dispatch(tc.name, tc.args),
            }
            for tc in response.tool_calls
        ]
        return {"text": response.text, "tool_results": tool_results}

    def run_with_synthesis(self, user_prompt: str) -> dict:
        """Two-call pattern. Dispatch tools, then send results back so the
        model can produce a natural-language synthesis."""
        messages = [{"role": "user", "text": user_prompt}]
        first = self.provider.generate(
            self.system_prompt, messages, tools=tools.TOOLS_SCHEMA
        )

        tool_results = [
            {
                "name": tc.name,
                "args": tc.args,
                "result": tools.dispatch(tc.name, tc.args),
            }
            for tc in first.tool_calls
        ]

        # If the model didn't call any tools, just return its text.
        if not tool_results:
            return {"text": first.text, "tool_results": []}

        # Build the conversation for the synthesis call.
        # `raw` carries provider-specific metadata (e.g. Gemini's
        # thought_signature) so the provider can replay this turn faithfully.
        messages.append({
            "role": "model",
            "text": first.text,
            "tool_calls": [{"name": tc.name, "args": tc.args}
                           for tc in first.tool_calls],
            "raw": first.raw,
        })
        for r in tool_results:
            messages.append({
                "role": "tool",
                "tool_name": r["name"],
                "result": r["result"],
            })

        second = self.provider.generate(
            self.system_prompt, messages, tools=tools.TOOLS_SCHEMA
        )

        # The single-step agent does NOT loop. If the model wanted to keep
        # chaining tool calls in the synthesis round, surface that fact —
        # this is exactly the limitation the ReAct sub-lab solves.
        if not second.text and second.tool_calls:
            wanted = ", ".join(tc.name for tc in second.tool_calls)
            note = (f"(no synthesis: the model wanted to call {wanted} next, "
                    f"but the single-step agent doesn't loop on tool results)")
            return {"text": note, "tool_results": tool_results}

        return {"text": second.text, "tool_results": tool_results}
