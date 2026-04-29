"""
ReAct Agent - the loop pattern.

This is a working implementation. Read it, run it (via main.py), and
experiment with the test prompts in the README.

A ReAct agent loops: in each turn the model emits a brief thought (text)
plus an action (tool call). The harness executes the tool, appends the
observation to the conversation, and loops back. The loop terminates when:
  - the model returns text WITHOUT any tool calls (the final answer), OR
  - max_iterations is reached (a safety bound; agents can otherwise loop
    indefinitely if a tool keeps returning ambiguous results).

The agent's "memory" of what it has done lives entirely in the `messages`
list — a growing transcript of user prompt + each turn's thought, action,
and observation. When run() returns, that memory is gone.
"""

from src import tools


class ReActAgent:
    def __init__(self, provider, system_prompt: str, max_iterations: int = 20):
        self.provider = provider
        self.system_prompt = system_prompt
        self.max_iterations = max_iterations

    def step(self, messages: list[dict]) -> tuple:
        """One iteration: ask the model for its next thought + action,
        dispatch the action(s), and append the model + tool messages to
        the conversation. Mutates `messages` in place."""
        response = self.provider.generate(
            self.system_prompt, messages, tools=tools.TOOLS_SCHEMA
        )

        tool_results = []
        for tc in response.tool_calls:
            tool_results.append({
                "name": tc.name,
                "args": tc.args,
                "result": tools.dispatch(tc.name, tc.args),
            })

        # `raw` carries provider-specific metadata (e.g. Gemini's
        # thought_signature) so the next iteration can replay this turn.
        messages.append({
            "role": "model",
            "text": response.text,
            "tool_calls": [{"name": tc.name, "args": tc.args}
                           for tc in response.tool_calls],
            "raw": response.raw,
        })
        for tr in tool_results:
            messages.append({
                "role": "tool",
                "tool_name": tr["name"],
                "result": tr["result"],
            })

        return response, tool_results

    def run(self, user_prompt: str) -> dict:
        """The full ReAct loop. Calls step() until the model is done or
        max_iterations is reached."""
        messages = [{"role": "user", "text": user_prompt}]
        trace = []

        for iteration in range(1, self.max_iterations + 1):
            response, tool_results = self.step(messages)

            if response.text:
                trace.append({"iter": iteration, "type": "thought",
                              "text": response.text})
            for tr in tool_results:
                trace.append({
                    "iter": iteration, "type": "action",
                    "name": tr["name"], "args": tr["args"],
                })
                trace.append({
                    "iter": iteration, "type": "observation",
                    "result": tr["result"],
                })

            if not response.tool_calls:
                return {
                    "text": response.text,
                    "trace": trace,
                    "iterations": iteration,
                }

        return {
            "text": "(reached max_iterations without a final answer)",
            "trace": trace,
            "iterations": self.max_iterations,
        }
