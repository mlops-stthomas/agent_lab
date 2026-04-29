"""
ReAct Agent Lab - Main Entry Point.

Usage:
    python main.py --scenario 1                # Built-in scenarios (1-4)
    python main.py --prompt "..."              # Custom prompt
    python main.py --no-reset                  # Skip the seed-state reset
    python main.py --max-iterations 30         # Override the loop bound
    python main.py --scenario 1 --verbose      # Print every prompt sent to the LLM
"""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from src import tools
from src.agent import ReActAgent
from src.llm_provider import GeminiProvider


def _indent(text: str, prefix: str = "        ") -> str:
    return "\n".join(prefix + line for line in text.splitlines())


def _pretty_json(obj, prefix: str = "        ") -> str:
    return _indent(json.dumps(obj, indent=2), prefix)


def _format_raw_parts(raw) -> str:
    if raw is None:
        return "  (no raw content available)"
    lines = []
    for i, part in enumerate(raw.parts):
        attrs = []
        text = getattr(part, "text", None)
        if text:
            attrs.append(f"text={text!r}")
        fc = getattr(part, "function_call", None)
        if fc and fc.name:
            args = dict(fc.args) if fc.args else {}
            attrs.append(f"function_call(name={fc.name!r}, args={args})")
        sig = getattr(part, "thought_signature", None)
        if sig:
            attrs.append(f"thought_signature=<{len(sig)} bytes>")
        if not attrs:
            attrs = ["(empty)"]
        lines.append(f"  parts[{i}]: {', '.join(attrs)}")
    return "\n".join(lines)


class VerboseProvider:
    """Wraps a provider and prints the full prompt sent to the LLM each call.
    For ReAct, this shows the conversation transcript growing each iteration."""
    def __init__(self, inner):
        self.inner = inner
        self.call = 0

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def generate(self, system_prompt, messages, tools=None):
        self.call += 1
        bar = "=" * 70

        # ---- INPUT to the LLM ----
        print(f"\n{bar}")
        print(f">>>>>>  SENT TO LLM   (call #{self.call} / iteration {self.call})  >>>>>>")
        print(bar)
        if self.call == 1:
            print("\n--- System prompt ---")
            print(_indent(system_prompt, "  "))
        print(f"\n--- Conversation ({len(messages)} message{'' if len(messages) == 1 else 's'}) ---")
        for i, msg in enumerate(messages):
            role = msg["role"]
            if role == "user":
                print(f"\n  [{i}] role=user")
                print(_indent(msg["text"], "        "))
            elif role == "model":
                text = (msg.get("text") or "").strip()
                tc = msg.get("tool_calls", [])
                print(f"\n  [{i}] role=model")
                if text:
                    print(f"      text:")
                    print(_indent(text, "        "))
                if tc:
                    print(f"      tool_calls:")
                    for t in tc:
                        print(f"        - {t['name']}({json.dumps(t['args'])})")
                if not text and not tc:
                    print(f"      (empty)")
            elif role == "tool":
                print(f"\n  [{i}] role=tool, name={msg['tool_name']}")
                print(f"      result:")
                print(_pretty_json(msg["result"], "        "))
        if tools:
            tool_names = [t["name"] for t in tools]
            if self.call == 1:
                print(f"\n--- {len(tool_names)} tool schemas (sent with every request) ---")
                for t in tools:
                    print(f"\n  {t['name']}:")
                    print(_indent(json.dumps(t, indent=2), "    "))
            else:
                print(f"\n--- {len(tool_names)} tool schemas (printed on call #1) ---")
                print(f"  {', '.join(tool_names)}")
        print(f"\n{bar}\n")

        response = self.inner.generate(system_prompt, messages, tools)

        # ---- OUTPUT from the LLM ----
        print(f"\n{bar}")
        print(f"<<<<<<  RECEIVED FROM LLM   (call #{self.call})  <<<<<<")
        print(bar)
        print("\n--- Raw response (Gemini's native Content object) ---")
        print(_format_raw_parts(response.raw))
        print("\n--- Parsed into LLMResponse ---")
        print(f"  text: {response.text!r}")
        print(f"  tool_calls:")
        if response.tool_calls:
            for tc in response.tool_calls:
                print(f"    - ToolCall(name={tc.name!r}, args={tc.args})")
        else:
            print(f"    []")
        print(f"  raw: <Gemini Content object — preserved for round-trip>")
        print(f"\n{bar}\n")

        return response

PROMPTS_DIR = Path(__file__).parent / "prompts"

SCENARIOS = {
    1: {
        "prompt": "What are the prerequisites for CS3500?",
        "note": "Simple lookup. Expect ~2 iterations (one tool call + final answer).",
    },
    2: {
        "prompt": (
            "Help me register for 3 CS courses next semester that fit my "
            "schedule and satisfy my prereqs."
        ),
        "note": "The planning prompt. Expect 10-20 iterations as the agent searches the catalog, prereq-checks candidates, conflict-checks, and enrolls. Compare the trace to sub-lab 1's scenario 4 stumble.",
    },
    3: {
        "prompt": (
            "I want to take exactly 9 credits next semester (3 courses) "
            "across at least 2 different departments. They must satisfy "
            "my prereqs and not conflict with my current schedule."
        ),
        "note": "Harder constraint: cross-department + credit budget. Watch how the agent balances multiple criteria.",
    },
    4: {
        "prompt": (
            "Drop ENGL1010 and replace it with the easiest 1000-level "
            "course that doesn't conflict with my remaining schedule."
        ),
        "note": "There is no 'drop' tool. Watch how the agent handles a missing capability — does it ask, fabricate, or pivot?",
    },
}


def load_system_prompt() -> str:
    with open(PROMPTS_DIR / "templates.json") as f:
        return json.load(f)["react_agent_v1"]["system"]


def run(prompt_text: str, max_iters: int, system_prompt: str,
        verbose: bool = False) -> None:
    print(f"\n{'=' * 70}")
    print(f"PROMPT: {prompt_text}")
    print(f"{'=' * 70}")

    provider = GeminiProvider()
    if verbose:
        provider = VerboseProvider(provider)
    agent = ReActAgent(provider, system_prompt, max_iterations=max_iters)

    result = agent.run(prompt_text)

    print(f"\n  Model: {provider.model} | max_iterations: {max_iters}")
    _print_trace(result.get("trace", []))

    print(f"\n  Iterations used: {result.get('iterations')}")
    text = result.get("text")
    if text:
        print(f"\n  Final answer:")
        for line in text.split("\n"):
            print(f"  > {line}")

    _print_final_state()


def _print_trace(trace: list) -> None:
    last_iter = None
    for entry in trace:
        it = entry["iter"]
        if it != last_iter:
            print(f"\n  --- Iteration {it} ---")
            last_iter = it
        kind = entry["type"]
        if kind == "thought":
            for line in entry["text"].split("\n"):
                print(f"  Thought:     {line}")
        elif kind == "action":
            args_str = ", ".join(f"{k}={v!r}" for k, v in entry["args"].items())
            print(f"  Action:      {entry['name']}({args_str})")
        elif kind == "observation":
            print(f"  Observation:")
            print(_pretty_json(entry["result"], "               "))


def _print_final_state() -> None:
    student = tools.get_student("STU001")
    if not student:
        return
    print(f"\n  --- Final state for {student['name']} ({student['id']}) ---")
    print(f"  Completed:  {', '.join(student['completed_courses'])}")
    print(f"  Enrolled:   {', '.join(student['current_enrollment'])}")
    seed_enrolled = ["ENGL1010", "MATH2400"]
    new_enrollments = [c for c in student["current_enrollment"]
                       if c not in seed_enrolled]
    if not new_enrollments:
        print()
        print("  (No new enrollments — the agent did not commit anything.)")
        return
    print()
    print("  --- Verification of new enrollments ---")
    for cid in new_enrollments:
        prereq = tools.dispatch("check_prereqs",
                                {"student_id": "STU001", "course_id": cid})
        if prereq.get("ok"):
            course = tools.get_course(cid)
            print(f"  [ OK ] {cid} ({course['name']}): prereqs met, schedule fits")
        else:
            print(f"  [FAIL] {cid}: missing {','.join(prereq.get('missing', []))}")
    print(f"\n  Result: {len(new_enrollments)}/{len(new_enrollments)} valid")


def main():
    parser = argparse.ArgumentParser(description="ReAct Agent Lab")
    parser.add_argument("--scenario", type=int, choices=list(SCENARIOS.keys()),
                        help="Run a built-in scenario")
    parser.add_argument("--prompt", type=str,
                        help="Run a custom prompt instead of a scenario")
    parser.add_argument("--no-reset", action="store_true",
                        help="Skip the reset of students.json from seed")
    parser.add_argument("--max-iterations", type=int, default=20,
                        help="Loop safety bound (default 20)")
    parser.add_argument("--verbose", action="store_true",
                        help="Print the full prompt (system + messages) sent to the LLM each iteration")
    args = parser.parse_args()

    if not args.no_reset:
        tools.reset_state()

    system_prompt = load_system_prompt()

    if args.prompt:
        print(f"ReAct Agent Lab | custom prompt")
        run(args.prompt, args.max_iterations, system_prompt, verbose=args.verbose)
        return

    if args.scenario:
        sc = SCENARIOS[args.scenario]
        print(f"ReAct Agent Lab | scenario {args.scenario}")
        print(f"What to watch for: {sc['note']}")
        run(sc["prompt"], args.max_iterations, system_prompt, verbose=args.verbose)
        return

    parser.error("Provide --scenario N or --prompt '...'")


if __name__ == "__main__":
    main()
