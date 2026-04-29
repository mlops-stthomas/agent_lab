"""
Tool Agent Lab - Main Entry Point.

Usage:
    python main.py --scenario 1                # Run a built-in scenario (1-5)
    python main.py --prompt "..."              # Run a custom prompt
    python main.py --scenario 4 --mode oneshot # Use the 1-call mode
    python main.py --no-reset                  # Skip the seed-state reset
    python main.py --scenario 1 --verbose      # Print every prompt sent to the LLM
"""

import argparse
import json
import re
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from src import tools
from src.agent import ToolAgent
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
    """Wraps a provider and prints the full prompt sent to the LLM each call."""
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
        print(f">>>>>>  SENT TO LLM   (call #{self.call})  >>>>>>")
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
        "stumble": False,
        "note": "Simple lookup. Expect ONE tool call (e.g. get_course_details or check_prereqs) and a clean text answer.",
    },
    2: {
        "prompt": "How many seats are left in CS2100 and CS2200?",
        "stumble": False,
        "note": "Two-fact query. Expect TWO parallel tool calls in one round, then a synthesized answer.",
    },
    3: {
        "prompt": "Show me CS courses at the 3000 level.",
        "stumble": False,
        "note": "Catalog query. Expect ONE search_courses call and a list of courses in the reply.",
    },
    4: {
        "prompt": (
            "Help me register for 3 CS courses next semester that fit my "
            "schedule and satisfy my prereqs."
        ),
        "stumble": True,
        "note": "The planning prompt. The single-step agent CANNOT chain tool calls based on what it observes — watch the model either refuse, recommend without verifying, or stall after one round.",
    },
    5: {
        "prompt": (
            "Compare the schedules of CS3300 and CS3700. Do they conflict "
            "with each other or with my current enrollment?"
        ),
        "stumble": False,
        "note": "Multi-step but bounded. The model needs the schedules + the conflict check. Will it manage in one round, or stall like scenario 4?",
    },
}


def load_system_prompt() -> str:
    with open(PROMPTS_DIR / "templates.json") as f:
        return json.load(f)["tool_agent_v1"]["system"]


def run(prompt_text: str, mode: str, system_prompt: str,
        stumble: bool = False, verbose: bool = False) -> None:
    print(f"\n{'=' * 70}")
    print(f"PROMPT: {prompt_text}")
    print(f"{'=' * 70}")

    provider = GeminiProvider()
    if verbose:
        provider = VerboseProvider(provider)
    agent = ToolAgent(provider, system_prompt)
    method = agent.run_one_shot if mode == "oneshot" else agent.run_with_synthesis

    result = method(prompt_text)

    print(f"\n  Mode: {mode} | Model: {getattr(provider, 'model', '?')}")
    for i, tc in enumerate(result.get("tool_results", []), 1):
        print(f"\n  [tool {i}] {tc['name']}({_args_str(tc['args'])})")
        print(_pretty_json(tc["result"], "           "))

    text = result.get("text")
    if text:
        print(f"\n  Agent reply:")
        for line in text.split("\n"):
            print(f"  > {line}")
    elif mode == "oneshot":
        print(f"\n  (No model text - one-shot mode returns raw tool output only.)")

    if stumble and text:
        verify_recommendation(text)


def _args_str(args: dict) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in args.items())


def verify_recommendation(text: str) -> None:
    """If the agent recommended specific course IDs, verify each one
    against the actual data. This makes the single-step stumble visible."""
    course_ids = re.findall(r"\b(?:CS|MATH|ENGL|BIO|HIST|ART)\d{4}\b", text)
    seen = set()
    unique = [c for c in course_ids if not (c in seen or seen.add(c))][:3]

    if not unique:
        print("\n  (No course IDs found in agent reply — skipping verification.)")
        return

    print(f"\n  --- Verification of recommended courses ---")
    valid = 0
    for cid in unique:
        prereq = tools.dispatch("check_prereqs",
                                {"student_id": "STU001", "course_id": cid})
        conflict = tools.dispatch("check_schedule_conflict",
                                  {"student_id": "STU001", "course_ids": [cid]})
        seats = tools.dispatch("get_seats_remaining", {"course_id": cid})

        ok = prereq.get("ok") and conflict.get("ok") and \
             seats.get("remaining", 0) > 0

        reasons = []
        if not prereq.get("ok"):
            reasons.append(f"missing prereq {','.join(prereq.get('missing', []))}")
        if not conflict.get("ok"):
            other_ids = []
            for c in conflict.get("conflicts", []):
                other = c["course_b"] if c["course_a"] == cid else c["course_a"]
                other_ids.append(other)
            reasons.append(f"schedule conflict with {', '.join(other_ids)}")
        if seats.get("remaining", 0) <= 0:
            reasons.append("no seats remaining")

        if ok:
            valid += 1
            print(f"  [ OK ] {cid}: prereqs met, no conflicts, "
                  f"{seats['remaining']} seats")
        else:
            print(f"  [FAIL] {cid}: {'; '.join(reasons)}")

    print(f"\n  Result: {valid}/{len(unique)} valid")


def main():
    parser = argparse.ArgumentParser(description="Tool Agent Lab")
    parser.add_argument("--scenario", type=int, choices=list(SCENARIOS.keys()),
                        help="Run a built-in scenario")
    parser.add_argument("--prompt", type=str,
                        help="Run a custom prompt instead of a scenario")
    parser.add_argument("--mode", type=str, default="synthesis",
                        choices=["oneshot", "synthesis"],
                        help="Agent mode (default: synthesis)")
    parser.add_argument("--no-reset", action="store_true",
                        help="Skip the reset of students.json from seed")
    parser.add_argument("--verbose", action="store_true",
                        help="Print the full prompt (system + messages) sent to the LLM each call")
    args = parser.parse_args()

    if not args.no_reset:
        tools.reset_state()

    system_prompt = load_system_prompt()

    if args.prompt:
        print(f"Tool Agent Lab | custom prompt | mode={args.mode}")
        run(args.prompt, args.mode, system_prompt, stumble=False,
            verbose=args.verbose)
        return

    if args.scenario:
        sc = SCENARIOS[args.scenario]
        print(f"Tool Agent Lab | scenario {args.scenario} | mode={args.mode}")
        print(f"What to watch for: {sc['note']}")
        run(sc["prompt"], args.mode, system_prompt, stumble=sc["stumble"],
            verbose=args.verbose)
        return

    parser.error("Provide --scenario N or --prompt '...'")


if __name__ == "__main__":
    main()
