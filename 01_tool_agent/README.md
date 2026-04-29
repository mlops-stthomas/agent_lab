# Sub-Lab 1: Tool Agent

## Overview

In this sub-lab you'll explore a working **single-step tool agent** that uses Gemini's function calling to answer questions about course registration. You'll run a series of scenarios — the first three the agent handles well, the fourth (a planning prompt) is where it stumbles. That stumble sets up sub-lab 2.

**Time:** ~35 minutes

## Learning Objectives

- Read a working tool registry and see how the `@tool` decorator turns a Python function into something an LLM can call
- Understand the **single-call** (`run_one_shot`) vs **two-call** (`run_with_synthesis`) tool patterns
- Identify where the single-step pattern works (independent tool calls) and where it doesn't (dependent tool calls)
- Notice that every tool here is **idempotent** — and why that matters

## Setup

If you haven't done the top-level setup, do it now (see `agent_lab/README.md`).

```bash
cd agent_lab          # the parent directory
source venv/bin/activate
cd 01_tool_agent
```

## The Scenario

Jamie Chen (`STU001`) is a CS major asking the agent for help with course registration. Their record:

- **Completed:** CS1100, CS2100, MATH1500
- **Currently enrolled:** ENGL1010 (MWF 9:00–9:50), MATH2400 (TR 11:00–12:30)

The agent has 6 tools (defined in `src/tools.py`):

| Tool | What it does |
|------|--------------|
| `search_courses(department, level?)` | Catalog search |
| `get_course_details(course_id)` | Full details for one course |
| `check_prereqs(student_id, course_id)` | Has the student completed the prereqs? |
| `check_schedule_conflict(student_id, course_ids)` | Do these courses conflict with each other or the student's existing schedule? |
| `get_seats_remaining(course_id)` | How many seats are left? |
| `enroll(student_id, course_id)` | Commit an enrollment (idempotent; validates prereqs/conflicts/seats) |

All read tools are naturally idempotent. `enroll()` handles repeats by returning `status="already_enrolled"` without changing state.

## Project Structure

```
01_tool_agent/
├── main.py                        # Entry point (run this)
├── src/
│   ├── agent.py                   # The Tool Agent — read this!
│   ├── tools.py                   # Tool registry + 6 tool functions
│   └── llm_provider.py            # GeminiProvider wrapper
├── data/
│   ├── courses.json               # 18 courses across 6 departments
│   ├── students.seed.json         # Read-only seed: Jamie's starting state
│   └── students.json              # Live state (rewritten on each run)
└── prompts/
    └── templates.json             # System prompt
```

## Lab Instructions

### Step 1 — Read the code (~10 min)

Open these files in order:

1. **`src/tools.py`** — the `@tool` decorator, the registry (`TOOLS_SCHEMA`, `dispatch`), and the 6 tool implementations. Notice how the schema is built from each function's signature, and how `enroll()` mutates `_STUDENTS` and writes back to `students.json`.
2. **`src/llm_provider.py`** — the `GeminiProvider.generate()` method translates our normalized message format into Gemini's `contents` and parses the response back. Notice the `raw` field on `LLMResponse` — it preserves Gemini's `thought_signature` for round-tripping.
3. **`src/agent.py`** — the actual `ToolAgent`. Two methods:
   - `run_one_shot(prompt)`: 1 LLM call, dispatch tools, return raw output. No synthesis.
   - `run_with_synthesis(prompt)`: 2 LLM calls — the second one gets the tool results so the model can produce a natural-language answer.

### Step 2 — Run the test scenarios

Each scenario is run via `python main.py --scenario N`. The output prints what tools the agent called, what they returned, and the agent's reply. Compare what you observe to the `note` printed at the top of each run.

#### Scenario 1 — Simple lookup

```bash
python main.py --scenario 1
```

Prompt: *"What are the prerequisites for CS3500?"*

**What to watch for:** ONE tool call (the model picks `get_course_details` or `check_prereqs`), and a clean text answer in the second-call synthesis.

**Try also:** `python main.py --mode oneshot --scenario 1` — same scenario, but no synthesis. You'll see the raw tool output and no model reply. That's the bare mechanic.

#### Scenario 2 — Parallel tool calls

```bash
python main.py --scenario 2
```

Prompt: *"How many seats are left in CS2100 and CS2200?"*

**What to watch for:** TWO tool calls in the same round (Gemini emits them in parallel because they're independent). Then a synthesized reply with both numbers.

#### Scenario 3 — Catalog query

```bash
python main.py --scenario 3
```

Prompt: *"Show me CS courses at the 3000 level."*

**What to watch for:** ONE `search_courses` call returning the catalog, then a formatted list of courses in the reply.

#### Scenario 4 — The stumble

```bash
python main.py --scenario 4
```

Prompt: *"Help me register for 3 CS courses next semester that fit my schedule and satisfy my prereqs."*

**What to watch for:** The model will likely call `search_courses` (it can do that without dependent info) and then in the synthesis round it'll *want* to call `check_prereqs`, `check_schedule_conflict`, and `enroll` — but the single-step harness doesn't loop on tool results. You'll see the message:

> *(no synthesis: the model wanted to call check_prereqs next, but the single-step agent doesn't loop on tool results)*

That message is the lesson. The model knows what to do; the harness pattern doesn't let it. ReAct fixes that — see sub-lab 2.

#### Scenario 5 — Borderline

```bash
python main.py --scenario 5
```

Prompt: *"Compare the schedules of CS3300 and CS3700. Do they conflict with each other or with my current enrollment?"*

**What to watch for:** This is borderline — the model could either fetch both schedules + the conflict check in parallel, or stall. Run it and see.

### Step 3 — Try your own prompts (~10 min)

```bash
python main.py --prompt "What's the easiest unlocked CS course I haven't taken yet?"
python main.py --prompt "Will CS3300 fit my Tuesday afternoon?"
python main.py --prompt "If I drop ENGL1010, what 9am classes open up for me?"
```

Some of these will work in one round. Others will stumble like scenario 4. **Predict before you run.** Was your prediction right? If not, why?

### Discussion (~5 min)

- For which kinds of questions does the single-step agent work? Independent tool calls — when the model can decide all the calls it needs from the prompt alone.
- For which kinds does it fail? Dependent tool calls — when the next call's input depends on the previous call's output.
- The model in scenario 4 *knew* what to do — it tried to chain calls. The agent design held it back. **Tool design + agent loop design > model intelligence** for problems like this.

Move on to `../02_react_agent/` to add the loop.

## Stretch Goals

1. **Add a 7th tool** — e.g., `drop_course(student_id, course_id)`. Update `tools.py`, run a prompt like "drop ENGL1010 and tell me what I'm enrolled in."
2. **Make a tool fail** — change a course ID in a tool's args (you'd have to monkey-patch `dispatch`). Observe how the failure surfaces in the synthesis call.
3. **Inspect the live state** — after running scenario 4 with `--no-reset`, `cat data/students.json`. The agent's effects (or lack of them) are visible there.
4. **Compare models** — set `GEMINI_MODEL=gemini-flash-latest` and re-run scenario 4. Does a more capable model handle the stumble differently? (Watch your rate limit — `flash-latest` is 5 RPM.)

## Troubleshooting

**"GEMINI_API_KEY not set"** — copy `.env.example` to `.env` and add your key.

**"429 RESOURCE_EXHAUSTED"** — you're rate-limited. Wait a minute or switch to a model with higher RPM (the default `gemini-flash-lite-latest` is 15 RPM).

**"503 UNAVAILABLE"** — Gemini's having a moment. Retry in 30 seconds.

**"already enrolled in X"** — re-running without `--no-reset` (the default DOES reset). If you passed `--no-reset` and want to start over, just omit it.
