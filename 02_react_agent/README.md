# Sub-Lab 2: ReAct Agent

## Overview

This sub-lab wraps the same six tools from sub-lab 1 in a **ReAct loop**: in each turn the model emits a brief thought plus a single action, the harness executes it, and the observation feeds back into the next turn. Same student, same tools, same data — but the loop turns the simple agent into something that can actually solve the planning prompt sub-lab 1 stumbled on.

You'll read the loop, run a few scenarios, and watch the trace evolve in real time.

**Time:** ~45 minutes

## Learning Objectives

- Read a real ReAct loop: think → act → observe → repeat
- See what makes ReAct work where a single-step tool agent can't: **dependent tool calls** chained through observation
- Identify where agent "memory" lives (in the prompt's growing transcript)
- Understand why agents need a `max_iterations` safety bound

## Recap of the Stumble

Sub-lab 1's scenario 4:

> *"Help me register for 3 CS courses next semester that fit my schedule and satisfy my prereqs."*

The single-step tool agent searched the catalog, then *wanted* to call `check_prereqs`, `check_schedule_conflict`, and `enroll` — but the harness doesn't loop. So nothing got registered. ReAct fixes this by adding a loop: each tool call's result becomes a new observation in the next turn, and the model decides what to call next based on what it just saw.

## Architecture

```
                     user prompt
                         |
                         v
         +-------------------------------+
         |     ReAct Agent loop          |
         |                               |
         |    +----------------------+   |   each iteration:
         |    | provider.generate()  |   |   1. model emits thought + tool_call(s)
         |    +----------------------+   |   2. dispatch each tool
         |              |                |   3. append observation(s) to messages
         |              v                |   4. loop back (or terminate)
         |    +----------------------+   |
         |    |    tools.dispatch    |   |   Loop terminates when:
         |    +----------------------+   |   - model emits NO tool_call
         |              |                |     (final answer reached)
         |              v                |   - max_iterations is hit
         |    +----------------------+   |     (safety bound)
         |    |  append to messages  |   |
         |    +----------------------+   |
         |              |                |
         |       (loop)                  |
         +-------------------------------+
                         |
                         v
                  final text answer
```

The "memory" of the agent **is** the `messages` list — a growing transcript of user prompt + each turn's thought, action, and observation. This lives only in the prompt context window. When the loop ends, the memory is gone. (That's a setup for the future memory-systems lab.)

## Project Structure

```
02_react_agent/
├── main.py                        # Entry point
├── src/
│   ├── agent.py                   # The ReAct Agent — read this!
│   ├── tools.py                   # Same tools as sub-lab 1
│   └── llm_provider.py            # Same GeminiProvider as sub-lab 1
├── data/
│   ├── courses.json               # Same catalog
│   ├── students.seed.json         # Read-only seed
│   └── students.json              # Live mutable state
└── prompts/
    └── templates.json             # ReAct system prompt (asks for thought + action)
```

## Lab Instructions

### Step 1 — Read the code (~10 min)

Open `src/agent.py`. The two key methods:

- **`step(messages)`** — one iteration. Calls the LLM, dispatches each tool the model emitted, appends the model + tool messages to `messages` (the growing transcript). Mutates messages in place.
- **`run(user_prompt)`** — the actual loop. Initializes messages with the user prompt, calls `step` repeatedly, builds a trace for display, and returns when the model emits no more tool calls (or when `max_iterations` is hit).

Notice the `raw` field — same purpose as sub-lab 1, preserves Gemini's `thought_signature` so each turn's history can be replayed faithfully.

Also open `prompts/templates.json` and read the system prompt. It asks the model to (a) think briefly before each action, (b) verify before enrolling, and (c) NEVER ask the student questions. Without that last instruction, smaller models love to say "could you tell me which courses you want?" instead of using their tools.

### Step 2 — Run the scenarios

#### Scenario 1 — Simple lookup (warmup)

```bash
python main.py --scenario 1
```

Prompt: *"What are the prerequisites for CS3500?"*

**What to watch for:** ~2 iterations. The model calls one tool, observes, then produces a final answer. The loop terminates immediately when the model has the info it needs.

#### Scenario 2 — The planning prompt (the headline)

```bash
python main.py --scenario 2
```

Prompt: *"Help me register for 3 CS courses next semester that fit my schedule and satisfy my prereqs."*

**What to watch for:** 10–20 iterations. The model:
1. Searches the 3000- and 4000-level CS catalogs
2. Tries `check_prereqs` on several candidates — some pass, some fail (CS3000 and CS3500 require CS2200 which the student hasn't completed)
3. Detects that CS4200 conflicts with the student's existing ENGL1010 in a `check_schedule_conflict` batch — pivots and re-checks without it
4. Maybe checks seats individually
5. Enrolls each surviving course
6. Produces a final summary

Compare the trace to sub-lab 1's scenario 4 stumble. **Same prompt, same tools, same model — what changed is the loop.**

After the run, the lab prints the **final state for STU001** and verifies each new enrollment. Expect `Result: 3/3 valid`.

#### Scenario 3 — Tighter constraints

```bash
python main.py --scenario 3
```

Prompt: *"I want to take exactly 9 credits next semester (3 courses) across at least 2 different departments. They must satisfy my prereqs and not conflict with my current schedule."*

**What to watch for:** Cross-department reasoning. The model has to broaden its search beyond CS. How does it pick? Does it use `search_courses` for multiple departments? Does it count credits correctly?

#### Scenario 4 — Missing capability

```bash
python main.py --scenario 4
```

Prompt: *"Drop ENGL1010 and replace it with the easiest 1000-level course that doesn't conflict with my remaining schedule."*

**What to watch for:** There is **no `drop_course` tool**. Watch how the agent handles a missing capability — does it ask the student, fabricate a tool call, or pivot to something it can do?

### Step 3 — Try your own prompts (~10 min)

```bash
python main.py --prompt "Find me 4 courses for next semester totaling 12-13 credits"
python main.py --prompt "Pick 3 courses that meet only on Tuesdays and Thursdays"
python main.py --prompt "What's the absolute earliest class I could add without conflict?"
```

Watch the trace. Notice when the model **batches** efficiently vs when it does sequential checks. Notice when it **retries** after an observation surprises it.

### Step 4 — Idempotency demo (~5 min)

```bash
python main.py --scenario 2 --no-reset
```

Re-run scenario 2 without resetting. The agent's `enroll()` calls now return `status="already_enrolled"` for any course already in the student's record. **No double-enrollment, no errors.** That's a property of the tool design (idempotency), not the agent. Without it, ReAct retries would corrupt state.

### Discussion (~10 min)

- Look at `data/students.json` after a successful run — the agent actually changed the world (mutated the file). The trace shows you exactly what it did.
- Where is the agent's memory? In the `messages` list — the conversation transcript that grows each iteration and is passed back to the model on the next call. When the process ends, it's gone. (Cliffhanger: the memory-systems lab will fix that.)
- What if `max_iterations` were 5? Re-run with `--max-iterations 5` and see what happens with scenario 2. Bounded execution is critical — agents can otherwise loop forever on a problem they can't solve.

## Stretch Goals

1. **Print the final `messages` list** — modify `main.py` to dump messages after the run. See exactly what's in the prompt context. This is the agent's "memory."
2. **Add cycle detection** — track recent actions and abort if the model calls the same tool with the same args N times in a row.
3. **Lower max_iterations** to 3 — watch the agent fail scenario 2 and see what partial work is in the trace.
4. **Add a `drop_course` tool** to `src/tools.py`, then re-run scenario 4. Does the agent now use it correctly?
5. **Ablate the system prompt** — remove the "verify prereqs and conflicts BEFORE enrolling" line. Does the model still verify? What does that tell you about prompt design vs. tool design?

## What's Next?

The ReAct agent's memory dies when the loop ends. A future lab adds:
- Working memory: a summary the agent maintains across turns
- Long-term memory: stored across sessions (vector DB, profile, etc.)

Multi-agent orchestration (multiple specialists collaborating) is another future step.

## Troubleshooting

**"reached max_iterations"** — the model didn't terminate. Either the prompt is too hard, the tools aren't sufficient, or `max_iterations` is too low. Inspect the trace to see where it got stuck. Try `--max-iterations 30`.

**"429 RESOURCE_EXHAUSTED"** — you're rate-limited. Default model `gemini-flash-lite-latest` is 15 RPM, enough for one full scenario per minute or so. Wait, or switch models.

**"503 UNAVAILABLE"** — Gemini's having a moment. Retry in 30s.

**"already enrolled in X"** — passing `--no-reset`. Default behavior resets the seed, so just omit the flag.
