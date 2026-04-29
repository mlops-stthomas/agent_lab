# Agent Lab: Course Registration Assistant

## Overview

In this lab you'll study and run two agents that help a student register for classes. The first is a **simple tool-calling agent** that picks tools per query — it works fine for direct questions but stumbles on multi-step planning. The second wraps the same tools in a **ReAct loop** that reasons across observations — and solves what the first one couldn't.

You won't be writing the agents from scratch — both are pre-built and well-commented. Your job is to **read the code, run the test scenarios, watch what the agent does, and then poke at it with your own prompts**. The point is to feel the difference between single-step and looped tool use, and to develop intuition for where each pattern fits.

**Time:** ~90 minutes (split roughly 35 / 45 / 10 across sub-lab 1, sub-lab 2, and discussion)

## Sub-Labs

```
agent_lab/
├── 01_tool_agent/      # ~35 min — single-step tool calling
└── 02_react_agent/     # ~45 min — ReAct loop, dependent tool calls
```

Start with `01_tool_agent/` and work through its README. When you hit the scenario the tool agent can't handle, move on to `02_react_agent/`.

## Setup (do this once)

```bash
cd agent_lab
python3.10 -m venv venv          # 3.10 or newer required
source venv/bin/activate         # On Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # Then edit .env with your Gemini API key
```

Get a free Gemini API key at https://aistudio.google.com/apikey. Add it to `.env`:

```
GEMINI_API_KEY=your-key-here
GEMINI_MODEL=gemini-flash-lite-latest
```

`gemini-flash-lite-latest` is recommended — it has 15 RPM on the free tier, which is enough for the 10–20 iteration ReAct loops in sub-lab 2. If you want a more capable model and don't mind slower runs, use `gemini-flash-latest` (5 RPM).

## What You'll Learn

- How an LLM uses a **tool registry** with JSON schemas to decide what to call
- The difference between a single-shot tool agent and a ReAct loop, and *which class of problems each can solve*
- How **tool design** (batched vs. atomic, idempotent vs. not) shapes agent behavior
- Where agent **memory** lives (the prompt transcript) — and where it doesn't (between sessions)
- Why **idempotent tools** make agent retries safe

## What's Next?

A future lab adds **persistent memory** so the agent can remember things across sessions, and **multi-agent orchestration** for problems too big for a single agent.
