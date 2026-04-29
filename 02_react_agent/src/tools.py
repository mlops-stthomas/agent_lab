"""
Tool Registry & Tool Implementations - PRE-BUILT.

You do NOT need to modify this file. Read through it to understand:
  1. How the @tool decorator turns a Python function into an LLM-callable tool.
  2. The six tools available to the agent (search, get, check, enroll, etc).
  3. How tool state lives (in-memory dict, written through to students.json).

Idempotency: every tool here is idempotent — calling it N times with the
same arguments has the same effect as calling it once. The mutating tool
(enroll) handles re-enrollment by returning status='already_enrolled'
without changing state. Read-only tools are naturally idempotent.
"""

import json
import inspect
import shutil
from pathlib import Path
from typing import Callable, get_type_hints, get_args, get_origin

DATA_DIR = Path(__file__).parent.parent / "data"
SEED_FILE = DATA_DIR / "students.seed.json"
LIVE_FILE = DATA_DIR / "students.json"

_STUDENTS: dict = {}
_COURSES: dict = {}

_TOOLS: dict[str, Callable] = {}
TOOLS_SCHEMA: list[dict] = []


def reset_state():
    """Copy seed -> live, then load both files into memory.

    Called by main.py at the start of each run (unless --no-reset).
    """
    shutil.copyfile(SEED_FILE, LIVE_FILE)
    _load_state()


def _load_state():
    global _STUDENTS, _COURSES
    with open(LIVE_FILE) as f:
        _STUDENTS = {s["id"]: s for s in json.load(f)["students"]}
    with open(DATA_DIR / "courses.json") as f:
        _COURSES = {c["id"]: c for c in json.load(f)}


def _persist_students():
    """Write the in-memory students state back to students.json."""
    payload = {"students": list(_STUDENTS.values())}
    with open(LIVE_FILE, "w") as f:
        json.dump(payload, f, indent=2)


# ---------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------

def tool(description: str):
    """Decorator: register a function as a tool the LLM can call.

    Inspects the function signature + type hints to build a JSON-schema
    parameter declaration. The schema goes into TOOLS_SCHEMA, which the
    LLM provider passes to the model.
    """
    def decorator(fn):
        TOOLS_SCHEMA.append(_build_schema(fn, description))
        _TOOLS[fn.__name__] = fn
        return fn
    return decorator


def _build_schema(fn, description: str) -> dict:
    sig = inspect.signature(fn)
    hints = get_type_hints(fn)
    properties = {}
    required = []
    for name, param in sig.parameters.items():
        ptype = hints.get(name, str)
        prop = _python_to_json_schema(ptype)
        properties[name] = prop
        if param.default is inspect.Parameter.empty:
            required.append(name)
    return {
        "name": fn.__name__,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required,
        },
    }


def _python_to_json_schema(t) -> dict:
    origin = get_origin(t)
    if origin is list:
        item_type = get_args(t)[0]
        return {"type": "array", "items": _python_to_json_schema(item_type)}
    # Strip Optional / Union[X, None]
    args = get_args(t)
    if args and type(None) in args:
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _python_to_json_schema(non_none[0])
    if t is int:
        return {"type": "integer"}
    if t is float:
        return {"type": "number"}
    if t is bool:
        return {"type": "boolean"}
    return {"type": "string"}


def dispatch(name: str, args: dict) -> dict | list:
    """Execute a tool by name with the given args. Returns the tool's result."""
    if name not in _TOOLS:
        return {"error": f"Unknown tool: {name}"}
    try:
        return _TOOLS[name](**args)
    except TypeError as e:
        return {"error": f"Invalid args for {name}: {e}"}


def get_student(student_id: str) -> dict | None:
    """Helper for main.py to inspect post-run state. Not registered as a tool."""
    return _STUDENTS.get(student_id)


def get_course(course_id: str) -> dict | None:
    """Helper for main.py verification. Not registered as a tool."""
    return _COURSES.get(course_id)


# ---------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------

@tool("Search the course catalog. Returns courses matching the given department, optionally filtered by level (e.g. 3000 for 3000-level courses).")
def search_courses(department: str, level: int | None = None) -> list[dict]:
    results = []
    for c in _COURSES.values():
        if c["department"].upper() != department.upper():
            continue
        if level is not None and c["level"] != level:
            continue
        results.append({
            "id": c["id"],
            "name": c["name"],
            "level": c["level"],
            "credits": c["credits"],
            "prereqs": c["prereqs"],
            "schedule": c["schedule"],
        })
    return results


@tool("Get full details for a single course by its course ID (e.g. 'CS3500').")
def get_course_details(course_id: str) -> dict:
    if course_id not in _COURSES:
        return {"error": f"Course not found: {course_id}"}
    return _COURSES[course_id]


@tool("Check whether a student has completed all prerequisites for a course. Returns ok=true if all prereqs are met, otherwise lists the missing course IDs.")
def check_prereqs(student_id: str, course_id: str) -> dict:
    if student_id not in _STUDENTS:
        return {"error": f"Student not found: {student_id}"}
    if course_id not in _COURSES:
        return {"error": f"Course not found: {course_id}"}
    student = _STUDENTS[student_id]
    course = _COURSES[course_id]
    completed = set(student["completed_courses"])
    missing = [p for p in course["prereqs"] if p not in completed]
    return {"ok": not missing, "missing": missing}


@tool("Check whether a list of proposed course IDs creates any schedule conflicts for the student. Compares against the student's current enrollment AND checks the proposed courses against each other.")
def check_schedule_conflict(student_id: str, course_ids: list[str]) -> dict:
    if student_id not in _STUDENTS:
        return {"error": f"Student not found: {student_id}"}
    student = _STUDENTS[student_id]

    items = []
    for cid in student["current_enrollment"]:
        if cid in _COURSES:
            items.append((cid, _COURSES[cid]["schedule"], "current"))
    for cid in course_ids:
        if cid not in _COURSES:
            return {"error": f"Course not found: {cid}"}
        items.append((cid, _COURSES[cid]["schedule"], "proposed"))

    conflicts = []
    for i, (a_id, a_sch, a_kind) in enumerate(items):
        for b_id, b_sch, b_kind in items[i + 1:]:
            if _schedules_overlap(a_sch, b_sch):
                conflicts.append({
                    "course_a": a_id,
                    "course_b": b_id,
                    "kind": f"{a_kind} vs {b_kind}",
                })
    return {"ok": not conflicts, "conflicts": conflicts}


@tool("Get the number of seats remaining in a course.")
def get_seats_remaining(course_id: str) -> dict:
    if course_id not in _COURSES:
        return {"error": f"Course not found: {course_id}"}
    c = _COURSES[course_id]
    return {
        "course_id": course_id,
        "remaining": c["capacity"] - c["enrolled_count"],
        "capacity": c["capacity"],
    }


@tool("Enroll a student in a course. Validates prereqs, schedule conflicts (against current enrollment), and seat availability before committing. Idempotent: re-enrolling in an already-enrolled course returns status='already_enrolled' without changing state.")
def enroll(student_id: str, course_id: str) -> dict:
    if student_id not in _STUDENTS:
        return {"ok": False, "reason": f"student_not_found: {student_id}"}
    if course_id not in _COURSES:
        return {"ok": False, "reason": f"course_not_found: {course_id}"}

    student = _STUDENTS[student_id]
    if course_id in student["current_enrollment"]:
        return {"ok": True, "status": "already_enrolled", "course_id": course_id}

    course = _COURSES[course_id]
    completed = set(student["completed_courses"])
    missing = [p for p in course["prereqs"] if p not in completed]
    if missing:
        return {
            "ok": False,
            "reason": f"missing_prereq: {','.join(missing)}",
            "course_id": course_id,
        }

    for cid in student["current_enrollment"]:
        if cid in _COURSES and _schedules_overlap(_COURSES[cid]["schedule"], course["schedule"]):
            return {
                "ok": False,
                "reason": f"schedule_conflict_with: {cid}",
                "course_id": course_id,
            }

    if course["enrolled_count"] >= course["capacity"]:
        return {"ok": False, "reason": "no_seats_remaining", "course_id": course_id}

    student["current_enrollment"].append(course_id)
    _persist_students()
    return {"ok": True, "status": "enrolled", "course_id": course_id}


# ---------------------------------------------------------------
# Schedule helpers (not registered tools)
# ---------------------------------------------------------------

def _schedules_overlap(a: dict, b: dict) -> bool:
    if not (set(a["days"]) & set(b["days"])):
        return False
    return _to_min(a["start_time"]) < _to_min(b["end_time"]) and \
           _to_min(b["start_time"]) < _to_min(a["end_time"])


def _to_min(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


# Load state at import time so tools work without explicit reset
if SEED_FILE.exists():
    if not LIVE_FILE.exists():
        shutil.copyfile(SEED_FILE, LIVE_FILE)
    _load_state()
