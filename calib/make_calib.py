#!/usr/bin/env python3
"""Plan step 3: calibration text rendered through the model's own chat template.
Generates thinking traces for coding (8 languages incl. Dart), maths, puzzles and tool-call turns,
then renders each conversation with /apply-template so the text is exactly what the model sees.
Usage: python3 make_calib.py http://127.0.0.1:8081 out_dir   (resumable: skips finished items)"""
from __future__ import annotations

import itertools
import json
import os
import random
import sys
import urllib.request
from typing import Any, Dict, Iterator, List, Optional, Tuple

Message = Dict[str, Any]
SEED = 38  # fixes the reasoning-effort draw per item
EFFORTS = ["xhigh", "xhigh", "medium", "low"]

LANGS = ["Python", "Dart (Flutter)", "TypeScript", "Rust", "Go", "C++", "Java", "SQL (PostgreSQL)"]
CODE = ["Implement an LRU cache with O(1) get and put, plus unit tests.",
        "Write a function that merges overlapping intervals and explain its complexity.",
        "Find and fix the bug: a binary search that loops forever when the target is absent. Show the fixed code.",
        "Implement a debounce utility and show how to test it deterministically.",
        "Parse a CSV file with quoted fields and embedded newlines without a library.",
        "Write a thread-safe rate limiter (token bucket).",
        "Refactor a 200-line function that validates a user signup form into small testable units. Sketch the code.",
        "Implement Dijkstra's algorithm on an adjacency list and return the path, not only the distance.",
        "Write a JSON pretty-printer that preserves key order and handles unicode escapes.",
        "Design a small REST endpoint for a todo list with pagination; include error handling."]
FLUTTER = ["Build a Flutter screen with a searchable ListView backed by a ChangeNotifier; include a widget test.",
           "Write a Flutter form with validation for email and password and a submit button that shows a SnackBar.",
           "Fix this Flutter issue: setState() called after dispose() in an async callback. Explain and show the fix.",
           "Implement a Riverpod-free counter app with an InheritedWidget and explain when it rebuilds."]
MATH = ["Prove that the square root of 2 is irrational.",
        "How many integers between 1 and 1000 are divisible by 3 or 5 but not by 15?",
        "Find all real x with x^4 - 5x^2 + 4 = 0.",
        "A fair die is rolled until a 6 appears. What is the expected number of rolls, and why?",
        "Compute the sum of the series 1/(n(n+1)) for n from 1 to infinity.",
        "In how many ways can 8 rooks be placed on a chessboard so that none attack each other?",
        "Find the remainder when 7^2026 is divided by 13.",
        "A triangle has sides 13, 14, 15. Find its area and the radius of its inscribed circle.",
        "Solve the recurrence a(n) = 3a(n-1) - 2a(n-2), a(0)=0, a(1)=1.",
        "Show that among any 5 points in a unit square, two are within distance sqrt(2)/2.",
        "Evaluate the integral of x*e^x from 0 to 1.",
        "How many trailing zeros does 125! have?"]
PUZZLE = ["Three boxes are labelled apples, oranges, and mixed; all labels are wrong. Drawing one fruit from one box, how do you relabel them all?",
          "ARC-style: a 3x3 grid [[0,1,0],[1,1,1],[0,1,0]] maps to [[1,0,1],[0,0,0],[1,0,1]]. Infer the rule and apply it to [[1,1,0],[0,1,0],[0,0,0]].",
          "ARC-style: each row of the input grid is shifted right by its row index (wrapping). Apply to [[1,2,3],[4,5,6],[7,8,9]].",
          "A knight and knave puzzle: A says 'B is a knave'. B says 'A and I are the same type'. What are A and B?",
          "You have 12 coins, one counterfeit (heavier or lighter). Find it in 3 weighings; describe the strategy.",
          "Which is larger: 2^100 or 3^63? Justify without a calculator.",
          "Explain whether the statement 'every continuous function is differentiable' is true, with a counterexample if not.",
          "A train leaves at 9:00 at 80 km/h; another leaves the same station at 10:00 at 100 km/h on the same track. When does the second catch up?"]
TOOLS = [{"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": p, "required": list(p)}}}
         for n, d, p in [("read_file", "Read a file from the repository", {"path": {"type": "string"}}),
                         ("run_shell", "Run a shell command in the repository and return stdout/stderr", {"command": {"type": "string"}}),
                         ("write_file", "Overwrite a file", {"path": {"type": "string"}, "content": {"type": "string"}})]]
AGENT = ["The test suite fails in tests/test_dates.py. Find the cause and fix it.",
         "Add a --verbose flag to the CLI in cli.py and update the README.",
         "flutter analyze reports 3 warnings in lib/main.dart. Fix them.",
         "The function slugify() in utils.py mishandles unicode. Fix it and add a test.",
         "Rename the class UserRepo to UserRepository across the codebase.",
         "Make the build pass: npm test fails with a TypeError in src/format.ts."]
FAKE = {"read_file": "def parse(s):\n    parts = s.split('-')\n    return int(parts[0]), int(parts[1]), int(parts[2])\n",
        "run_shell": "FAILED tests/test_dates.py::test_parse_iso - ValueError: invalid literal for int() with base 10: '05T10:00'\n1 failed, 12 passed",
        "write_file": "ok"}


def post(base: str, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
    """POST JSON to the llama-server at base and return the parsed answer."""
    r = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=3600) as f:
        return json.load(f)


def chat(base: str, msgs: List[Message], tools: Optional[List[Dict[str, Any]]] = None, effort: str = "xhigh") -> Message:
    """One assistant turn (with reasoning and tool calls, if any) for the conversation so far."""
    body = {"messages": msgs, "reasoning_effort": effort, "reasoning_budget_tokens": 2500, "max_tokens": 4000}
    if tools:
        body["tools"] = tools
    m = post(base, "/v1/chat/completions", body)["choices"][0]["message"]
    a = {"role": "assistant", "content": m.get("content") or ""}
    for k in ("reasoning_content", "tool_calls"):
        if m.get(k):
            a[k] = m[k]
    return a


def items() -> Iterator[Tuple[str, List[Message], Optional[List[Dict[str, Any]]]]]:
    """(name, opening messages, tools) of every calibration conversation, in a fixed order."""
    for i, (l, t) in enumerate(itertools.product(LANGS, CODE)):
        yield f"code{i}", [{"role": "user", "content": f"In {l}: {t}"}], None
    for i, t in enumerate(FLUTTER * 2):
        yield f"flutter{i}", [{"role": "user", "content": t}], None
    for i, t in enumerate(MATH + PUZZLE):
        yield f"reason{i}", [{"role": "user", "content": t}], None
    for i, t in enumerate(AGENT * 2):
        yield f"agent{i}", [{"role": "system", "content": "You are a coding agent working in a git repository."},
                            {"role": "user", "content": t}], TOOLS


def main(argv: Optional[List[str]] = None) -> None:
    """CLI: BASE_URL OUT_DIR. Renders every unfinished item to OUT_DIR/<name>.txt."""
    argv = sys.argv if argv is None else argv
    base, out = argv[1], argv[2]
    random.seed(SEED)  # before the first draw; only unfinished items draw (a resumed run restarts the sequence)
    os.makedirs(out, exist_ok=True)
    for name, msgs, tools in items():
        path = os.path.join(out, name + ".txt")
        if os.path.exists(path):
            continue
        effort = random.choice(EFFORTS)
        for _ in range(4 if tools else 1):  # agent: up to 4 tool rounds with fake results
            a = chat(base, msgs, tools, effort)
            msgs.append(a)
            if not a.get("tool_calls"):
                break
            for tc in a["tool_calls"]:
                msgs.append({"role": "tool", "tool_call_id": tc.get("id", "0"), "content": FAKE.get(tc["function"]["name"], "ok")})
        body = {"messages": msgs, "reasoning_effort": effort}
        if tools:
            body["tools"] = tools
        text = post(base, "/apply-template", body)["prompt"]
        with open(path + ".tmp", "w") as f:
            f.write(text)
        os.replace(path + ".tmp", path)  # atomic: an interrupted write never looks finished
        print(name, effort, len(text), flush=True)


if __name__ == "__main__":
    main()
