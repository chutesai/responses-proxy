#!/usr/bin/env python3
"""Check a run of tests/codex_e2e/run.sh: Codex listed, called and answered the calc MCP tool.

Usage: check.py OUT_DIR
"""

import glob
import json
import sys

out = sys.argv[1]
failures = []


def check(condition, message):
    print(("ok   " if condition else "FAIL ") + message)
    if not condition:
        failures.append(message)


def lines(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip().startswith("{")]


# What Codex sent the proxy, as the proxy recorded it.
codex_requests = []
for path in sorted(glob.glob(f"{out}/proxy-logs/*_request_*.json")):
    if "_backend_request_" in path:
        continue
    with open(path) as f:
        codex_requests.append(json.load(f))
backend = lines(f"{out}/work/backend-requests.jsonl")
events = lines(f"{out}/codex-events.jsonl")

check(len(codex_requests) >= 2, f"Codex sent {len(codex_requests)} requests (at least 2)")
namespaces = [t for t in codex_requests[0].get("tools", []) if t.get("type") == "namespace"] if codex_requests else []
calc = next((t for t in namespaces if t["name"] == "mcp__calc"), None)
check(calc is not None, "Codex sent the calc MCP tools as namespace mcp__calc")
if calc:
    check(
        sorted(t["name"] for t in calc["tools"]) == ["add", "echo"],
        f"namespace mcp__calc holds add and echo: {[t['name'] for t in calc['tools']]}",
    )

# Listed: the backend was offered the namespace's functions.
offered = [t["function"]["name"] for t in backend[0].get("tools", [])] if backend else []
check(
    {"mcp__calc__add", "mcp__calc__echo"} <= set(offered),
    f"backend was offered mcp__calc__add and mcp__calc__echo ({len(offered)} tools)",
)
# Codex's plain function tools reach the backend as they were.
if codex_requests and backend:
    plain = [
        (t["name"], t.get("description"), t.get("parameters"))
        for t in codex_requests[0].get("tools", [])
        if t.get("type") == "function"
    ]
    sent = {
        t["function"]["name"]: (t["function"]["name"], t["function"].get("description"), t["function"].get("parameters"))
        for t in backend[0].get("tools", [])
    }
    check(
        bool(plain) and all(sent.get(tool[0]) == tool for tool in plain),
        f"backend got Codex's {len(plain)} plain function tools unchanged",
    )

# Called: Codex ran the MCP tool the backend called.
calls = [
    e["item"]
    for e in events
    if e.get("type") == "item.completed" and e["item"].get("type") == "mcp_tool_call"
]
add_calls = [c for c in calls if c.get("server") == "calc" and c.get("tool") == "add"]
check(len(add_calls) == 1, f"Codex called calc/add once ({len(calls)} MCP calls)")
if add_calls:
    call = add_calls[0]
    check(call.get("arguments") == {"a": 2, "b": 3}, f"with arguments {call.get('arguments')}")
    texts = [c.get("text") for c in (call.get("result") or {}).get("content", [])]
    check(call.get("status") == "completed" and texts == ["5"], f"and got {call.get('status')} {texts}")

# Round trip: Codex sent the call back with its namespace, and the backend got it by its own name.
if len(codex_requests) >= 2:
    history = codex_requests[1].get("input", [])
    fc = [i for i in history if i.get("type") == "function_call"]
    out_items = [i for i in history if i.get("type") == "function_call_output"]
    check(
        [(i.get("namespace"), i.get("name")) for i in fc] == [("mcp__calc", "add")],
        f"Codex sent function_call back as {[(i.get('namespace'), i.get('name')) for i in fc]}",
    )
    check(
        [i.get("call_id") for i in out_items] == ["call_mock_add"],
        f"with function_call_output for {[i.get('call_id') for i in out_items]}",
    )
if len(backend) >= 2:
    messages = backend[1]["messages"]
    sent_calls = [c["function"]["name"] for m in messages for c in m.get("tool_calls") or []]
    tool_messages = [m for m in messages if m["role"] == "tool"]
    check(sent_calls == ["mcp__calc__add"], f"backend got the assistant call as {sent_calls}")
    results = [(m.get("tool_call_id"), m.get("name"), m.get("content")) for m in tool_messages]
    # Codex sends an MCP result as text content items, a header and then the result; the backend
    # gets their texts, one per line.
    check(
        len(results) == 1
        and results[0][:2] == ("call_mock_add", "mcp__calc__add")
        and isinstance(results[0][2], str)
        and results[0][2].splitlines()[-1] == "5",
        f"and the tool result as text {results}",
    )

# Answered: Codex's final message carries the tool's result.
answers = [
    e["item"].get("text", "")
    for e in events
    if e.get("type") == "item.completed" and e["item"].get("type") == "agent_message"
]
check(
    bool(answers) and answers[-1] == "The calc server's add tool returned 5.",
    f"Codex answered: {answers[-1] if answers else None!r}",
)

print("PASS" if not failures else f"FAILED ({len(failures)})")
sys.exit(1 if failures else 0)
