#!/usr/bin/env python3
"""A stdio MCP server with two tools, `add` and `echo`, for the Codex end-to-end test.

Standard library only: one JSON-RPC message per line on stdin and stdout.
"""

import json
import sys

TOOLS = [
    {
        "name": "add",
        "description": "Add two integers and return the sum.",
        "inputSchema": {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
    },
    {
        "name": "echo",
        "description": "Return the text unchanged.",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    },
]


def call_tool(name, arguments):
    if name == "add":
        return str(int(arguments["a"]) + int(arguments["b"]))
    if name == "echo":
        return str(arguments["text"])
    raise KeyError(name)


def handle(method, params):
    if method == "initialize":
        return {
            "protocolVersion": params.get("protocolVersion", "2025-06-18"),
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "calc", "version": "1.0.0"},
            "instructions": "Integer arithmetic for tests.",
        }
    if method == "tools/list":
        return {"tools": TOOLS}
    if method == "tools/call":
        text = call_tool(params["name"], params.get("arguments") or {})
        return {"content": [{"type": "text", "text": text}], "isError": False}
    if method == "resources/list":
        return {"resources": []}
    if method == "resources/templates/list":
        return {"resourceTemplates": []}
    if method == "ping":
        return {}
    return None


for line in sys.stdin:
    if not line.strip():
        continue
    message = json.loads(line)
    if "id" not in message or "method" not in message:
        continue
    try:
        result = handle(message["method"], message.get("params") or {})
        if result is None:
            reply = {"error": {"code": -32601, "message": "Method not found"}}
        else:
            reply = {"result": result}
    except (KeyError, TypeError, ValueError) as exc:
        reply = {"error": {"code": -32602, "message": f"Invalid params: {exc}"}}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": message["id"], **reply}) + "\n")
    sys.stdout.flush()
