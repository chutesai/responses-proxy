#!/usr/bin/env python3
"""A scripted Chat Completions backend for the Codex end-to-end test.

It records every request body as one JSON line in the file named by RECORD and streams:
- after a tool result: a text answer that quotes the result's last line;
- when the request offers `mcp__calc__add` (the calc MCP server's `add`, as the proxy names it):
  a call to it with {"a": 2, "b": 3}, the arguments split over two deltas;
- otherwise: a text answer saying the tool was not offered.
"""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

RECORD = os.environ.get("RECORD", "/work/backend-requests.jsonl")
TOOL = "mcp__calc__add"


def chunk(delta=None, finish_reason=None, usage=None):
    body = {
        "id": "chatcmpl-mock",
        "object": "chat.completion.chunk",
        "model": "mock-model",
        "choices": [] if usage else [{"index": 0, "delta": delta or {}, "finish_reason": finish_reason}],
    }
    if usage:
        body["usage"] = usage
    return body


def text_reply(text):
    return [
        chunk({"role": "assistant", "content": text}),
        chunk(finish_reason="stop"),
    ]


def tool_call_reply():
    call = {"index": 0, "id": "call_mock_add", "type": "function", "function": {"name": TOOL, "arguments": ""}}
    return [
        chunk({"role": "assistant", "tool_calls": [call]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"a": 2, '}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"b": 3}'}}]}),
        chunk(finish_reason="tool_calls"),
    ]


def reply_for(body):
    messages = body.get("messages") or []
    last = messages[-1] if messages else {}
    if last.get("role") == "tool":
        # Codex puts a header before an MCP tool's result; the result is the last line.
        result = str(last.get("content")).strip().splitlines()[-1]
        return text_reply(f"The calc server's add tool returned {result}.")
    names = [tool["function"]["name"] for tool in body.get("tools") or []]
    if TOOL in names:
        return tool_call_reply()
    return text_reply(f"The tool {TOOL} was not offered.")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_json(self, value):
        data = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/v1/models"):
            self.send_json({"data": [{"id": "mock-model", "supported_features": ["tools"]}]})
        else:
            self.send_error(404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        with open(RECORD, "a") as record:
            record.write(json.dumps(body) + "\n")
        chunks = reply_for(body) + [chunk(usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for item in chunks:
            self.wfile.write(f"data: {json.dumps(item)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


port = int(sys.argv[1]) if len(sys.argv) > 1 else 9000
ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
