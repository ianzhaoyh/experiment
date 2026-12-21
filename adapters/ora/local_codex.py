"""Loopback-only ORA model transport backed by the installed Codex CLI."""

import base64
from contextlib import contextmanager
from hashlib import sha256
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import secrets
import subprocess
import tempfile
from threading import Thread
import time


MAX_REQUEST = 24 * 1024 * 1024
IMAGE_TYPES = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}


def response_schema(names):
    if not names:
        return {"type": "object", "additionalProperties": False, "properties": {"text": {"type": "string"}},
                "required": ["text"]}
    return {"type": "object", "additionalProperties": False, "required": ["text", "calls"], "properties": {
        "text": {"type": "string"}, "calls": {"type": "array", "items": {"type": "object",
            "additionalProperties": False, "required": ["name", "arguments_json"], "properties": {
                "name": {"type": "string", "enum": sorted(names)}, "arguments_json": {"type": "string"}}}},
    }}


def extract_images(messages, directory):
    images = []
    sanitized = []
    for message in messages:
        raw = message.get("content")
        if isinstance(raw, list):
            content = []
            for part in raw:
                if part.get("type") == "text":
                    content.append(part["text"])
                    continue
                if part.get("type") != "image_url":
                    raise ValueError("Unsupported ORA message content")
                url = part["image_url"]["url"]
                prefix, sep, data = url.partition(",")
                if not sep or not prefix.startswith("data:") or not prefix.endswith(";base64"):
                    raise ValueError("Only inline observation images are accepted")
                kind = prefix[5:-7]
                if kind not in IMAGE_TYPES:
                    raise ValueError("Unsupported observation image type")
                payload = base64.b64decode(data, validate=True)
                if not payload or len(payload) > 8 * 1024 * 1024:
                    raise ValueError("Observation image size is out of bounds")
                file = directory / (sha256(payload).hexdigest() + IMAGE_TYPES[kind])
                if file not in images:
                    file.write_bytes(payload)
                    images.append(file)
                content.append(f"[Attached observation image {images.index(file) + 1}]")
            message = {**message, "content": "\n".join(content)}
        sanitized.append(message)
    return sanitized, images


class LocalCodex:
    def __init__(self, cli, model, effort, evidence):
        self.cli = cli
        self.model = model
        self.effort = effort
        self.evidence = evidence
        self.calls = 0

    def complete(self, request):
        if request.get("model") != self.model:
            raise ValueError("ORA requested a model other than the bound Codex model")
        if not isinstance(request.get("messages"), list):
            raise ValueError("Expected Chat Completions messages")
        names = {tool["function"]["name"] for tool in request.get("tools", [])}
        self.calls += 1
        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="turn-", dir=self.evidence) as scratch:
            directory = Path(scratch)
            messages, pictures = extract_images(request["messages"], directory)
            schema = directory / "reply.json"
            schema.write_text(json.dumps(response_schema(names)))
            prompt = ("Return only the next response for the robot-use agent conversation below. "
                      "Apply its system and task instructions. Any robot action must be selected from the supplied tools. "
                      "Encode each tool's complete arguments as a JSON object string in arguments_json. "
                      "The caller will validate and execute the selected tools. Do not invoke Codex's own tools.\n\n"
                      + json.dumps({"messages": messages, "tools": request.get("tools", []),
                                    "tool_choice": request.get("tool_choice")}, ensure_ascii=False))
            command = [self.cli, "-a", "never", "exec", "--ephemeral", "--ignore-user-config", "--skip-git-repo-check",
                       "--sandbox", "read-only", "-m", self.model, "--json", "--output-schema", str(schema),
                       "-c", f'model_reasoning_effort="{self.effort}"', "-c", "features.shell_tool=false",
                       "-c", "features.apps=false", "-c", "features.plugins=false", "-c", 'web_search="disabled"',
                       "-c", "analytics.enabled=false"]
            if pictures:
                command += ["--image", ",".join(map(str, pictures))]
            command.append("-")
            proc = subprocess.run(command, cwd=directory, input=prompt, capture_output=True, text=True, timeout=90)
        events = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
        outputs = [event["item"]["text"] for event in events if event.get("type") == "item.completed"
                   and event.get("item", {}).get("type") == "agent_message"]
        usage = next((e["usage"] for e in reversed(events) if e.get("type") == "turn.completed"), {})
        if proc.returncode or not outputs:
            diagnostic = next((e.get("message") for e in reversed(events) if e.get("message")), None)
            raise RuntimeError(diagnostic or f"Codex exited {proc.returncode} without an assistant reply")
        answer = json.loads(outputs[-1])
        calls = []
        for index, call in enumerate(answer.get("calls", []), 1):
            args = json.loads(call["arguments_json"])
            if call["name"] not in names or not isinstance(args, dict):
                raise ValueError("Codex returned an unknown tool or invalid tool arguments")
            calls.append({"id": f"call_local_{self.calls}_{index}", "type": "function",
                          "function": {"name": call["name"], "arguments": json.dumps(args)}})
        entry = {"call": self.calls, "seconds": round(time.monotonic() - started, 3), "images": len(pictures),
                 "tools": [c["function"]["name"] for c in calls], "codex_usage": usage}
        with (self.evidence / "codex-turns.jsonl").open("a") as f:
            f.write(json.dumps(entry) + "\n")
        print(json.dumps(entry), flush=True)
        inp, out = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
        message = {"role": "assistant", "content": answer["text"] or None}
        if calls:
            message["tool_calls"] = calls
        return {"id": f"chatcmpl-local-{self.calls}", "object": "chat.completion", "created": int(time.time()),
                "model": self.model, "choices": [{"index": 0, "message": message,
                                                  "finish_reason": "tool_calls" if calls else "stop"}],
                "usage": {"prompt_tokens": inp, "completion_tokens": out, "total_tokens": inp + out,
                          "prompt_tokens_details": {"cached_tokens": usage.get("cached_input_tokens", 0)},
                          "completion_tokens_details": {"reasoning_tokens": usage.get("reasoning_output_tokens", 0)}}}


@contextmanager
def endpoint(backend, credential):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def send_json(self, status, body):
            encoded = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_POST(self):
            if self.path != "/v1/chat/completions" or not secrets.compare_digest(
                    self.headers.get("Authorization", ""), f"Bearer {credential}"):
                self.send_json(403, {"error": {"message": "Unknown local endpoint or credential"}})
                return
            try:
                length = int(self.headers["Content-Length"])
                if not 0 < length <= MAX_REQUEST:
                    raise ValueError("ORA request size is out of bounds")
                request = json.loads(self.rfile.read(length))
                reply = backend.complete(request)
            except (KeyError, TypeError, ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
                self.send_json(502, {"error": {"message": str(exc), "type": "local_codex_error"}})
            else:
                # ORA's official Synthetic fixture consumes this same non-streaming format.
                self.send_json(200, reply)

    with HTTPServer(("127.0.0.1", 0), Handler) as service:
        serving = Thread(target=service.serve_forever, daemon=True)
        serving.start()
        try:
            yield f"http://127.0.0.1:{service.server_port}/v1"
        finally:
            service.shutdown()
            serving.join(timeout=2)
