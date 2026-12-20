"""Use the installed Codex CLI as HexaShell's model transport for the pilot."""

import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from hexashell.runtime.llm import GatewayError, Reply


REPLY_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["text", "calls"],
    "properties": {
        "text": {"type": "string"},
        "calls": {
            "type": "array",
            "items": {
                "type": "object", "additionalProperties": False,
                "required": ["name", "code", "status", "summary"],
                "properties": {
                    "name": {"enum": ["python", "finish"]},
                    "code": {"type": "string"},
                    "status": {"type": "string"},
                    "summary": {"type": "string"},
                },
            },
        },
    },
}


class CodexGateway:
    def __init__(self, base_url, api_key, model, *, reasoning_effort, request_timeout_s, log, **kwargs):
        self.model = model
        self.effort = reasoning_effort
        self.request_timeout_s = request_timeout_s
        self.log = log
        self.cli = os.environ["HEXA_CODEX_BIN"]
        state_root = os.environ.get("HEXA_CODEX_STATE_ROOT")
        self.root = Path(tempfile.mkdtemp(prefix="hexa-codex-", dir=state_root))
        self.home = self.root / "codex"
        self.home.mkdir(mode=0o700)
        self.view = self.root / "observation"
        self.view.mkdir(mode=0o700)
        (self.home / "auth.json").symlink_to(Path(os.environ["HEXA_CODEX_LOGIN"]).resolve(strict=True))
        self.schema = self.root / "reply.json"
        self.schema.write_text(json.dumps(REPLY_SCHEMA))

    def settings(self):
        return {"transport": "native Codex CLI, ephemeral stateless requests", "model": self.model,
                "reasoning_effort": self.effort}

    def close(self):
        shutil.rmtree(self.root)

    def prompt(self, messages, tools):
        text = ["You are the model in the robot agent harness below. Follow its system and task instructions. "
                "Return the requested tool calls as JSON in the output schema. The harness, not this CLI, "
                "executes those calls. Leave the unused call fields empty. Do not use CLI tools.",
                "Tool declarations:\n" + json.dumps(tools)]
        pictures = []
        for message in messages:
            text.append(f"\n[{message['role'].upper()}]")
            content = message.get("content") or ""
            if isinstance(content, str):
                text.append(content)
            else:
                for part in content:
                    if part["type"] == "text":
                        text.append(part["text"])
                    elif part["type"] == "image_url":
                        raw = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
                        image = self.view / (hashlib.sha256(raw).hexdigest() + ".jpg")
                        if not image.exists():
                            image.write_bytes(raw)
                        pictures.append(image)
                        text.append(f"[Attached picture {len(pictures)}]")
            if message.get("tool_calls"):
                text.append(json.dumps(message["tool_calls"]))
            if message.get("tool_call_id"):
                text.append(f"[Result for {message['tool_call_id']}]")
        text.append("\nRespond now with the next tool call or calls for the latest robot state.")
        return "\n".join(text), pictures

    def ask(self, messages, tools, *, deadline, stop, **kwargs):
        started = time.monotonic()
        if stop():
            raise GatewayError("Episode over", "stopped")
        prompt, pictures = self.prompt(messages, tools)
        command = [self.cli, "exec", "--ephemeral", "--ignore-user-config", "--skip-git-repo-check",
                   "--sandbox", "read-only", "-c", "features.shell_tool=false", "-c", "features.apps=false",
                   "-c", "features.plugins=false", "-c", "features.remote_plugin=false", "-c", 'web_search="disabled"',
                   "-c", "analytics.enabled=false", "-c", 'otel.exporter="none"',
                   "-c", 'otel.trace_exporter="none"', "-c", 'otel.metrics_exporter="none"',
                   "-c", f'model_reasoning_effort="{self.effort}"', "-m", self.model, "--json",
                   "--output-schema", str(self.schema)]
        if pictures:
            command += ["--image", ",".join(map(str, pictures))]
        command += ["-"]
        env = {**os.environ, "CODEX_HOME": str(self.home)}
        request_deadline = min(deadline, started + self.request_timeout_s)
        for attempt in range(4):
            remaining = request_deadline - time.monotonic()
            if remaining <= 0 or stop():
                raise GatewayError("Request budget reached", "time")
            try:
                run = subprocess.run(command, input=prompt, text=True, capture_output=True, cwd=self.view,
                                     env=env, timeout=remaining)
            except subprocess.TimeoutExpired:
                if time.monotonic() >= deadline:
                    raise GatewayError("Codex request reached the episode deadline", "time") from None
                raise GatewayError("Codex request did not return before its connection timeout", "failing") from None
            startup_log = run.stderr + run.stdout
            turn_events = ('"turn.started"', '"turn.completed"', '"agent_message"')
            failed_to_start = (
                run.returncode and not any(event in run.stdout for event in turn_events)
                and any(error in startup_log for error in (
                    "thread startup task stopped before completing",
                    "Resource temporarily unavailable",
                ))
            )
            if not failed_to_start or attempt == 3:
                break
            time.sleep(min(1.5 * (attempt + 1), max(0, request_deadline - time.monotonic())))
        usage = {}
        response = None
        failure = ""
        for line in run.stdout.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "turn.completed":
                usage = event.get("usage", {})
            elif event.get("type") == "item.completed" and event.get("item", {}).get("type") == "agent_message":
                response = event["item"]["text"]
            elif event.get("type") in {"error", "turn.failed"}:
                failure = str(event.get("message") or event.get("error", {}).get("message", ""))[:500]
        if run.returncode or response is None:
            raise GatewayError(f"Codex returned {run.returncode}: {failure or run.stderr[-500:]}", "refused")
        try:
            reply = json.loads(response)
        except json.JSONDecodeError:
            raise GatewayError("Codex did not return the structured HexaShell reply", "refused") from None
        calls = []
        for call in reply["calls"]:
            name = call["name"]
            keys = ("code",) if name == "python" else ("status", "summary")
            calls.append({"function": {"name": name, "arguments": {k: call[k] for k in keys}}})
        return Reply(text=reply["text"], calls=calls, finish_reason="stop", seconds=time.monotonic() - started,
                     usage={"prompt": usage.get("input_tokens", 0), "cached": usage.get("cached_input_tokens", 0),
                            "completion": usage.get("output_tokens", 0), "reasoning": usage.get("reasoning_output_tokens", 0)})
