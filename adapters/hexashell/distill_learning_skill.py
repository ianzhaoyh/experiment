"""Draft a task skill from three completed, agent-visible learning traces."""

import argparse
import hashlib
import json
from pathlib import Path
import time

from pegs_model import api_settings, model_transport


def evidence(directory):
    result = json.loads((directory / "result.json").read_text())
    if result["errors"] or result["card"]["skill"]:
        raise ValueError(f"Invalid skill-learning episode: {directory.name}")
    if (result["settings"]["model"] != "gpt-6-astra" or result["settings"]["reasoning_effort"] != "high"
            or result["step_limit"] != 1800 or result["settings"]["max_turns"] is not None or result["settings"]["budget_s"] != 3600):
        raise ValueError(f"Episode used a different learning protocol: {directory.name}")
    cells = [json.loads(line) for line in (directory / "cells.jsonl").read_text().splitlines() if line]
    visible = [{"action_code": c["code"][:550], "visible_feedback": c["output"][:750], "error": c["error"]}
               for c in cells if c["code"].strip()]
    return result, {"benchmark_verdict": result["success"], "end_reason": result["end"],
                    "control_steps": result["step"], "visible_actions": visible}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("runs", type=Path, nargs=3)
    args = parser.parse_args()
    runs = [evidence(directory) for directory in args.runs]
    results = [r for r, _ in runs]
    if len({(r["family"], r["clearance_um_per_side"]) for r in results}) != 1 or len({r["seed"] for r in results}) != 3:
        raise ValueError("Use three distinct learning layouts for one part and clearance")
    first = results[0]
    transport = model_transport()
    if transport == "api":
        from hexashell.runtime.llm import Gateway

        base, key = api_settings()
        gateway = Gateway(base, key, "gpt-6-astra", reasoning_effort="high", request_timeout_s=180, stream=False)
        response_format = "Return only the Markdown."
    else:
        from codex_transport import CodexGateway

        gateway = CodexGateway("", "", "gpt-6-astra", reasoning_effort="high", request_timeout_s=180, log=lambda _: None)
        response_format = "Return the Markdown as the text field and an empty calls array."
    prompt = (f"Draft one concise Markdown robot-use skill for this task: {first['instruction']} "
              f"The fit has {first['clearance_um_per_side']} micrometres of side clearance. "
              "Use only the three completed learning runs below. The final benchmark verdict is supplied for each run. "
              "Identify which strategies visibly helped or failed. Describe how to reproduce useful decisions using "
              "the HexaShell cameras, depth, pose and gripper tools. Do not write seed-specific absolute coordinates, "
              "assume successful insertion where the verdict failed, suggest access to privileged state, or prescribe "
              "tools not present in the traces. Label unverified ideas as such. Use no more than 500 words. "
              f"{response_format}\n\n"
              + json.dumps([data for _, data in runs], ensure_ascii=False))
    try:
        reply = gateway.ask([{"role": "user", "content": prompt}], [], deadline=time.monotonic() + 180,
                            stop=lambda: False)
    finally:
        gateway.close()
    if reply.calls or not reply.text.strip():
        raise RuntimeError("Astra did not return a skill draft")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(reply.text.strip() + "\n")
    manifest = {"family": first["family"], "clearance_um_per_side": first["clearance_um_per_side"],
                "model": "gpt-6-astra", "effort": "high", "seeds": [r["seed"] for r in results],
                "model_transport": transport, "training_successes": sum(r["success"] for r in results), "token_usage": reply.usage,
                "skill_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest()}
    args.out.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"skill": str(args.out), **manifest}, ensure_ascii=False))


if __name__ == "__main__":
    main()
