"""Run the official ORA Pi episode loop against a paired PEGS tabletop state."""
import argparse
import base64
import csv
from contextlib import nullcontext
from dataclasses import replace
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import subprocess
import sys

from ora.environment import definitions
from ora.orchestrator.backends import registry
from ora.orchestrator.episode.coordinator import run_episode
from ora.orchestrator.spec import runtime as runtime_spec
from ora.orchestrator.spec.quickstart import synthetic_spec
from ora.orchestrator.spec.run_spec import resolve_run_spec

from local_codex import LocalCodex, endpoint

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
ORA_REVISION = "ccd1801ebec262ad5764af163519c14260c943a4"
PARTS = {"circle": "round peg", "square": "square peg", "triangle": "triangular peg",
         "pentagon": "pentagonal peg", "octagon": "octagonal peg", "usb_a": "USB-A plug",
         "usb_c": "USB-C plug", "hdmi": "HDMI plug"}
MODEL = "gpt-6-astra"
OBSERVE_FILES = {"observation.json"} | {f"{cam}/{name}" for cam in ("agentview", "wrist")
                                       for name in ("rgb.png", "depth-m.npy", "calibration.json")}
sys.path.insert(0, str(REPO / "evaluation"))
from pegs_model import api_settings, model_transport

PUBLIC = {"schema": "ora.public-environment-context.v1", "environment_id": "pegs",
          "embodiment_id": "franka_panda", "robot_models": ["Franka Panda"],
          "controller": "ora-action.v3", "public_cameras": ["agentview", "wrist"]}


class WorkerEnvironment:
    def __init__(self, process, descriptor, root, reset, task):
        self.process = process
        self.descriptor = descriptor
        self.root = root
        self.reset = reset
        self.task = task

    @staticmethod
    def request(process, op, *args):
        process.stdin.write(json.dumps([op, args]) + "\n")
        process.stdin.flush()
        line = process.stdout.readline(12 * 1024 * 1024)
        if not line:
            raise RuntimeError(f"PEGS worker ended (exit={process.poll()})")
        payload = json.loads(line)
        if "error" in payload:
            raise RuntimeError(payload["error"])
        return payload["result"]

    def describe(self):
        return self.descriptor

    def start(self):
        return self.reset

    def observe(self, destination):
        data = self.request(self.process, "observe")
        obs = data["observation"]
        name = obs["observation_id"]
        if not re.fullmatch(rf"pegs:{re.escape(self.task)}:[0-9]{{4}}", name):
            raise ValueError("Unexpected PEGS observation name")
        folder = Path(destination) / name
        if set(data["files"]) != OBSERVE_FILES:
            raise ValueError("Unexpected PEGS observation files")
        for relative, encoded in data["files"].items():
            dest = folder / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(gzip.decompress(base64.b64decode(encoded, validate=True)))
        for camera in obs["cameras"].values():
            for artifact in camera["files"].values():
                digest = sha256((folder / artifact["path"]).read_bytes()).hexdigest()
                if digest != artifact["sha256"]:
                    raise ValueError("PEGS observation artifact hash mismatch")
        return obs, [folder / cam / "rgb.png" for cam in ("agentview", "wrist")]

    def execute(self, action):
        return self.request(self.process, "execute", action)

    def begin_action_sequence(self, action):
        self.request(self.process, "begin_action_sequence", action)

    def end_action_sequence(self, action_id):
        self.request(self.process, "end_action_sequence", action_id)

    def status(self):
        return self.request(self.process, "status")

    @property
    def is_terminal(self):
        return self.status()["terminal"]

    def abort(self, reason):
        self.request(self.process, "abort", reason)

    def persist_official_verdict(self):
        verdict = self.request(self.process, "persist_official_verdict")
        (self.root / "official-verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
        return verdict

    def finalize_operator_video(self):
        return None

    def close(self):
        if self.process.poll() is None and not self.process.stdin.closed:
            self.process.stdin.close()
            self.process.wait(timeout=20)


def register_pegs():
    definitions._DEFINITIONS["pegs"] = replace(
        definitions._DEFINITIONS["synthetic"], environment_id="pegs", embodiments=("franka_panda",),
        transports=("local_rpc",), capabilities={"rgb": True, "depth": True, "official_verdict": True},
        preflight_id="pegs_stdio_v1", worker_loader="stdio_worker:serve",
    )
    definitions._DEFAULT_PUBLIC_CONTEXT["pegs"] = lambda runtime, _codec: runtime["public_environment_context"]
    registry.BACKENDS["pegs"] = "run_pegs_ora:pegs_backend"
    registry._LOADED["pegs"] = registry.OrchestratorBackend(
        kind="pegs", resolve_runtime=lambda *args, **kwargs: None,
        preflight_runtime=lambda plan, context: [],
        capabilities=registry.BackendCapabilities(
            captures_execution=False, boolean_verdict_required=True, native_requires_images=True),
    )
    runtime_spec.RUNTIME_KINDS = frozenset(registry.BACKENDS)


def build_plan(upstream, table_z, family, gap, seed):
    spec = synthetic_spec()
    prompt_dir = upstream / "outputs" / "pegs-local-prompts" / f"{family}-{gap}-{seed}"
    prompt_dir.mkdir(parents=True, exist_ok=True)
    manual = prompt_dir / "panda-manual.md"
    manual.write_text(
        "# Franka Panda station\n\n"
        "## Frames and observations\n"
        "The available manipulator is `right`, the single Franka Panda. Targets are the grasp point between "
        "the pads in metres in the robot-base frame. X points forward toward the table, Y left and Z up. "
        f"The table surface is at z={table_z:.4f} m in this frame. TCP orientations are quaternions in "
        "`[x,y,z,w]` order. The initial orientation has the approach axis pointing down and the jaws closing "
        "along the Y axis. The fixed view is `agentview` and the gripper-mounted view is `wrist`. Camera pixel "
        "coordinates are (column, row), measured from the top-left. Depth is in metres.\n\n"
        "## Motion and gripper\n"
        "Retain the current quaternion whenever changing only position. The scalar gripper value ranges "
        "from 0 (closed) to 1 (open, nominal 80 mm). The observed opening is the measured jaw width. "
        "One control step is 20 ms.\n"
    )
    core = prompt_dir / "core.md"
    core.write_text((upstream / "ora/policy/core/thin-react-v1.md").read_text()
                    .replace("`head_camera`", "`agentview`"))
    spec.update(
        experiment="pegs-ora", config="tabletop-local-codex", task=f"{family}_{gap}um", seed=seed,
        task_instruction=f"Pick up the {PARTS[family]} from the table and insert it fully into its matching opening.",
        output_workspace="outputs/pegs-ora",
        runtime={"kind": "pegs", "transport": "local_rpc", "main_camera": "agentview",
                 "public_environment_context": PUBLIC,
                 "workspace_bounds_m": {"x": [0.05, 0.85], "y": [-0.5, 0.5], "z": [-0.05, 0.70]}},
        # The control steps are the budget. The other three only stop an episode that hangs.
        budgets={"max_robot_decisions": 1000, "max_model_calls": 1000, "max_sim_steps": 1800, "wall_time_s": 3600},
    )
    for field, path in (("tool_manual", manual), ("episode_prefix", core)):
        spec["policy_context"][field] = [path.relative_to(upstream).as_posix()]
    spec["policy"]["context_window_tokens"] = 100000
    return resolve_run_spec(spec, root=upstream)


def trial_key(family, gap, seed):
    return f"{family}_{gap}um_{seed}"


def input_state(family, gap, seed):
    with (REPO / "splits/main_test.tsv").open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if (row["family"], int(row["clearance_um"]), int(row["seed"])) == (family, gap, seed):
                return row["state_id"]
    raise ValueError(f"{trial_key(family, gap, seed)} is absent from the fixed test split")


def provider_usage(path):
    reports = []
    for line in path.read_text().splitlines():
        event = json.loads(line)
        if event["type"] == "provider_response":
            reports.append(event["payload"].get("usage") or {})
    has_usage = bool(reports) and all(r.get("input_tokens") is not None and r.get("output_tokens") is not None
                                      for r in reports)
    has_cache = has_usage and all(r.get("cache_read_status") == "reported" for r in reports)
    inp = sum(r["input_tokens"] for r in reports) if has_usage else None
    out = sum(r["output_tokens"] for r in reports) if has_usage else None
    cache = sum(r["cached_input_tokens"] for r in reports) if has_cache else None
    total = inp + out if has_usage else None
    return {"input_tokens": inp, "output_tokens": out, "cached_input_tokens": cache,
            "total_tokens": total, "uncached_input_plus_output": total - cache if has_cache else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ora-root", type=Path, required=True)
    parser.add_argument("--node", required=True, help="Path to the pinned Node 22 executable")
    parser.add_argument("--worker-command", default=f"bash {shlex.quote(str(REPO / 'scripts/pegs_python.sh'))} ora",
                        help="Worker launcher prefix. It receives output, family, clearance, seed, and initial-state hash.")
    parser.add_argument("--worker-output", help="Worker-side results directory for this episode. Required for remote workers.")
    parser.add_argument("--family", choices=PARTS, required=True)
    parser.add_argument("--clearance", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true", help="Validate the plan with a placeholder table height and no model calls")
    args = parser.parse_args()
    out = args.out.resolve()
    upstream = args.ora_root.resolve()
    from ora.orchestrator.episode.coordinator import PROJECT_ROOT
    revision = subprocess.check_output(["git", "-C", upstream, "rev-parse", "HEAD"], text=True).strip()
    if PROJECT_ROOT.resolve() != upstream or revision != ORA_REVISION:
        parser.error("Run with the pinned ORA checkout's Python interpreter")
    state_id = input_state(args.family, args.clearance, args.seed)
    out.mkdir(parents=True, exist_ok=False)
    run_name = trial_key(args.family, args.clearance, args.seed)
    register_pegs()
    transport = model_transport()
    credential = secrets.token_urlsafe(24)
    base_url = "http://127.0.0.1:8888/v1"
    if transport == "api":
        base_url, credential = api_settings()
    for name in list(os.environ):
        if name.startswith("ORA_") or name in {"OPENAI_API_KEY", "ANTHROPIC_API_KEY"}:
            os.environ.pop(name)
    os.environ.update(ORA_MODEL=MODEL, ORA_REASONING_EFFORT="high", ORA_API_KEY=credential,
                      ORA_NODE=str(Path(args.node).resolve()), ORA_WORKSPACE_ROOT=str(out), ORA_BASE_URL=base_url)
    if args.plan_only:
        plan = build_plan(upstream, 0, args.family, args.clearance, args.seed)
        (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        return

    if transport == "codex":
        cli = shutil.which("codex")
        if cli is None:
            parser.error("Install Codex CLI and sign in on the model host")
        provider = endpoint(LocalCodex(cli, MODEL, "high", out), credential)
    else:
        provider = nullcontext(base_url)
    command = [*shlex.split(args.worker_command), args.worker_output or str(out / "simulator"), args.family,
               str(args.clearance), str(args.seed), state_id]
    with provider as url, (out / "worker.log").open("w") as log:
        os.environ["ORA_BASE_URL"] = url
        worker_env = {name: value for name, value in os.environ.items() if name not in {"ORA_API_KEY", "PEGS_API_KEY"}}
        proc = subprocess.Popen(command, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                env=worker_env)
        try:
            reset = WorkerEnvironment.request(proc, "start")
            task = f"{args.family}_{args.clearance}um"
            if reset.get("public_environment_context") != PUBLIC or reset.get("task") != task or reset.get("seed") != args.seed:
                raise RuntimeError("PEGS station reset differs from the requested scene and embodiment")
            if reset.get("initial_state_sha256") != state_id:
                raise RuntimeError("PEGS station reset hash differs from the paired state")
            plan = build_plan(upstream, reset["table_surface_z_m"], args.family, args.clearance, args.seed)
            (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")

            def connect(**kwargs):
                descriptor = definitions.resolve_runtime_descriptor(
                    kwargs["runtime_config"], action_codec=kwargs["action_codec"]).as_dict()
                return WorkerEnvironment(proc, descriptor, kwargs["output_root"], reset, task)

            result = run_episode(run_root=out, plan=plan, run_id=run_name, environment_session_factory=connect)
            if (type(result.get("official_success")) is not bool or not result.get("behavioral_sample_valid")
                    or result.get("termination") == "wall_time_budget"):
                raise RuntimeError(f"ORA episode interrupted: {result.get('termination')}. See {out / 'result.json'}")
            usage = provider_usage(out / "agent-events.jsonl")
            metrics = {"method": "ora", "model_transport": transport, "family": args.family,
                       "clearance_um": args.clearance, "seed": args.seed,
                       "initial_state_sha256": state_id, "success": result["official_success"],
                       "end_reason": result["termination"], "model_replies": result["model_calls"],
                       "wall_seconds": result["wall_duration_s"], **usage,
                       **{key: result["verdict"][key] for key in (
                           "control_steps", "verified_success_step", "action_execution_s", "motion_commands", "physics_flag")}}
            (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
            print(json.dumps(metrics), flush=True)
        finally:
            if proc.poll() is None:
                if not proc.stdin.closed:
                    proc.stdin.close()
                proc.wait(timeout=20)


if __name__ == "__main__":
    main()
