"""Launch selected fixed-layout PEGS baseline episodes and resume completed trials."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

REPO = Path(__file__).resolve().parents[1]
SIM = REPO / "scripts/pegs_python.sh"
SCORER = "stable_insertion_within_budget_v1"
sys.path.insert(0, str(REPO / "evaluation"))
from pegs_model import api_settings, model_transport


def roster(split):
    with (REPO / f"splits/{split}.tsv").open(newline="") as stream:
        return [{**row, "clearance_um": int(row["clearance_um"]), "seed": int(row["seed"])}
                for row in csv.DictReader(stream, delimiter="\t")]


def matches(row, family, gap, seed):
    return all(want is None or row[key] == want for key, want in (
        ("family", family), ("clearance_um", gap), ("seed", seed)))


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def setting(row):
    return f"{row['family']}_{row['clearance_um']}um"


def check_skill(directory, row):
    path = directory / (setting(row) + ".md")
    manifest = read(path.with_suffix(".json"))
    expected = {r["seed"] for r in roster("hexashell_learning")
                if setting(r) == setting(row)}
    if (manifest["family"] != row["family"] or manifest["clearance_um_per_side"] != row["clearance_um"]
            or set(manifest["seeds"]) != expected or len(manifest["seeds"]) != 3
            or manifest["model"] != "gpt-6-astra" or manifest["effort"] != "high"
            or manifest["skill_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()):
        raise SystemExit(f"HexaShell skill or its learning provenance differs from the frozen split: {path}")
    return path


def hex_metrics(trial, row, stage):
    result_file, = trial.glob("episode/**/result.json")
    result = read(result_file)
    verdict = result["verdict"]["progress"]
    if (result["state_id"] != row["state_id"] or result["seed"] != row["seed"]
            or result["family"] != row["family"] or result["clearance_um_per_side"] != row["clearance_um"]
            or verdict["pegs_scoring"] != SCORER or result["step_limit"] != 1800
            or result["settings"]["max_turns"] != 40 or result["settings"]["budget_s"] is not None
            or result["settings"]["model"] != "gpt-6-astra" or result["settings"]["reasoning_effort"] != "high"
            or result["turns"] > 40 or not 0 <= result["step"] <= 1800
            or bool(result["card"]["skill"]) != (stage == "test")
            or result["errors"] or type(result["success"]) is not bool):
        raise RuntimeError(f"HexaShell result failed the protocol checks: {result_file}")
    tokens = result["tokens"]
    return {"method": "hexashell", "model_transport": result["model_transport"], "family": row["family"], "clearance_um": row["clearance_um"],
            "seed": row["seed"], "initial_state_sha256": row["state_id"], "success": result["success"],
            "end_reason": result["end"], "model_replies": result["turns"], "wall_seconds": result["seconds"],
            "control_steps": result["step"], "verified_success_step": verdict["pegs_success_step"],
            "action_execution_s": result["action_execution_s"], "motion_commands": result["motion_commands"],
            "physics_flag": verdict["invalid_physics"], "input_tokens": tokens["prompt"],
            "output_tokens": tokens["completion"], "cached_input_tokens": tokens["cached"],
            "total_tokens": tokens["prompt"] + tokens["completion"],
            "uncached_input_plus_output": tokens["prompt"] - tokens["cached"] + tokens["completion"],
            "episode_path": str(result_file.parent.relative_to(trial))}


def experiment(args, row, trial, skill):
    if args.method == "hexashell":
        cmd = ["bash", str(SIM), "hexashell", "--family", row["family"], "--clearance-um", str(row["clearance_um"]),
               "--seed", str(row["seed"]), "--out", str(trial / "episode")]
        if skill:
            cmd += ["--skill", str(skill)]
        env = {**os.environ, "PEGS_INIT_STATE": row["state_id"]}
        with (trial / "runner.log").open("w") as log:
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        return hex_metrics(trial, row, args.stage)

    cmd = [str(args.ora_root / ".venv/bin/python"), str(REPO / "adapters/ora/run_pegs_ora.py"),
           "--ora-root", str(args.ora_root), "--node", str(args.node), "--family", row["family"],
           "--clearance", str(row["clearance_um"]), "--seed", str(row["seed"]),
           "--out", str(trial / "episode")]
    if args.worker_command:
        cmd += ["--worker-command", args.worker_command]
        if args.remote_result_root:
            cmd += ["--worker-output", f"{args.remote_result_root}/{trial.name}"]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (str(args.ora_root), os.environ.get("PYTHONPATH"))))}
    with (trial / "runner.log").open("w") as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    return read(trial / "episode/metrics.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("hexashell", "ora"))
    parser.add_argument("stage", choices=("learn", "test"))
    parser.add_argument("--family")
    parser.add_argument("--clearance", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skills", type=Path)
    parser.add_argument("--ora-root", type=lambda path: Path(path).resolve(),
                        default=os.environ.get("PEGS_ORA_SOURCE", str(REPO / ".pegs-deps/ORA")))
    parser.add_argument("--node", type=lambda path: Path(path).resolve(),
                        default=os.environ.get("PEGS_NODE") or shutil.which("node"))
    parser.add_argument("--worker-command")
    parser.add_argument("--remote-result-root")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.method == "ora" and args.stage != "test":
        parser.error("ORA has only the paired test stage")
    if args.remote_result_root and not args.worker_command:
        parser.error("Remote results require a worker command")
    split = "hexashell_learning" if args.stage == "learn" else "paired_test"
    selected = [row for row in roster(split) if matches(row, args.family, args.clearance, args.seed)]
    if not selected:
        parser.error(f"No matches in the fixed {split} split")
    if args.dry_run:
        for row in selected:
            print(json.dumps({"method": args.method, "stage": args.stage, **row}))
        return
    if args.method == "ora" and (not (args.ora_root / ".venv/bin/python").is_file() or not args.node):
        parser.error("Run bash scripts/setup.sh or supply the pinned ORA environment and Node executable")
    if args.method == "hexashell" and args.stage == "test" and not args.skills:
        parser.error("Provide the frozen HexaShell skills directory")

    transport = model_transport()
    if transport == "api":
        api_settings()

    # Admit every skill before spending any model calls on this requested batch.
    skills = [check_skill(args.skills.resolve(), row) if args.method == "hexashell" and args.stage == "test" else None
              for row in selected]
    out = args.out.resolve() / args.method / args.stage
    out.mkdir(parents=True, exist_ok=True)
    for row, skill in zip(selected, skills):
        key = f"{setting(row)}_{row['seed']}"
        marker = out / f"{key}.complete.json"
        if marker.exists():
            existing = read(marker)
            if (existing["metrics"]["initial_state_sha256"] != row["state_id"]
                    or existing["metrics"].get("model_transport", "codex") != transport
                    or existing["metrics"].get("skill_sha256") !=
                    (hashlib.sha256(skill.read_bytes()).hexdigest() if skill else None)):
                raise SystemExit(f"Completion marker differs from the current protocol: {marker}")
            print(f"Already completed {key}", flush=True)
            continue
        trial = Path(tempfile.mkdtemp(prefix=key + "_", dir=out))
        print(f"Running {key} in {trial}", flush=True)
        try:
            metrics = experiment(args, row, trial, skill)
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
            raise SystemExit(f"Interrupted {key}. Kept evidence at {trial}. Retry the same seed after resolving: {exc}") from None
        if skill:
            metrics["skill_sha256"] = hashlib.sha256(skill.read_bytes()).hexdigest()
        write(trial / "metrics.json", metrics)
        temp_marker = trial / "complete.json"
        write(temp_marker, {"trial": trial.name, "metrics": metrics})
        temp_marker.replace(marker)
        print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
