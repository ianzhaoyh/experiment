"""Paired Agent-controlled tabletop runs with independent Constraint and Insert toggles."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from mjfit_connector_astra import stop
from mjfit_connector_control import NativeCodexClient, fit_from_reading
from pegs_scoring import scored_station


ROOT = Path.cwd()
CONNECTORS = {
    "usb_a": ("USB-A", "compact_connector_near_study/usb_a/wrench.npz", .5),
    "usb_c": ("USB-C", "near_usb_c_expanded/expanded_wrench.npz", .5),
    "hdmi": ("HDMI", "compact_connector_near_study/hdmi/wrench.npz", .125),
    "usb_a_50um": ("USB-A", "tight_actor_transfer_856000/usb_a_50um/tuned_wrench.npz", .5),
    "usb_c_40um": ("USB-C", "usbc_recovery_862000/case_actor.npz", .5),
    "rj45_50um": ("RJ45", "precision_actor_846000/rj45_50um/tuned_wrench.npz", .5),
    "hdmi_40um": ("HDMI", "hdmi_recovery_860000/recovery_wrench.npz", .125),
}
PEGS = {"circle": 20, "square": 20, "triangle": 50, "pentagon": 50, "octagon": 50}
ARMS = {
    "full": (True, True),
    "without_insert": (True, False),
    "without_constraint": (False, True),
    "without_both": (False, False),
}


class EpisodeCodexClient(NativeCodexClient):
    """Use the episode deadline without an independent per-turn model timer."""

    def remaining(self):
        from geodirect_finest.agent.llm import ModelError

        if self.deadline is None:
            return None
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise ModelError("The episode wall-clock budget has expired")
        return remaining

    @contextmanager
    def model_slot(self):
        directory = os.environ.get("TABLETOP_MODEL_SLOTS")
        if not directory:
            yield
            return
        directory = Path(directory)
        slots = int(os.environ["TABLETOP_MAX_MODEL_CALLS"])
        while True:
            self.remaining()
            for index in range(slots):
                with (directory / f"worker-{index}.lock").open("a") as slot:
                    try:
                        fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    try:
                        yield
                    finally:
                        fcntl.flock(slot, fcntl.LOCK_UN)
                    return
            time.sleep(.15)

    def complete(self, messages, max_tokens, effort, session=None, attempts=None):
        from geodirect_finest.agent.llm import ModelError

        payload = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                   "reasoning_effort": effort}
        if session is not None:
            payload["session"] = session
        started = time.monotonic()
        try:
            with self.model_slot():
                self.service.timeout_s = self.remaining()
                reply = self.service.complete(payload)
        except (OSError, RuntimeError) as exc:
            raise ModelError(str(exc)) from exc
        return {"text": reply["choices"][0]["message"]["content"],
                "latency_s": round(time.monotonic() - started, 1),
                "session_id": reply.get("session_id"), "usage": reply.get("usage")}


def geometry(args):
    if args.case in CONNECTORS:
        from mjfit_connectors import info, task_name

        label, weights, _ = CONNECTORS[args.case]
        spec = info(args.case)
        task = task_name(args.case)
        config = {
            "benchmark": "FINEST Panda tabletop",
            "task": task,
            "instruction": f"Pick up the {label} plug and seat it completely in the keyed socket.",
            "scene": "The gripper starts open above the upright gold plug. The fixed socket block is blue.",
            "objects": (f"The socket depth is {spec['plate_thickness_m'] * 1000:g} mm and clearance is "
                        f"{spec['clearance_exported_m'] * 1e6:g} micrometers per side."),
            "subgoals": [{"id": "inserted", "kind": "insert", "goal": "Seat the plug fully and hold it stable.",
                          "criteria": [{"id": "in", "text": "The plug is seated at full depth and stable.",
                                        "check": {"benchmark": {"fn": "finest_success",
                                                                "args": {"stable_steps": 30}}}}]}],
        }
        checkpoint = ROOT / "results" / "connector_micro" / weights
        common = ("Match the keyed orientation. Bring the held tip 1.5 to 2.5 mm above the rim, within "
                  "0.22 mm laterally, 0.65 degrees in yaw and 0.75 degrees in tilt.")
        return task, config, checkpoint, common

    from mjfit_astra_direct import TASK, insert_checkpoint, task_config

    gap = PEGS[args.case]
    tag = "pose_dagger2" if args.case in ("circle", "square") else "square100_transfer"
    checkpoint = insert_checkpoint(gap, "pose", tag, args.case)
    limits = {20: (.055, .12), 50: (.065, .24)}
    lateral, angular = limits[gap]
    common = (f"Bring the held tip 0.9 to 2.1 mm above the rim. Keep its axis within {angular:g} degrees "
              f"of vertical and the projected tip and lower-face offsets within {lateral:g} mm. "
              "Match edges for non-round parts. The upright peg is 4 cm long. "
              "Start the grasp at about 1 cm below its visible top face.")
    return TASK, task_config(gap, args.case, pickup=True), checkpoint, common


def serve(args, task):
    from geodirect_finest.finest import station as fs

    actions = {}
    if args.case in CONNECTORS:
        from mjfit_connectors import configure, station_type

        configure(args.case, near_contact=True)
        base = station_type(args.case)
        if args.constraint:
            def inspect(station, request):
                action = request.get("action")
                if action not in ("measure", "grasp"):
                    raise ValueError("The fit tool only measures observations")
                if args.rj45_pose_memory:
                    return fit_from_reading(station, args, request, pose_tracker=station.rj45_pose_tracker)
                return fit_from_reading(station, args, request)

            actions["tabletop_measure"] = inspect
    else:
        from mjfit_astra_direct import benchmark_station_type
        from mjfit_contact_bc import configure_actions

        base = benchmark_station_type(PEGS[args.case], args.budget, shape=args.case)
        configure_actions(PEGS[args.case], shape=args.case)

    connector = args.case if args.case in CONNECTORS else None

    class TabletopStation(scored_station(base, args.budget, connector)):
        def reset(self, *positional, **kwargs):
            result = super().reset(*positional, **kwargs)
            if args.rj45_pose_memory:
                from rj45_socket_pose import Rj45SocketPose

                self.rj45_pose_tracker = Rj45SocketPose(args.case)
            state = np.r_[self.d.qpos, self.d.qvel, self.ref_p, self.ref_yaw]
            result["staged"] = {"state_id": hashlib.sha256(state.tobytes()).hexdigest(),
                                "init_steps": self.steps, "invalid": self.invalid,
                                "grasped": self.grasp_step is not None}
            return result

        def insert(self, *positional, **kwargs):
            if not args.use_insert or not kwargs.get("contact_only"):
                raise ValueError("Only the enabled contact-only actor is available")
            if not self.holding_part:
                return {"ok": False, "reason": "No held part for contact control", "state": self.state()}
            if args.case not in CONNECTORS:
                opening, along, end_offset, corrections, limit, policy = positional
                limit = min(limit, self.steps + 365)
                return super().insert(opening, along, end_offset, corrections, limit, policy, **kwargs)
            dt = CONNECTORS[args.case][2]
            old_dt, old_substeps = self.m.opt.timestep, self.env._n_substeps
            assert abs(old_dt * old_substeps - .020) < 1e-9
            self.m.opt.timestep, self.env._n_substeps = dt / 1000, round(20 / dt)
            try:
                return super().insert(*positional, **kwargs)
            finally:
                self.m.opt.timestep, self.env._n_substeps = old_dt, old_substeps

    fs.Station = TabletopStation
    fs.serve(args.port, task, grasp_then_insert=True, grasp_budget=args.budget, extra_actions=actions)


def start_station(args, out):
    command = [sys.executable, __file__, "--serve", "--case", args.case, "--arm", args.arm,
               "--seed", str(args.seed), "--port", str(args.port), "--budget", str(args.budget)]
    if args.rj45_pose_memory:
        command.append("--rj45-pose-memory")
    log = out / "station.log"
    with log.open("w") as stdout:
        process = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=subprocess.STDOUT)
    try:
        for _ in range(150):
            if process.poll() is not None:
                break
            if "listening on 127.0.0.1:" in log.read_text():
                return process
            time.sleep(.4)
        raise RuntimeError(f"Station did not start: {log}")
    except BaseException:
        stop(process)
        raise


def install_tools(loop, rig, args):
    original = loop.tools.call
    last_pose = None

    def measure(name):
        before = rig.ex.steps
        if args.case in CONNECTORS:
            reply = rig.st("tabletop_measure", action="grasp" if name == "grasp_geometry" else "measure")
            rig.update(reply)
            reply = {key: value for key, value in reply.items() if key != "state"}
        else:
            from mjfit_round_fit import measure_peg_entry

            reply = measure_peg_entry(loop, PEGS[args.case], args.case)
        if before != rig.ex.steps:
            raise RuntimeError("Constraint measurement moved the station")
        loop.event("tabletop_constraint_measurement", obs=loop.store.latest, steps=before,
                   name=name, result=reply)
        return reply

    def call(request):
        nonlocal last_pose
        if isinstance(request, dict) and len(request) == 1:
            name, payload = next(iter(request.items()))
            if isinstance(payload, dict):
                if name == "look":
                    if payload:
                        return loop.tools._done({"ok": False, "error": "Use empty look for images. Move using EEF."}), []
                    loop.n += 1
                    obs = loop.keep(rig.read(f"s{loop.n:03d}"), "look", {"look": {}})
                    return loop.tools._done({"ok": True, "obs": obs.oid}), []
                if (name == "measure" and args.constraint
                        and payload.get("name") in ("handoff", "insertion_alignment", "connector_fit")):
                    result = measure("handoff")
                    last_pose = (rig.ex.steps, result)
                    return loop.tools._done(result), []
                if (name == "measure" and args.constraint and args.case in CONNECTORS
                        and payload.get("name") == "grasp_geometry"):
                    return loop.tools._done(measure("grasp_geometry")), []
        return original(request)

    def insert(payload):
        before = rig.ex.steps
        try:
            if args.constraint:
                if last_pose is None or last_pose[0] != before:
                    raise ValueError("Measure the handoff Constraint at the current pose first")
                fit = last_pose[1]
                if not fit.get("ok") or not fit.get("ready", fit.get("pose_ready", False)):
                    raise ValueError("Handoff Constraint has not passed. Adjust using EEF and remeasure.")
            values = [np.asarray(payload[key], dtype=float) for key in ("opening", "end", "along")]
            if any(value.shape != (3,) or not np.isfinite(value).all() for value in values):
                raise ValueError("Give opening and end as numeric triples in cm and along as a horizontal direction")
            opening, end, along = values
            norm = math.hypot(*along[:2])
            if norm == 0 or abs(along[2]) > .01:
                raise ValueError("Give along as a nonzero horizontal direction")
            along = np.r_[along[:2] / norm, 0.]
            offset = end / 100.0 - np.asarray(rig.hand_state()["tcp"])
            if not .005 < -offset[2] < .15:
                raise ValueError("Give end as the estimated held tip below the TCP")
        except (KeyError, ValueError, TypeError) as exc:
            loop.event("tabletop_contact_refused", args=payload, steps=before, reason=str(exc))
            return {"ok": False, "error": str(exc)}

        result = rig.insert(opening / 100, along, offset, args.corrections,
                            keep_alignment=True, contact_only=True)
        loop.event("tabletop_contact_only", args=payload, start_step=before, end_step=rig.ex.steps,
                   measured_constraint=args.constraint, station=result)
        if not result.get("ok"):
            return {"ok": False, "error": result.get("reason", "Contact actor did not start")}
        loop.n += 1
        obs = loop.keep(rig.read(f"s{loop.n:03d}"), "insert", {"insert": payload})
        return {"ok": True, "in": bool(result.get("in")), "probes": result.get("probes"),
                "obs": obs.oid, "control_steps": rig.ex.steps - before}

    loop.tools.call = call
    if args.use_insert:
        loop.run_insert_finest = insert


def restrict_geometry():
    from geodirect_finest.loop import prompt, tools

    available = tools.available

    def visual_tools(*args, **kwargs):
        return [name for name in available(*args, **kwargs) if name in ("look", "insert")]

    tools.available = visual_tools
    prompt.available = visual_tools


def install_system_prompt(args):
    from geodirect_finest.loop import prompt

    def system(_spec, instruction, scene, _code, budget, table_z, objects, **_options):
        lines = [
            "Control a single table-mounted Panda arm in simulation.",
            instruction, scene, objects,
            f"Table height is {table_z:g} cm in the robot base frame. You have {budget} control steps.",
            "The current front and wrist images accompany the live TCP, closing direction, gripper gap, "
            "wrist force, and torque. Use the front and wrist images to check how each move actually went.",
            "Reply with one JSON object. On your first reply declare your intent as an English sentence in "
            '"intent". Use "chunk" for a list of one to four one-hand commands, optionally with "reason".',
            'Example action: {"chunk":[{"eef":{"tcp_cm":[x,y,z],"closing":[dx,dy,0],"gap_cm":2.8,'
            '"speed_cm":0.08,"force_n":4}}]}. Substitute numeric values. tcp_cm is a base-frame target; omitting '
            "it holds the current position. gap_cm is the finger gap in cm. Change it with an explicit EEF "
            'command. To hold and observe, use {"chunk":[{"wait":{"steps":30}}]}.',
            'Read fresh images with {"tools":[{"look":{}}]}. Tools run before any chunk in the same reply. '
            "Camera observation is passive. Choose all arm motion and grasp actions yourself.",
            'Use {"verdict":"done"} if the part is fully seated and stable. The simulator scores the result.',
        ]
        if args.constraint:
            lines += [
                'Passively verify geometric handoff with {"tools":[{"measure":{"name":"handoff"}}]}. '
                "Use the measured errors to decide your next EEF command and check the new pose again.",
                'The Constraint arm also accepts geometric constraints and ordinary point/region measurements. '
                'An offset relation can compare a named measured tip and opening, using dist_xy_cm and dz_cm '
                'as bounds. The handoff check is available without declaring an additional constraint. '
                'Omit the constraints field unless you have a measured relation to register. The task template '
                'mentions fix constraints for acceptance, but this run accepts EEF chunks before any explicit '
                'constraint. Once grasp geometry is visible, send the next EEF command.',
            ]
            if args.case in CONNECTORS:
                lines.append('{"tools":[{"measure":{"name":"grasp_geometry"}}]} returns passive handle geometry.')
        if args.use_insert:
            lines.append(
                'You may call {"tools":[{"insert":{"opening":[x,y,z],"end":[x,y,z],"along":[dx,dy,0]}}]} '
                "when you judge that the held part is in range. Supply numeric estimates in cm for the opening "
                "and held tip, and a horizontal direction. The trained controller starts at the current pose. "
                "It reports contact and insertion feedback."
            )
            if args.constraint:
                lines.append("The most recent handoff check must pass at the current pose before Insert can run.")
        return "\n".join(lines)

    prompt.system_prompt = system


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def run(args, task, task_config, checkpoint, region):
    from geodirect.loop.exploration import execution_metrics
    from geodirect_finest.agent.llm import Conversation, ModelError
    from geodirect_finest.finest.rig import FinestRig
    from geodirect_finest.loop import episode
    from geodirect_finest.loop.intent import IntentLoop

    class TabletopRig(FinestRig):
        def checker(self):
            truth = super().checker()
            return {**truth, "success_now": truth["pegs_success"],
                    "stable_success_step": truth["pegs_success_step"]}

    class TabletopLoop(IntentLoop):
        def take_chunk(self, steps, reason=""):
            if not self.w.get("intent"):
                return super().take_chunk(steps, reason)
            # The handoff check gates contact, not free-space tabletop EEF motion.
            return episode.Loop.take_chunk(self, steps, reason)

    class RecoveringConversation(Conversation):
        def complete(self, messages, max_tokens, effort):
            try:
                return super().complete(messages, max_tokens, effort)
            except ModelError:
                if self.client.deadline is not None and self.client.deadline - time.monotonic() < 15:
                    raise
                self.reset()
                print("Model call failed; retrying the same history in a fresh session.", flush=True)
                return super().complete(messages, max_tokens, effort)

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    spec_path = out / "task.json"
    if args.use_insert and not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    install_system_prompt(args)
    task_config.update(wrench_enabled=True)
    if args.use_insert:
        task_config["insert_policy"] = str(checkpoint)
    write_json(spec_path, task_config)
    instructions = (
        "You control the single robot from the tabletop start. Use the front and wrist camera images and "
        "live TCP and wrist wrench state. Choose each grasp, lift, transfer, and approach EEF target yourself. "
        "Use one-hand eef commands with tcp_cm, optionally closing, gap_cm, speed_cm and force_n. "
        "Open to clear the edges, descend, then close as a separate move with gap_cm 0. Lift vertically and "
        "check retention, then carry above the opening. Use short force-guarded moves near contact. "
        "Use an empty look call to refresh images when needed. Verify full insertion and hold stable. " + region
    )
    if args.constraint:
        instructions += (' Use {"measure":{"name":"handoff"}} to read the passive RGB-D pose check for the held '
                         'part and opening. When it fails, decide and issue EEF corrections yourself. '
                         'Take a fresh measurement and look for a pass before the first contact move.')
        if args.case in CONNECTORS:
            instructions += ' You can measure the plug handle with {"measure":{"name":"grasp_geometry"}}.'
    else:
        restrict_geometry()
        instructions += (" Estimate geometry yourself from the camera images and robot state. "
                         "Available tools for observation are limited to empty look. Use your own judgment "
                         "to decide whether the textual approach range is met.")
    if args.use_insert:
        instructions += (' Once you judge the pose is in range, you may choose the wrist-feedback Insert: '
                         '{"insert":{"opening":[x,y,z],"end":[x,y,z],"along":[dx,dy,0]}}. Opening and held tip are '
                         'numeric triples in cm. Insert starts contact control at the current pose. '
                         'Follow the tabletop task instructions above for both approach and recovery.')
    else:
        instructions += " Complete the contact and insertion using small guarded EEF moves."
    config = {"model": {"name": args.model, "reasoning_effort": args.effort, "base_url": "http://127.0.0.1:9/v1",
                        "max_tokens": 8000, "timeout_s": None, "attempts": 1},
              "loop": {"style": "direct", "prompt": "manual", "task_file": str(spec_path),
                       "completion": "astra" if args.constraint else "astra_unconstrained",
                       "max_turns": args.max_turns, "show_step_limit": True,
                       "constraints": {"enabled": args.constraint, "approach": False},
                       "detect": {"enabled": False}, "cases": {"enabled": False},
                       "experience": {"root": str(out / "experience")},
                       "contact": {"enabled": args.use_insert, "part": "finest", "corrections": args.corrections},
                       "preinsert_study": {"manual_eef": True, "wall_seconds": args.wall_seconds,
                                           "brief": instructions}}}
    process = start_station(args, out)
    try:
        rig = TabletopRig(args.port, task, args.seed, out, task_config, args.budget,
                          video=str(out / "video.mp4") if args.video else None)
        rig.budget = args.budget
        if rig.staged["grasped"] or rig.staged["init_steps"] != 0 or rig.staged["invalid"]:
            raise RuntimeError(f"Invalid tabletop start: {rig.staged}")
        if args.expected_state_id is not None and rig.staged["state_id"] != args.expected_state_id:
            raise RuntimeError(f"Start state differs from the archived full trial: {rig.staged}")
        fields = {"case": args.case, "arm": args.arm, "seed": args.seed, "table_start": True,
                  "constraint": args.constraint, "insert_enabled": args.use_insert, "wrench_enabled": True,
                  "checkpoint": str(checkpoint) if args.use_insert else None, "start": rig.staged,
                  "step_budget": args.budget, "model": args.model, "effort": args.effort,
                  "archived_full_state_id": args.expected_state_id, "rj45_pose_memory": args.rj45_pose_memory,
                  "model_request_parallelism": os.environ.get("TABLETOP_MAX_MODEL_CALLS")}
        write_json(out / "run_config.json", {"protocol": fields, "config": config})
        loop = TabletopLoop(rig, config, out, client=EpisodeCodexClient(args.model, args.effort))
        loop.conv = RecoveringConversation(loop.client, max_turns=loop.conv.max_turns)
        install_tools(loop, rig, args)
        started = time.monotonic()
        summary = loop.run()
        truth = rig.st("truth", hold=True, limit_steps=args.budget)
        elapsed = time.monotonic() - started
        success = truth["pegs_success"]
        events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
        calls = [event for event in events if event["event"] == "tabletop_contact_only"]
        measurements = [event for event in events if event["event"] == "tabletop_constraint_measurement"]
        assert args.use_insert or not calls
        assert args.constraint or not measurements
        result = {**fields, **execution_metrics(out), "wall_seconds": round(elapsed, 3),
                  "success": bool(success), "end_reason": summary.get("end_reason"),
                  "completed_insert_calls": len(calls), "constraint_measurements": len(measurements),
                  "grasp_step": truth.get("grasp_step"), "steps": truth["steps"], "truth": truth}
        if args.video:
            result["video"] = rig.st("video_end").get("video")
        write_json(out / "result.json", result)
        print(json.dumps(result), flush=True)
    finally:
        stop(process)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*CONNECTORS, *PEGS), required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--expected-state-id")
    parser.add_argument("--rj45-pose-memory", action="store_true",
                        help="Retain a verified stationary RJ45 socket pose across temporary notch occlusion")
    parser.add_argument("--max-turns", default=60, type=int)
    parser.add_argument("--wall-seconds", default=850, type=int)
    parser.add_argument("--model", default="gpt-6-astra")
    parser.add_argument("--effort", default="high")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.constraint, args.use_insert = ARMS[args.arm]
    if args.rj45_pose_memory and (args.case != "rj45_50um" or not args.constraint):
        parser.error("--rj45-pose-memory requires RJ45 with Constraint enabled")
    args.connector, args.near_contact = args.case, True
    if args.budget is None:
        args.budget = 1800 if args.case in CONNECTORS else 1100
    args.corrections = 8 if args.case in CONNECTORS else 12
    os.environ.setdefault("FINEST_PHYSICS", "finest")
    os.environ.setdefault("MUJOCO_GL", "egl")
    task, config, checkpoint, region = geometry(args)
    if args.serve:
        serve(args, task)
    elif args.out is None:
        parser.error("--out is required")
    else:
        run(args, task, config, checkpoint, region)


if __name__ == "__main__":
    main()
