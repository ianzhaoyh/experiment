"""HexaShell's single-Panda host, connected to the PEGS tabletop simulator."""

import argparse
import json
import math
import os
from pathlib import Path
import time

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from envs.tasks.insertion import base as insertion
from geodirect_finest.finest.station import HARD_N, LIN_SPEED, SOFT_N
from hexashell.benches.armhost import ARM_CALLS, ArmHost, describe
from hexashell.benches.pose import shown_angles, turn_deg
from hexashell.errors import Refused
from hexashell.runtime import episode
from hexashell.runtime.session import Session
from mjfit_astra_direct import TASK, benchmark_station_type
from mjfit_connectors import station_type, task_name
from pegs_model import api_settings, model_transport
from pegs_scoring import scored_station
from pegs_starts import confirm


CAMERAS = {"agentview": "front", "wrist": "handcam_rgb"}
CONTROL_S = 0.02
DEFAULT_STEP_LIMIT = 1800
TURN_LIMIT = None           # the control steps are the budget; there is no limit on replies
WALL_LIMIT_S = 3600         # only stops an episode that hangs
SOFT_CONTACT = (0.003, 1.0), (0.95, 0.99, 0.001, 0.5, 2.0)      # FINEST's (solref, solimp)
HARD_CONTACT = (0.002, 1.0), (0.99, 0.999, 0.001, 0.5, 2.0)     # the assets' own, used in every episode
TOOL_AXES = np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])
PARTS = {"circle": ("round peg", 100, 20), "square": ("square peg", 100, 20),
         "triangle": ("triangular peg", 100, 50), "pentagon": ("pentagonal peg", 100, 50),
         "octagon": ("octagonal peg", 100, 50), "usb_a": ("USB-A plug", 100, 50),
         "usb_c": ("USB-C plug", 50, 40), "hdmi": ("HDMI plug", 80, 40)}


def create_station(family, clearance, budget):
    """The station of a setting, with hard contact on the fingers, the part and its opening. A connector is staged with it. A peg
    is staged and settled with FINEST's softer contact, then takes the hard one: some pegs do not come to rest otherwise."""
    connector = family in {"usb_a", "usb_c", "hdmi"}
    solref, solimp = HARD_CONTACT if connector else SOFT_CONTACT
    insertion._RL_SOFT_CONTACT_SOLREF, insertion._RL_SOFT_CONTACT_SOLIMP = np.array(solref), np.array(solimp)
    if connector:
        case = family if clearance == PARTS[family][1] else f"{family}_{clearance}um"
        cls, task = station_type(case), task_name(case)
    else:
        case = None
        cls, task = benchmark_station_type(clearance, budget, shape=family), TASK
    station = scored_station(cls, budget, case)(task, grasp_then_insert=True, grasp_budget=budget, render=False)
    if connector:                   # flat faces meet at several points, as the polygonal pegs' do; one point lets the plug sink in
        station.m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
        station.m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    else:
        staged = station.reset

        def reset(*args, **kwargs):
            result = staged(*args, **kwargs)
            ids = station.env._physics_profile_geom_ids
            station.m.geom_solref[ids], station.m.geom_solimp[ids] = HARD_CONTACT
            return result

        station.reset = reset
    return station, case


class PegsHost(ArmHost):
    cams = tuple(CAMERAS)
    aliases = {"front": "agentview", "hand": "wrist"}
    public = tuple(name for name in ARM_CALLS if name not in {"find", "measure", "things"})
    step_s = CONTROL_S


class PegsSession(Session):
    bench = "pegs"
    proxy = "hexashell.benches.libero.proxy"
    deadline_budgets = 1

    def __init__(self, family, clearance, seed, expected_state, step_limit, skill=None):
        super().__init__({"task_name": f"{family}_{clearance}um", "eval_seed": seed})
        self.family = family
        self.clearance = clearance
        self.seed = seed
        self.expected_state = expected_state
        self.budget = step_limit
        self.skill = skill
        self.connector = None
        self.station = self.renderer = self.host = None
        self.failure = None
        self.trajectory = []
        self.action_seconds = 0.0
        self.action_count = 0

    def open(self, settings, rec, attach):
        self.rec = rec
        st, self.connector = create_station(self.family, self.clearance, self.budget)
        st.reset(self.seed)
        self.station = st
        initial = st.truth(hold=False)
        if abs(float(initial["clearance_um"]) - self.clearance) > 0.1:
            raise RuntimeError("The loaded asset differs from the requested clearance")
        self.state_id = confirm(st, self.expected_state)
        if st.holding_part or st.steps:
            raise RuntimeError("The episode does not open with an empty gripper at step 0")
        self.renderer = mujoco.Renderer(st.m, height=480, width=640)
        self.robot_bodies = {st.base_body}
        for body in range(st.base_body + 1, st.m.nbody):
            if st.m.body_parentid[body] in self.robot_bodies:
                self.robot_bodies.add(body)
        self.start = self.proprio()["tcp"]
        self.grip = self.proprio()["width"] / 0.08
        self.orientation = Rotation.from_matrix(st.tcp_pose()[1])
        st.env._down_quat = lambda yaw: self.orientation.as_quat(scalar_first=True)
        self.capture()
        opened = {"facts": {"instruction": self.instruction, "horizon": self.budget}, "start": self.proprio(),
                  "level": 1 - 2 * self.grip}
        self.host = PegsHost(self, opened, log=rec.event, attach=attach)
        self.first = self.host.pictures()
        rec.event({"kind": "pegs_open", "state_id": self.state_id, "stage": "test" if self.skill else "learning"})

    @property
    def instruction(self):
        return f"Pick up the {PARTS[self.family][0]} from the table and insert it fully into its matching opening."

    def prompt_folder(self):
        return "pegs_learn"

    @property
    def step(self):
        return self.station.steps if self.station is not None else 0

    @property
    def step_limit(self):
        return self.budget

    @property
    def over(self):
        return self.step >= self.budget or bool(self.failure) or self.success()

    def success(self):
        return self.station is not None and self.station.pegs_score.step is not None

    @property
    def verdict(self):
        if self.station is None:
            return {"success": False}
        st = self.station
        return {"success": self.success(), "progress": st.truth(hold=False),
                "step": st.steps, "step_limit": self.budget}

    def fail(self, text):
        self.failure = text
        self.errors.append(text)

    def over_reason(self):
        return describe(self.verdict, failure=self.failure)

    def over_text(self):
        return self.over_reason()

    def dispatch(self, name, args, kwargs):
        return self.host.dispatch(name, args, kwargs)

    def card(self, settings):
        angles = shown_angles(self.start[:3, :3])
        table = self.station.calibration()["table_z"]
        text = (f"# Task card\n\nInstruction: {self.instruction}\n"
                f"Table surface: z = {table:.4f} m in the robot base frame. "
                f"Start grasp point: {np.round(self.start[:3, 3], 4).tolist()} m. "
                f"Start angles (pitch, yaw, roll): {angles} degrees.\n"
                f"The gripper is empty. The action budget is {self.budget} control steps. "
                "The evaluator ends the episode on a verified insertion.\n"
                "The pictures show the front and wrist cameras at the start.\n")
        if self.skill:
            text += "\n## Task skill\n" + self.skill.read_text().strip() + "\n"
        return text, {"task": self.info["task_name"], "skill": bool(self.skill)}

    def start_pictures(self):
        return list(self.first.items())

    def frames(self):
        return self.host.pictures()

    def result_fields(self, verdict):
        return {**super().result_fields(verdict), "family": self.family, "clearance_um_per_side": self.clearance,
                "state_id": getattr(self, "state_id", None), "wall_budget_s": None,
                "control_budget_steps": self.budget,
                "motion_commands": self.action_count, "action_execution_s": round(self.action_seconds, 3),
                "simulated_action_s": round(self.step * CONTROL_S, 3), "sensor_inputs": ["RGB-D", "proprioception"],
                "motion_backend": "PEGS FINEST guarded Cartesian control"}

    def conclude(self, timeout_s):
        if self.trajectory:
            self.capture()
            sim_time, qpos, force = zip(*self.trajectory)
            np.savez_compressed(Path(self.rec.dir) / "trajectory.npz", t=sim_time, qpos=qpos, force=force)
        return self.verdict

    def close(self):
        if self.renderer is not None:
            self.renderer.close()

    def capture(self):
        st = self.station
        self.trajectory.append((float(st.d.time), st.d.qpos.copy(), float(np.linalg.norm(st.force()[:3]))))

    def tick(self):
        self.station.tick()
        if self.step % 2 == 0:
            self.capture()

    def proprio(self):
        st = self.station
        p, rot = st.tcp_pose()
        pose = np.eye(4)
        pose[:3, :3] = rot @ TOOL_AXES
        pose[:3, 3] = st.B(p)
        width = float(st.env._arm_gripper_width("single"))
        return {"tcp": pose, "width": width}

    def observe(self, cams):
        st, render = self.station, self.renderer
        m, d = st.m, st.d
        out = {"step": st.steps, "images": {}, "depth": {}, "cameras": {}, "robot": {}}
        for public in cams:
            name = CAMERAS[public]
            idx = m.camera(name).id
            render.update_scene(d, camera=name, scene_option=st.view_opt)
            image = render.render()
            out["images"][public] = image.copy()
            render.enable_depth_rendering()
            out["depth"][public] = render.render().copy()
            render.disable_depth_rendering()
            render.enable_segmentation_rendering()
            seg = render.render()
            render.disable_segmentation_rendering()
            robot_geoms = np.flatnonzero(np.isin(m.geom_bodyid, tuple(self.robot_bodies)))
            out["robot"][public] = (seg[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM) & np.isin(seg[:, :, 0], robot_geoms)
            h, w = image.shape[:2]
            cam = np.eye(4)
            cam[:3, :3] = d.cam_xmat[idx].reshape(3, 3)
            cam[:3, 3] = st.B(d.cam_xpos[idx])
            out["cameras"][public] = {"pose": cam, "focal": h / (2 * math.tan(math.radians(m.cam_fovy[idx]) / 2)),
                                      "width": w, "height": h}
        return out

    def set_grip(self, opening):
        self.grip = opening
        self.station.grasp_adapter.apply_policy_gripper(0.08 * opening)

    def hold(self, steps):
        for _ in range(steps):
            if self.over or np.linalg.norm(self.station.force()[:3]) >= HARD_N:
                break
            self.tick()

    def move(self, pose, grip=None, dry_run=False, speed=None, via=()):
        st = self.station
        goals = [np.asarray(goal, dtype=float) for goal in (*via, pose)]
        ok = all(np.isfinite(goal).all() and np.linalg.norm(goal[:3, 3] - self.start[:3, 3]) <= 0.40
                 for goal in goals)
        check = {"ok": ok, "why": "" if ok else "Pose is outside the PEGS workspace"}
        if dry_run or not ok:
            return {"reach": check, "moved": False}
        if grip is not None:
            self.set_grip(grip)
        k0 = st.steps
        blocked = False
        for goal in goals:
            p, rot = st.tcp_pose()
            relative = Rotation.from_matrix(goal[:3, :3] @ TOOL_AXES.T @ rot.T).as_rotvec()
            if np.linalg.norm(st.force()[:3]) < 0.5 * SOFT_N:
                st.ref_p = p.copy()
            delta = st.base + goal[:3, 3] - st.ref_p
            max_step = min(speed or LIN_SPEED, LIN_SPEED) * CONTROL_S
            count = max(1, math.ceil(max(np.linalg.norm(delta) / max_step, np.linalg.norm(relative) / CONTROL_S)))
            dp = delta / count
            for index in range(count):
                if self.over:
                    break
                force = st.force()[:3]
                if np.linalg.norm(force) >= HARD_N:
                    blocked = True
                    st.ref_p = st.tcp_pose()[0].copy()
                    break
                mask = (np.abs(force) > SOFT_N) & (force * dp < 0)
                blocked |= mask.any()
                st.ref_p += np.where(mask, 0.0, dp)
                self.orientation = Rotation.from_rotvec(relative * ((index + 1) / count)) * Rotation.from_matrix(rot)
                self.tick()
            if self.over or blocked:
                break
        self.hold(20)
        actual = self.proprio()["tcp"]
        err_m = float(np.linalg.norm(actual[:3, 3] - pose[:3, 3]))
        err_deg = turn_deg(actual[:3, :3], pose[:3, :3])
        return {"reach": check, "moved": st.steps > k0, "reached": err_m < 0.0005 and err_deg < 0.5,
                "err_m": err_m, "err_deg": err_deg, "steps": st.steps - k0, "blocked": bool(blocked)}

    def call(self, op, **args):
        if op == "observe":
            return {"obs": self.observe(args["cams"]), "proprio": self.proprio()}
        if op == "state":
            return {"proprio": self.proprio()}
        started, before = time.monotonic(), self.step
        if op == "goto":
            result = self.move(**args)
        elif op == "arc":
            current = self.proprio()["tcp"]
            center, axis, angle = (np.asarray(args[key], dtype=float) for key in ("center", "axis", "angle"))
            goals = []
            for value in np.linspace(0, angle, max(2, math.ceil(abs(angle) / 12) + 1))[1:]:
                rot = Rotation.from_rotvec(axis * math.radians(value)).as_matrix()
                goal = current.copy()
                goal[:3, :3] = rot @ current[:3, :3]
                goal[:3, 3] = center + rot @ (current[:3, 3] - center)
                goals.append(goal)
            result = self.move(goals[-1], via=goals[:-1], grip=args.get("grip"), speed=args.get("speed"),
                               dry_run=args.get("dry_run", False))
        elif op == "gripper":
            self.set_grip(args["opening"])
            self.hold(35)
            level = 1 - 2 * self.grip
            result = {"width": self.proprio()["width"], "steps": self.step - before, "level": level, "goal": level}
        elif op == "wait":
            self.hold(args["n"])
            result = {"steps": self.step - before}
        elif op == "home":
            result = self.move(self.start)
            result.update(goal=self.start, home_m=result.get("err_m", 0), home_deg=result.get("err_deg", 0))
        else:
            raise Refused(f"Unknown operation {op!r}")
        if self.step != before:
            self.action_count += 1
            self.action_seconds += time.monotonic() - started
        return {"result": result, "proprio": self.proprio()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--family", choices=tuple(PARTS))
    parser.add_argument("--clearance-um", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--script", default="")
    parser.add_argument("--skill", type=Path)
    parser.add_argument("--step-limit", type=int, default=DEFAULT_STEP_LIMIT)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    reference = json.loads(args.reference.read_text()) if args.reference else {}
    family = args.family or reference.get("shape")
    clearance = args.clearance_um if args.clearance_um is not None else reference.get("clearance_um")
    seed = args.seed if args.seed is not None else reference.get("seed")
    if family not in PARTS or clearance not in PARTS[family][1:] or seed is None:
        parser.error("choose a valid PEGS family, clearance and seed")
    if args.step_limit < 1:
        parser.error("step limit must be positive")
    settings = episode.Settings.from_config({"model": "gpt-6-astra", "reasoning_effort": "high", "skills": False,
                                             "script": args.script})
    settings.budget_s = WALL_LIMIT_S
    settings.max_turns = TURN_LIMIT
    transport = "script" if args.script else model_transport()
    if transport == "codex":
        from codex_transport import CodexGateway

        episode.Gateway = CodexGateway
        settings.api = "openai"
        settings.api_key = lambda: ""
    elif transport == "api":
        base, key = api_settings()
        settings.api = "openai"
        settings.api_base = base
        settings.stream = False
        settings.api_key = lambda: key
    settings.model = "gpt-6-astra"
    settings.reasoning_effort = "high"
    session = PegsSession(family, clearance, seed, reference.get("state_id") or os.environ.get("PEGS_INIT_STATE"),
                          args.step_limit, args.skill)
    instance = episode.Episode(session, settings, args.out)
    instance.run()
    result = json.loads((Path(instance.rec.dir) / "result.json").read_text())
    result["model_transport"] = transport
    result_path = Path(instance.rec.dir) / "result.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"directory": str(instance.rec.dir), **result}, indent=2))
    if result["errors"] or result["end"] in {"error", "gateway_error"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
