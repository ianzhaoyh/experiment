"""Experimental ORA environment-session adapter for the existing PEGS station."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ora.contracts.action import RUNTIME_ACTION_SCHEMA, target_state_phases, validate_runtime_action
from ora.environment.base import ENVIRONMENT_STATUS_SCHEMA, validate_environment_status

from pegs_session import CAMERAS, DEFAULT_STEP_LIMIT, PegsSession


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ORAPegsSession:
    """Expose measured cameras and one Franka TCP through ORA's environment boundary."""

    def __init__(self, root, family, gap, seed, state_id):
        self.root = Path(root)
        self.task = f"{family}_{gap}um"
        self.seed = seed
        self.robot = PegsSession(family, gap, seed, state_id, DEFAULT_STEP_LIMIT)
        self.sequence = 0
        self.action_count = 0
        self.last_receipt = None
        self.observation_binding = None
        self.phases = []
        self.parent_id = None
        self.abort_reason = None

    def describe(self):
        return {"schema": "ora.public-environment-context.v1", "environment_id": "pegs",
                "embodiment_id": "franka_panda", "robot_models": ["Franka Panda"],
                "controller": RUNTIME_ACTION_SCHEMA, "public_cameras": list(CAMERAS)}

    def start(self):
        self.root.mkdir(parents=True, exist_ok=False)
        self.robot.open(None, SimpleNamespace(event=lambda _: None, dir=self.root), attach=None)
        return {"task": self.task, "seed": self.seed, "public_environment_context": self.describe(),
                "table_surface_z_m": self.robot.station.calibration()["table_z"],
                "initial_state_sha256": self.robot.state_id}

    def proprioception(self):
        state = self.robot.proprio()
        pose = state["tcp"]
        return {"end_effectors": {"right": {"pose_xyz_xyzw": [*pose[:3, 3], *Rotation.from_matrix(pose[:3, :3]).as_quat()],
                                            "gripper": float(np.clip(state["width"] / 0.08, 0, 1))}}}

    def observe(self, destination):
        public = self.robot.observe(CAMERAS)
        key = f"pegs:{self.task}:{self.sequence:04d}"
        target = Path(destination) / key
        cameras, images = {}, []
        for name in CAMERAS:
            rgb, depth, camera = public["images"][name], public["depth"][name], public["cameras"][name]
            height, width = depth.shape
            folder = target / name
            folder.mkdir(parents=True)
            files = {"rgb_lossless_png": folder / "rgb.png", "depth_numpy_m_f32": folder / "depth-m.npy",
                     "calibration": folder / "calibration.json"}
            rgb_path = files["rgb_lossless_png"]
            if not cv2.imwrite(str(rgb_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                raise OSError(f"Could not save observation for {name}")
            np.save(files["depth_numpy_m_f32"], depth.astype(np.float32, copy=False), allow_pickle=False)
            optical_to_world = camera["pose"] @ np.diag([1, -1, -1, 1])
            focal = camera["focal"]
            write_json(files["calibration"], {"intrinsic_cv": [[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]],
                                              "extrinsic_cv": np.linalg.inv(optical_to_world).tolist(),
                                              "cam2world_gl": camera["pose"].tolist(), "depth_unit": "metres"})
            cameras[name] = {"width": width, "height": height, "mount": "right_wrist" if name == "wrist" else "fixed_world",
                             "calibration_dynamic": name == "wrist", "modalities": ["rgb", "depth", "calibration"],
                             "files": {k: {"path": p.relative_to(target).as_posix(), "sha256": fingerprint(p),
                                           "bytes": p.stat().st_size} for k, p in files.items()}}
            images.append(rgb_path)
        payload = {"schema": "ora-observation.v1", "observation_id": key, "task": self.task, "sequence": self.sequence,
                   "main_camera": "agentview", "cameras": cameras, "proprioception": self.proprioception(),
                   "previous_execution_receipt": self.last_receipt,
                   "forbidden_modalities_absent": ["actor_state", "object_gt_pose", "segmentation", "contact",
                                                   "success_predicate", "expert_program", "task_source"]}
        manifest = target / "observation.json"
        write_json(manifest, payload)
        self.observation_binding = key, fingerprint(manifest)
        self.sequence += 1
        return payload, images

    def begin_action_sequence(self, payload):
        action = validate_runtime_action(payload)
        if self.parent_id is not None or (action["observation_id"], action["bound_observation_sha256"]) != self.observation_binding:
            raise ValueError("Action sequence must bind to the current observation")
        self.phases = list(target_state_phases(action))
        self.parent_id = action["action_id"]

    def end_action_sequence(self, parent_id):
        if parent_id != self.parent_id:
            raise ValueError("Action sequence parent mismatch")
        self.parent_id, self.phases, self.observation_binding = None, [], None

    def execute(self, payload):
        action = validate_runtime_action(payload)
        if (self.is_terminal or action["schema"] != RUNTIME_ACTION_SCHEMA
                or (action["observation_id"], action["bound_observation_sha256"]) != self.observation_binding
                or action["arguments"]["arm"] != "right"):
            raise ValueError("Action must address the available arm from the current observation")
        if self.parent_id is not None:
            if not self.phases or action != self.phases[0]:
                raise ValueError("Action phase differs from the supervisor-approved target state")
            self.phases.pop(0)
        before_step = self.robot.step
        before = self.proprioception()
        args = action["arguments"]
        if action["action"] == "move_pose":
            pose = np.eye(4)
            pose[:3, 3] = args["position_m"]
            pose[:3, :3] = Rotation.from_quat(args["orientation_xyzw"]).as_matrix()
            feedback = self.robot.call("goto", pose=pose)["result"]
        else:
            feedback = self.robot.call("gripper", opening=args["gripper"])["result"]
        after = self.proprioception()
        reached = after["end_effectors"]["right"]
        receipt = {"schema": "ora.pegs-motion-receipt.v1", "action": action, "before": before,
                   "after": after, "control_steps": self.robot.step - before_step,
                   "reached_pose_xyz_xyzw": reached["pose_xyz_xyzw"], "reached_gripper": reached["gripper"],
                   "state_changed": self.robot.step > before_step, "feedback": feedback}
        if action["action"] == "move_pose":
            receipt["commanded_pose_xyz_xyzw"] = [*args["position_m"], *args["orientation_xyzw"]]
        path = self.root / "receipts" / f"action-{self.action_count:04d}.json"
        write_json(path, receipt)
        self.action_count += 1
        if self.parent_id is None:
            self.observation_binding = None
        self.last_receipt = {"path": path.relative_to(self.root).as_posix(), "sha256": fingerprint(path), "receipt": receipt}
        return self.last_receipt

    def status(self):
        reason = self.abort_reason
        if not reason and self.robot.over:
            reason = "official_success" if self.robot.success() else "step_limit"
        return validate_environment_status({"schema": ENVIRONMENT_STATUS_SCHEMA, "phase": "terminal" if reason else "running",
                                            "terminal": bool(reason), "reason": reason, "source": "pegs_evaluator",
                                            "policy_visibility": "control_only", "signals": []})

    @property
    def is_terminal(self):
        return self.status()["terminal"]

    def abort(self, reason):
        self.abort_reason = reason

    def persist_official_verdict(self):
        truth = self.robot.verdict
        result = {"schema": "ora.pegs-verdict.v1", "official_success": truth["success"], "control_steps": truth["step"],
                  "verified_success_step": truth["progress"]["pegs_success_step"],
                  "physics_flag": truth["progress"]["invalid_physics"], "status": self.status(),
                  "action_execution_s": self.robot.action_seconds, "motion_commands": self.robot.action_count}
        write_json(self.root / "official-verdict.json", result)
        return result

    def finalize_operator_video(self):
        return None

    def close(self):
        if self.robot.station is not None:
            self.robot.conclude(0)
        self.robot.close()
        if self.robot.station is not None:
            self.robot.station.env.close()
