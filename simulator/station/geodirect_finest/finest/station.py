"""Runtime subset of the verified Agent_Robo tabletop station."""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import textwrap

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as Rot


FINEST = Path(os.environ.get("FINEST_ROOT", Path.home() / "workspace/FINEST"))
PROFILES = {                       # FINEST's maintained insert_only profiles (config/<task>/sb3/<profile>/eval.yaml)
    "finest_usb_a": "connector_insert/sb3/usb_a_phase_episode_noise_5deg_5m",
    "finest_type_c": "connector_insert/sb3/type_c_phase_episode_noise_5deg_5m",
    "finest_charger": "charger_insert/sb3/default",
    "finest_circle": "regular_insert/sb3/circle_clearance_0p5mm_step_noise_4mm_20m",
    "finest_square": "regular_insert/sb3/square_clearance_2mm_step_noise_4mm_20m",
    "finest_triangle": "regular_insert/sb3/triangle_clearance_2mm_step_noise_4mm_20m",
    "finest_gear": "gear_insert/sb3/default",
    "finest_pentagon": "regular_insert/sb3/pentagon_clearance_2mm_step_noise_4mm_20m",
    "finest_octagon": "regular_insert/sb3/octagon_clearance_2mm_step_noise_4mm_20m",
    "finest_circle2": "regular_insert/sb3/circle_clearance_2mm_step_noise_4mm_20m",
    "finest_gear_assembly": "gear_assembly/sb3/default",
}
CAMERAS = {"front": "front", "wrist": "handcam_rgb"}
W_IMG, H_IMG = 640, 480
LIN_SPEED, ANG_SPEED = 0.05, 1.0          # m/s, rad/s: the guarded moves' top speeds
HARD_N, SOFT_N = 50.0, 10.0
EEF_TURN_RAD = 0.02                       # the loop's eef step: the turn per control step at most (1 rad/s)
EEF_REACH_M, EEF_REACH_DEG = 0.0005, 0.5  # a target reached within these
EEF_WORK_M = 0.20                         # the TCP is kept within this of where it started
STABLE_STEPS, FINEST_MAX_STEPS = 30, 500  # FINEST's evaluation (config/_shared/sb3/eval.yaml)
REC_EVERY = 2                             # a video frame every 2 control steps (25 per simulated second)
GRIP_MAX_M = 0.08
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

class Station:
    def __init__(self, task: str, grasp_then_insert: bool = False, grasp_budget: int = 1500, *,
                 render: bool = True, wrench_enabled: bool = True):
        import sys
        sys.path.insert(0, str(FINEST))
        from omegaconf import OmegaConf
        from envs.rl.common.profile import compose_profile
        from envs.rl.sb3.environment import make_single_arm_environment
        from benchmark.evaluation import _unwrap_env
        self.task, self.profile = task, PROFILES[task]
        self.grasp_then_insert = grasp_then_insert
        self.grasp_budget = int(grasp_budget)
        self.wrench_enabled = wrench_enabled
        self._wrench_active = wrench_enabled
        self.short_grasp_trial = grasp_then_insert and self.grasp_budget <= 500
        self.turn_settle_steps = None
        self.grasp_adapter = None
        self.grasp_step = None
        self.holding_part = False
        _, cfg = compose_profile(FINEST / "config" / self.profile / "eval.yaml")
        self.envcfg = OmegaConf.to_container(cfg.environment, resolve=True)
        env = make_single_arm_environment(seed=0, camera_keys=("front", "wrist") if render else (), render_mode=None,
                                          environment_config=self.envcfg,
                                          include_grasp_fixture=grasp_then_insert,
                                          policy_config={"asymmetric": {"enabled": False, "critic_state_order": None}})
        self.env = _unwrap_env(env)
        self.m, self.d = self.env._model, self.env._data
        m = self.m
        # FINEST_PHYSICS=torsional (a local change, not FINEST's benchmark physics): the held part's contacts get
        # torsional and rolling friction (condim 6). FINEST's are condim 3, and the part pivots in the fingers about
        # their normal under an off-centre push (24-31 deg over an episode, 2026-12-08).
        # MuJoCo's torsional friction is a length: the frictional torque it allows is that times the normal force, so
        # it stands for the contact patch's effective lever, and a contact takes the larger of the two surfaces'. The
        # part's geoms carry 0.2 m, dead under condim 3 but about 4.8 N m once condim 6 wakes it (the grip presses
        # ~24 N) -- welded, and the gear then jams on its teeth instead of settling. Lowered to the fingers' own
        # 0.005 m (FINEST's silicone pads, ~0.12 N m against the ~0.01 N m an off-centre push puts on the part) the
        # contact is FINEST's own number throughout: the part no longer pivots, and nothing jams (measured
        # 2026-12-10, 100 held-out seeds: teacher 82/96/98 and the net 65/76/64 on USB-A/charger/gear, the gear's
        # jams 61 -> 0). FINEST_TORSION overrides it for a sweep.
        self.physics = os.environ.get("FINEST_PHYSICS", "finest")
        if self.physics == "torsional":
            pb = self.env._peg_body_id
            gs = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == pb]
            m.geom_condim[gs] = 6
            m.geom_friction[gs, 1] = float(os.environ.get("FINEST_TORSION", 0.005))
        elif self.physics != "finest":
            raise ValueError(f"FINEST_PHYSICS={self.physics!r}: finest | torsional")
        self.tcp = self.env.pinch_site_id
        fs = m.sensor(self.env.robot.force_sensor).id
        ts = m.sensor(self.env.robot.torque_sensor).id
        self.ft_site = int(m.sensor_objid[fs])
        self.f_adr, self.t_adr = int(m.sensor_adr[fs]), int(m.sensor_adr[ts])
        self.base_body = m.body("link0").id
        self.renderer = mujoco.Renderer(m, H_IMG, W_IMG) if render else None
        self.view_opt = mujoco.MjvOption()
        self.view_opt.sitegroup[:] = 0                       # the cameras see no sites (the model's markers)
        self.soft, self.label, self.rec, self.seed = SOFT_N, "", None, None

    def B(self, p):
        """A world point in the base frame B (link0's origin; its axes are the world's)."""
        return np.asarray(p, float) - self.base

    def tcp_pose(self):
        return self.d.site_xpos[self.tcp].copy(), self.d.site_xmat[self.tcp].reshape(3, 3).copy()

    def raw_wrench(self):
        """The wrist sensor in B axes: what the arm above exerts on the hand below it (force, torque)."""
        R = self.d.site_xmat[self.ft_site].reshape(3, 3)
        sd = self.d.sensordata
        return np.r_[R @ sd[self.f_adr:self.f_adr + 3], R @ sd[self.t_adr:self.t_adr + 3]]

    def force(self):
        """On the tool from what it touches (pushing down onto a surface reads +z), less the tare."""
        return -(self.w_filt - self.tare) if self._wrench_active else np.zeros(6)

    def reset(self, seed, out=None, video=None, *, preinsert_start=None):
        if self.rec is not None:
            self.video_end()
        e = self.env
        e.reset(seed=int(seed))
        self.turn_settle_steps = None
        self.grasp_step = None
        self.holding_part = False
        if self.grasp_then_insert:
            from benchmark.grasp_planning import GraspThenInsertAdapter

            self.grasp_adapter = GraspThenInsertAdapter(e, {})
            self.grasp_adapter.stage_for_policy(int(seed))
            self.grasp_adapter.configure_end_to_end_evaluation(max_steps=self.grasp_budget)
        self.seed = int(seed)
        self.base = self.d.xpos[self.base_body].copy()
        self.steps, self.run_len, self.stable_at, self.first_success = 0, 0, None, None
        self.hard_control_limit = None
        self.invalid, self.fmax, self.label = "", 0.0, "start"
        self.ref_p, _ = self.tcp_pose()
        self.start_p = self.ref_p.copy()
        self.ref_yaw = float(e._current_yaw)
        self.w_filt = self.raw_wrench()
        self.tare = self.w_filt.copy()
        # Use the same staging controller before changing the episode's sensing.
        self._wrench_active = True
        staged = None
        if preinsert_start is not None:
            raise ValueError('The PEGS snapshot supports tabletop resets')
        self._wrench_active = self.wrench_enabled
        if video:
            self._rec_start(video)
        meta = {"task": self.task, "finest_profile": self.profile, "seed": self.seed, "finest_task_id":
                self.envcfg.get("task_id"), "asset_id": self.envcfg.get("asset_id"),
                "insertion_depth_m": float(e._rl_socket_height), "grasp_then_insert": self.grasp_then_insert,
                "phase_tolerance_deg": None if not e._asset else e._asset.phase_tolerance_deg,
                "yaw_symmetry_order": int(e._yaw_symmetry_order())}
        return {"calibration": self.calibration(), "meta": meta, "staged": staged}

    def hand_box(self):
        """The hand and fingers in the TCP's frame (x, y, z ranges, m), with a margin: the points the agent leaves out."""
        m, d = self.m, self.d
        p, R = self.tcp_pose()
        bodies = {m.body(n).id for n in self.env.robot.hand_bodies}
        pts = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] not in bodies:
                continue
            gR, gp = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            else:
                s = m.geom_size[g]
                v = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float) * \
                    (s if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX else [s[0], s[0], s[1] if
                     m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER else s[0]])
            pts.append(((v @ gR.T + gp) - p) @ R)
        P = np.concatenate(pts)
        lo, hi = P.min(0) - 0.004, P.max(0) + 0.002
        lo[2] = min(lo[2], -0.2)
        return [[round(float(a), 4), round(float(b), 4)] for a, b in zip(lo, hi)]

    def calibration(self):
        m, d = self.m, self.d
        p_t, R_t = self.tcp_pose()
        T_B_tcp = np.eye(4)
        T_B_tcp[:3, :3], T_B_tcp[:3, 3] = R_t, self.B(p_t)
        cams = {}
        for name, mj in CAMERAS.items():
            cid = m.camera(mj).id
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = d.cam_xmat[cid].reshape(3, 3), self.B(d.cam_xpos[cid])
            f = (H_IMG / 2) / math.tan(math.radians(float(m.cam_fovy[cid])) / 2)
            row = {"mujoco_camera": mj, "fovy_deg": float(m.cam_fovy[cid]), "f": f, "cx": W_IMG / 2, "cy": H_IMG / 2,
                   "T_W_cam": T.round(6).tolist()}
            if m.cam_bodyid[cid] != 0:
                row["on_tcp"] = True
                row["T_tcp_cam"] = (np.linalg.inv(T_B_tcp) @ T).round(6).tolist()
            cams[name] = row
        table = self.env._table_body_id
        tops = [d.geom_xpos[g][2] + m.geom_size[g][2] for g in range(m.ngeom)
                if m.geom_bodyid[g] == table and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
        return {"frame": "W (here B): the robot base, link0, x away from the robot, y left, z up; m",
                "image": [W_IMG, H_IMG], "R_W_base": np.eye(3).tolist(), "cameras": cams,
                "table_z": round(float(max(tops) - self.base[2]), 5),
                "tip_along_tcp_z_m": float(self.env._rl_peg_grasp_to_tip),   # the part's end, as meant to sit in the grip
                "hand_box_tcp_m": self.hand_box(), "finest": str(FINEST), "profile": self.profile}

    def tick(self):
        """One FINEST control step (20 ms) towards the reference: the increment from where the TCP is now."""
        if self.hard_control_limit is not None and self._limit(self.hard_control_limit):
            return
        if self.grasp_then_insert and self._limit(self.grasp_budget):
            return
        e = self.env
        p, _ = self.tcp_pose()
        a = np.zeros(6)
        a[:3] = (self.ref_p - p) / e._pos_action_threshold
        a[5] = (self.ref_yaw - e._current_yaw) / e._rot_action_threshold[2]
        if self.grasp_adapter is not None:
            self.grasp_adapter.apply_policy_gripper(float(e._gripper_hold_width))
        _, _, _, _, info = e.step_imitation_action(a)
        self.steps += 1
        self.w_filt = 0.5 * self.w_filt + 0.5 * self.raw_wrench()
        self.fmax = max(self.fmax, float(np.linalg.norm(self.force()[:3])))
        if self.grasp_adapter is not None:
            self.holding_part = self.grasp_adapter.grasp_established()
            if self.holding_part and self.grasp_step is None:
                self.grasp_step = self.steps
            self.grasp_adapter.update_end_to_end_safety(grasp_established=self.holding_part)
        ok = bool(info.get("is_success")) and (not self.grasp_then_insert or self.grasp_step is not None)
        if ok and self.first_success is None:
            self.first_success = self.steps
        self.run_len = self.run_len + 1 if ok else 0
        if self.run_len >= STABLE_STEPS and self.stable_at is None:
            self.stable_at = self.steps
        if info.get("invalid_physics_reason") and not self.invalid:
            self.invalid = f"{info['invalid_physics_reason']} (step {self.steps})"
        if self.rec is not None and self.steps % REC_EVERY == 0:
            self._frame()

    def _limit(self, limit_steps):
        return limit_steps is not None and self.steps >= int(limit_steps)

    def truth(self, hold=True, limit_steps=None):
        """FINEST's own scoring. If the part is in but not yet for 30 steps in a row, hold the hand there until it is
        (FINEST's evaluation keeps stepping too) -- at most 30 steps."""
        e = self.env
        if hold and self.stable_at is None and self.run_len > 0:
            for _ in range(STABLE_STEPS - self.run_len):
                if self._limit(limit_steps):
                    break
                self.tick()
        met = e.compute_task_metrics()
        yaw_err = None
        try:
            if e._yaw_symmetry_order():
                yaw_err = round(math.degrees(float(e._symmetry_aware_yaw_error_rad())), 2)
        except Exception:                                   # noqa: BLE001
            pass
        success_now = bool(e._compute_success_metrics()) and (not self.grasp_then_insert or self.grasp_step is not None)
        return {"success_now": success_now, "stable_success_step": self.stable_at,
                "success_finest": self.stable_at is not None and self.stable_at <= FINEST_MAX_STEPS,
                "success_any": self.stable_at is not None, "first_success_step": self.first_success,
                "steps": self.steps, "grasp_step": self.grasp_step, "grasp_maintained": self.holding_part,
                "root_xy_mm": round(float(met.root_xy) * 1000, 2),
                "root_z_mm": round(float(met.root_z) * 1000, 2), "depth_mm": round(float(e._rl_socket_height) * 1000, 2),
                "yaw_err_deg": yaw_err, "phase_tolerance_deg": None if not e._asset else e._asset.phase_tolerance_deg,
                "invalid_physics": self.invalid, "max_force_n": round(self.fmax, 2), "sim_s": round(float(self.d.time), 2)}

    def _rec_start(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        w, h = 2 * W_IMG, H_IMG + 64
        proc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                                 f"{w}x{h}", "-r", str(50 // REC_EVERY), "-i", "-", "-c:v", "libx264", "-pix_fmt",
                                 "yuv420p", "-crf", "23", str(path)], stdin=subprocess.PIPE)
        self.rec = {"proc": proc, "path": str(path), "frames": 0}

    def _frame(self):
        from PIL import Image, ImageDraw, ImageFont
        r, imgs = self.renderer, []
        for mj in CAMERAS.values():
            r.update_scene(self.d, camera=mj, scene_option=self.view_opt)
            imgs.append(r.render())
        img = Image.new("RGB", (2 * W_IMG, H_IMG + 64), (20, 20, 20))
        img.paste(Image.fromarray(np.concatenate(imgs, 1)), (0, 0))
        font = ImageFont.truetype(FONT, 16) if Path(FONT).exists() else ImageFont.load_default()
        dr = ImageDraw.Draw(img)
        e = self.env
        met = e.compute_task_metrics()
        status = (f"{self.task} seed {self.seed}  step {self.steps}  xy {met.root_xy * 1000:.1f} mm  "
                  f"z {met.root_z * 1000:.1f} mm  " + ("SUCCESS (stable)" if self.stable_at else
                                                      "in" if self.run_len else ""))
        dr.text((8, H_IMG + 4), status, fill=(255, 220, 120), font=font)
        dr.text((8, H_IMG + 26), textwrap.shorten(self.label, 150), fill=(230, 230, 230), font=font)
        for j, cam in enumerate(CAMERAS):
            dr.text((j * W_IMG + 8, 6), cam, fill=(255, 255, 255), font=font)
        self.rec["proc"].stdin.write(np.asarray(img).tobytes())
        self.rec["frames"] += 1

    def video_end(self):
        if self.rec is None:
            return {"video": None, "frames": 0}
        rec, self.rec = self.rec, None
        rec["proc"].stdin.close()
        rec["proc"].wait(120)
        return {"video": rec["path"], "frames": rec["frames"]}
