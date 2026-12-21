"""PEGS peg model factory extracted from the experiment checkout."""
import hashlib
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
FINEST = Path(os.environ["FINEST_ROOT"]).resolve()
STEPS = 500
TASK = "finest_circle2"
PEG_RGBD_OFFSCREEN_SAMPLES = 0
POLYGON_SIDES = {"triangle": 3, "pentagon": 5, "octagon": 8}


def asset_id(clearance, shape):
    profile = "round" if shape == "circle" else shape
    return f"mjfit_{profile}16_radial{clearance}um"


def peg_asset_root(clearance, shape):
    return ROOT / "assets"

def benchmark_station_type(clearance, budget=STEPS, no_wrench=False, shape="circle", pickup_tilt=False):
    sys.path.insert(0, str(FINEST))
    from benchmark.evaluation import _unwrap_env
    from envs import assets
    from envs.rl.sb3 import environment
    from geodirect_finest.finest import station as fs

    class BenchmarkStation(fs.Station):
        def __init__(self, *args, **kwargs):
            make_environment = environment.make_single_arm_environment

            def use_benchmark_asset(*env_args, **env_kwargs):
                original_root = assets._ASSET_ROOT
                assets._ASSET_ROOT = peg_asset_root(clearance, shape)
                env_kwargs["environment_config"]["asset_id"] = asset_id(clearance, shape)
                try:
                    env = make_environment(*env_args, **env_kwargs)
                    # RGB-D rays start at pixel centres. EGL can resolve depth
                    # from an off-centre sample with offscreen MSAA enabled.
                    _unwrap_env(env)._model.vis.quality.offsamples = PEG_RGBD_OFFSCREEN_SAMPLES
                    return env
                finally:
                    assets._ASSET_ROOT = original_root

            kwargs["wrench_enabled"] = not no_wrench
            environment.make_single_arm_environment = use_benchmark_asset
            try:
                super().__init__(*args, **kwargs)
            finally:
                environment.make_single_arm_environment = make_environment
            if shape in POLYGON_SIDES:
                from mujoco import mjtEnableBit

                # A single off-center contact under a flat mesh can make a resting peg slide.
                self.m.opt.enableflags |= int(mjtEnableBit.mjENBL_MULTICCD)
            self.m.opt.timestep = .001
            self.env._n_substeps = 20  # 20 ms controller, 1 ms collision simulation
            self.env._compute_success_metrics = self.passed
            if pickup_tilt:
                from scipy.spatial.transform import Rotation

                down_quat = self.env._down_quat
                self.approach_tilt = np.zeros(3)

                def tilted_down(yaw):
                    if not self.approach_tilt.any():
                        return down_quat(yaw)
                    base = Rotation.from_quat(down_quat(yaw), scalar_first=True)
                    return (Rotation.from_rotvec(self.approach_tilt) * base).as_quat(scalar_first=True)

                self.env._down_quat = tilted_down

        def reset(self, *args, **kwargs):
            if pickup_tilt:
                self.approach_tilt.fill(0.)
            result = super().reset(*args, **kwargs)
            if self.grasp_then_insert:
                state = np.r_[self.d.qpos, self.d.qvel, self.ref_p, self.ref_yaw]
                result["staged"] = {"state_id": hashlib.sha256(state.tobytes()).hexdigest(), "invalid": self.invalid}
                if pickup_tilt:
                    result["meta"]["eef_approach"] = True
            return result

        def eef_pose(self, command):
            axis = np.asarray(command["approach"], dtype=float)
            if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-9:
                raise ValueError("approach requires a nonzero finite 3-vector")
            axis /= np.linalg.norm(axis)
            tilt_axis = np.cross([0., 0., -1.], axis)
            angle = np.arccos(np.clip(-axis[2], -1., 1.))
            if angle > np.deg2rad(12.):
                raise ValueError("approach must be within 12 degrees of vertical down")
            target = tilt_axis * (angle / np.linalg.norm(tilt_axis)) if angle > 1e-7 else np.zeros(3)
            start_step = self.steps
            limit = int(command["limit_steps"])
            delta = target - self.approach_tilt
            if np.linalg.norm(delta) > np.deg2rad(.05):
                initial = self.approach_tilt.copy()
                self.ref_p = self.tcp_pose()[0].copy()
                self.ref_yaw = self.env._current_yaw
                count = max(5, int(np.ceil(np.linalg.norm(delta) / .012)))
                for i in range(min(count + 12, max(0, limit - self.steps))):
                    self.approach_tilt = initial + min((i + 1) / count, 1.) * delta
                    self.tick()
            tilt_steps = self.steps - start_step
            result = self.eef(command["tcp_m"], command.get("closing"), float(command["speed_m"]),
                              float(command["force_n"]), limit, command.get("gap_m"))
            result["steps"] += tilt_steps
            return result

        def tip_metrics(self):
            pose = self.d.site_xpos[self.env.peg_tip_site_id] - self.d.site_xpos[self.env.socket_site_id]
            frame = self.d.xmat[self.env._socket_body_id].reshape(3, 3)
            local = pose @ frame
            axis = (self.d.site_xpos[self.env.peg_grasp_site_id] - self.d.site_xpos[self.env.peg_tip_site_id]).copy()
            tilt = np.degrees(np.arccos(np.clip(axis @ frame[:, 2] / np.linalg.norm(axis), -1., 1.)))
            return np.linalg.norm(local[:2]), local[2], tilt

        def passed(self):
            radial, z, tilt = self.tip_metrics()
            return bool(radial <= (clearance + 50) * 1e-6 and z <= .0001 and tilt <= 1.
                        and (shape == "circle" or abs(self.peg_yaw_error()) <= self.env._asset.phase_tolerance_deg))

        def peg_yaw_error(self):
            peg = self.d.xmat[self.env._peg_body_id].reshape(3, 3)
            socket = self.d.xmat[self.env._socket_body_id].reshape(3, 3)
            local = socket.T @ peg[:, 0]
            period = 360. / self.env._yaw_symmetry_order()
            return (np.degrees(np.arctan2(local[1], local[0])) + period / 2) % period - period / 2

        def truth(self, hold=True, limit_steps=None):
            result = super().truth(hold, limit_steps)
            radial, z, tilt = self.tip_metrics()
            stable_step = result["stable_success_step"]
            return {**result, "success_finest": stable_step is not None and stable_step <= budget,
                    "tip_radial_um": round(radial * 1e6, 2), "tip_above_exit_mm": round(z * 1e3, 3),
                    "peg_tilt_deg": round(tilt, 3), "clearance_um": clearance, "physics_timestep_s": self.m.opt.timestep,
                    "physics_multicontact": shape in POLYGON_SIDES}

    return BenchmarkStation
