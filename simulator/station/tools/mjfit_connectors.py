"""PEGS connector model factory extracted from the experiment checkout."""
import math
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ASSET_ROOT = ROOT / "assets"
FINEST = Path(os.environ["FINEST_ROOT"]).resolve()
ADAPTER = "regular_insert/sb3/circle_clearance_2mm_step_noise_4mm_20m"
CONNECTORS = dict.fromkeys(("usb_a", "usb_a_50um", "usb_c", "usb_c_40um", "hdmi", "hdmi_40um", "rj45", "rj45_50um"), {})
NATIVE_SOLREF, NATIVE_SOLIMP = (0.0015, 1.0), (0.995, 0.999, 0.0001, 0.5, 2.0)
MJFIT_SOLREF, MJFIT_SOLIMP = (0.002, 1.0), (0.99, 0.999, 0.001, 0.5, 2.0)


def register(connector):
    from geodirect_finest.finest import station as fs

    task = task_name(connector)
    fs.PROFILES[task] = ADAPTER
    return task


def native(connector):
    return bool(CONNECTORS[connector].get("native"))

def peg(connector):
    return bool(CONNECTORS[connector].get("peg"))

def asset_root(connector):
    return ASSET_ROOT

def task_name(connector):                  # (finest_: the closed loop's FINEST insert tool goes by the prefix)
    kind = "tight" if native(connector) else "peg" if peg(connector) else "mjfit"
    return f"finest_{kind}_{connector}"

def asset_id(connector):
    spec = CONNECTORS[connector]
    return spec.get("native") or spec.get("peg") or f"mjfit_{connector}_v1"

def info(connector):
    """The asset's metadata (written by `assets`; FINEST's own for a native asset, its clearance made the side's)."""
    import yaml
    meta = yaml.safe_load((asset_root(connector) / asset_id(connector) / "metadata.yaml").read_text())
    if meta.get("phase_tolerance_deg") is None:
        meta["phase_tolerance_deg"] = 90.0
    if native(connector):
        meta["clearance_mm"] = float(meta["clearance_mm"]) / 2
        meta["clearance_exported_m"] = float(meta["clearance_exported_m"]) / 2
    return meta

def station_type(connector, *, no_wrench=False):
    sys.path.insert(0, str(FINEST))
    from envs import assets
    from envs.rl.sb3 import environment
    from geodirect_finest.finest import station as fs
    register(connector)
    aid, is_native = asset_id(connector), native(connector)
    if is_native:
        # FINEST's round handle between the Panda's flat pads is a hinge: the pin's tip swung at 0.75 N sideways
        # (measured, 2026-12-16), and its chamfered tip turns every push on the rim into a sideways force -- the pin
        # tilted 2 deg and slid 10 mm up the fingers under a 2 N push. The local physics the FINEST batches v8+ ran
        # with (station.py: the held part's contacts condim 6, torsional friction 0.005 m) holds it to 4.5 N sideways.
        os.environ.setdefault("FINEST_PHYSICS", "torsional")
        os.environ.setdefault("FINEST_TORSION", "0.005")

    class ConnectorStation(fs.Station):
        def __init__(self, *args, **kwargs):
            make_environment = environment.make_single_arm_environment

            def use_asset(*env_args, **env_kwargs):
                original = assets._ASSET_ROOT
                assets._ASSET_ROOT = original if is_native else asset_root(connector)
                env_kwargs["environment_config"]["asset_id"] = aid
                # FINEST's sb3 profile "soft_contact" is kept for the fingers (their pads at solref 3 ms: the grip
                # FINEST tunes), but at every reset it also overwrites the part's own contacts (solref 3 ms, solimp
                # 0.95/0.99), and at these 50-100 um fits the plug then sinks 0.1-1 mm into the walls and swings 0.4 mm
                # sideways while seated. The plug's and the socket's are put back to mjfit's after it (see below).
                # ("noslip10" instead left the fingers at their XML default, soft: the plug slid in the grip under
                # 3.5 N along its axis, against 10 N in FINEST's own USB-A; 2026-12-15.)
                # FINEST draws the part's place in the grip over +-3 mm (x, z), sized for its 1.5x-scale parts (their
                # USB-A handle is 21.6 mm long). mjfit's are real size (USB-C's handle 12.3 mm long, 15 mm tall): at
                # -4.5 mm the pads held USB-C with 1.2 N a finger and it slid from the first step (2026-12-15). +-1 mm.
                # (FINEST's gripper is kept: 7500 N/m on the finger joint, so the squeeze follows the handle's
                # thickness -- about 16 N on these 8.3-8.4 mm handles. Raising the stiffness toward the 24.5 N FINEST
                # gives its own USB-A made some grasps collapse in its settle, 2026-12-15.)
                held = env_kwargs["environment_config"]["randomization"]["reset"]["held_peg_position"]
                held["low"] = [v / 3 for v in held["low"]]
                held["high"] = [v / 3 for v in held["high"]]
                try:
                    return make_environment(*env_args, **env_kwargs)
                finally:
                    assets._ASSET_ROOT = original

            kwargs["wrench_enabled"] = not no_wrench
            environment.make_single_arm_environment = use_asset
            try:
                super().__init__(*args, **kwargs)
            finally:
                environment.make_single_arm_environment = make_environment
            self.m.opt.timestep = .001
            self.env._n_substeps = 20
            m, env = self.m, self.env
            part = [g for g in range(m.ngeom) if m.geom_bodyid[g] in (env._peg_body_id, env._socket_body_id)]
            profile = env._apply_physics_profile

            def mjfit_contacts():
                profile()
                m.geom_solref[part] = NATIVE_SOLREF if is_native else MJFIT_SOLREF
                m.geom_solimp[part] = NATIVE_SOLIMP if is_native else MJFIT_SOLIMP

            env._apply_physics_profile = mjfit_contacts
            mjfit_contacts()
            self.env._compute_success_metrics = self.passed
            self.clearance = float(self.env._asset.metadata["clearance_exported_m"]) / (2 if is_native else 1)

        def tip_metrics(self):
            e, d = self.env, self.d
            frame = d.xmat[e._socket_body_id].reshape(3, 3)
            local = (d.site_xpos[e.peg_tip_site_id] - d.site_xpos[e.socket_site_id]) @ frame
            axis = d.site_xpos[e.peg_grasp_site_id] - d.site_xpos[e.peg_tip_site_id]
            tilt = math.degrees(math.acos(np.clip(axis @ frame[:, 2] / np.linalg.norm(axis), -1., 1.)))
            return float(np.linalg.norm(local[:2])), float(local[2]), tilt

        def yaw_error_deg(self):
            e, d = self.env, self.d
            Rs, Rp = d.xmat[e._socket_body_id].reshape(3, 3), d.xmat[e._peg_body_id].reshape(3, 3)
            order = max(1, e._yaw_symmetry_order())
            a = math.atan2(Rp[1, 0], Rp[0, 0]) - math.atan2(Rs[1, 0], Rs[0, 0])
            period = 2 * math.pi / order
            return math.degrees((a + period / 2) % period - period / 2)

        def penetration_m(self):
            """The deepest peg-socket contact now (m, > 0 inside), from the contact list."""
            m, d, e = self.m, self.d, self.env
            pair = {e._peg_body_id, e._socket_body_id}
            deepest = 0.0
            for i in range(d.ncon):
                c = d.contact[i]
                if {int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])} == pair:
                    deepest = max(deepest, -float(c.dist))
            return deepest

        def passed(self):
            """Through the plate: the tip within 0.1 mm of the lower face or past it, inside the opening laterally,
            tilted under 2 deg (a plug fully in can lean up to about atan(2 c / depth): 2.3 deg for USB-A)."""
            radial, z, tilt = self.tip_metrics()
            self.pen_max = max(getattr(self, "pen_max", 0.0), self.penetration_m())
            return bool(radial <= self.clearance + 50e-6 and z <= 1e-4 and tilt <= 2.0)

        def reset(self, *args, **kwargs):
            out = super().reset(*args, **kwargs)
            self.pen_max = 0.0
            return out

        def truth(self, hold=True, limit_steps=None):
            result = super().truth(hold, limit_steps)
            radial, z, tilt = self.tip_metrics()
            return {**result, "tip_radial_um": round(radial * 1e6, 2), "tip_above_exit_mm": round(z * 1e3, 3),
                    "peg_tilt_deg": round(tilt, 3), "yaw_deg": round(self.yaw_error_deg(), 3),
                    "max_penetration_mm": round(getattr(self, "pen_max", 0.0) * 1000, 3),
                    "clearance_um": round(self.clearance * 1e6, 1)}

    return ConnectorStation
