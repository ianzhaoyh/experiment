"""Exercise the HexaShell robot interface offline on one fixed seed per PEGS setting."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from pegs_scoring import SCORING_VERSION
from pegs_session import CAMERAS, DEFAULT_STEP_LIMIT, PARTS, PegsSession


def check(row):
    family, gap, seed = row["family"], int(row["clearance_um"]), int(row["seed"])
    session = PegsSession(family, gap, seed, row["state_id"], DEFAULT_STEP_LIMIT)
    rec = SimpleNamespace(event=lambda _: None)
    try:
        session.open(None, rec, attach=None)
        observation = session.observe(CAMERAS)
        for camera in CAMERAS:
            rgb = observation["images"][camera]
            depth = observation["depth"][camera]
            pose = observation["cameras"][camera]["pose"]
            if (rgb.shape != (480, 640, 3) or depth.shape != (480, 640)
                    or not np.isfinite(depth).all() or not (depth > 0).any()
                    or float(np.std(rgb)) < 3 or not np.isfinite(pose).all()):
                raise ValueError(f"Invalid RGB-D frame for {camera}")
        state = session.dispatch("state", (), {})
        if not state:
            raise ValueError("The HexaShell state tool returned no robot state")
        session.dispatch("wait", (1,), {})
        verdict = session.verdict
        if (verdict["step"] != 1 or verdict["success"]
                or verdict["progress"]["pegs_scoring"] != SCORING_VERSION):
            raise ValueError(f"Invalid first-step evaluation: {verdict}")
        return {"family": family, "clearance_um_per_side": gap, "seed": seed,
                "initial_state_matched": True, "cameras": list(CAMERAS),
                "control_steps_checked": verdict["step"], "scoring": SCORING_VERSION}
    finally:
        session.close()
        if session.station is not None:
            session.station.env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    rows = {}
    with args.roster.open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            rows.setdefault((row["family"], int(row["clearance_um"])), row)
    expected = {(family, gap) for family, (_, *gaps) in PARTS.items() for gap in gaps}
    if rows.keys() != expected:
        raise ValueError("The roster must cover all 16 main PEGS settings")
    failed = False
    for setting, row in rows.items():
        try:
            result = check(row)
        except (RuntimeError, ValueError, TypeError, OSError) as exc:
            failed = True
            result = {"family": setting[0], "clearance_um_per_side": setting[1], "seed": row["seed"],
                      "error": str(exc)}
        print(json.dumps(result), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
