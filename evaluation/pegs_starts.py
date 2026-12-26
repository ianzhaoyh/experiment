"""Does an episode open on the start that its split records? The last bits of a simulation differ between processors, so a start
whose hash differs still counts when the hole and the part are where the split has them, to 1 mm and 1 degree: enough to
notice a wrong seed or scene."""

import csv
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

SPLITS = Path(__file__).resolve().parents[1] / "splits"
COLUMNS = [f"{what}_{axis}" for what in ("hole", "part") for axis in ("x_mm", "y_mm", "z_mm", "yaw_deg")]
TOLERANCE = 1.0


def state_hash(station):
    return sha256(np.r_[station.d.qpos, station.d.qvel, station.ref_p, station.ref_yaw].tobytes()).hexdigest()


def place(station):
    """The hole's and the part's place (mm, from the robot's base) and yaw (degrees), in the order of COLUMNS."""
    found = []
    for body in (station.env._socket_body_id, station.env._peg_body_id):
        turn = station.d.xmat[body].reshape(3, 3)
        found += [*(1000 * (station.d.xpos[body] - station.base)), np.degrees(np.arctan2(turn[1, 0], turn[0, 0]))]
    return np.array(found)


@lru_cache(maxsize=None)
def recorded():
    rows = {}
    for name in ("main_test", "hexashell_learning"):
        with (SPLITS / f"{name}.tsv").open(newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                rows[row["state_id"]] = np.array([float(row[column]) for column in COLUMNS])
    return rows


def confirm(station, expected):
    """The id of the start the station stands on: the expected one, or an error. Without an expected one, its own hash."""
    actual = state_hash(station)
    if not expected or actual == expected:
        return actual
    want = recorded().get(expected)
    if want is None:
        raise RuntimeError(f"The start {actual} is not the expected {expected}, which main_test.tsv and hexashell_learning.tsv do not hold")
    off = place(station) - want
    off[[3, 7]] = (off[[3, 7]] + 180) % 360 - 180
    if np.abs(off).max() > TOLERANCE:
        raise RuntimeError(f"The start differs from the split (mm, degrees): {dict(zip(COLUMNS, off.round(3).tolist()))}")
    return expected
