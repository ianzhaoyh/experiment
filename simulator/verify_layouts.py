"""Verify PEGS initial state hashes without opening a renderer or calling a model."""
import argparse
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from pegs_session import DEFAULT_STEP_LIMIT, create_station


def state_hash(station):
    state = np.r_[station.d.qpos, station.d.qvel, station.ref_p, station.ref_yaw]
    return sha256(state.tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", type=Path, nargs="+")
    parser.add_argument("--one-per-setting", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    groups = defaultdict(dict)
    for split in args.splits:
        with split.open(newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                setting = row["family"], int(row["clearance_um"])
                key = int(row["seed"])
                old = groups[setting].setdefault(key, row["state_id"])
                if row["state_id"] != old:
                    raise ValueError(f"{setting}, seed {key} has conflicting fingerprints")
    jobs = [(family, gap, dict(list(seeds.items())[:1]) if args.one_per_setting else seeds)
            for (family, gap), seeds in groups.items()]
    if args.workers == 1:
        for job in jobs:
            print(json.dumps(check_setting(job)), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(check_setting, jobs):
                print(json.dumps(result), flush=True)


def check_setting(job):
    family, gap, seeds = job
    tested = 0
    for seed, reference in seeds.items():
        station, _ = create_station(family, gap, DEFAULT_STEP_LIMIT)
        try:
            station.reset(seed)
            actual = state_hash(station)
            if actual != reference or station.steps or station.holding_part:
                raise RuntimeError(f"{family} {gap} µm seed {seed}: initial state {actual}, expected {reference}")
            station.tick()
            verdict = station.truth(hold=False)
            if station.steps != 1 or verdict["pegs_success"]:
                raise RuntimeError(f"{family} {gap} µm: invalid first step or verdict")
            tested += 1
        finally:
            station.env.close()
    return {"family": family, "clearance_um": gap, "matched": tested}


if __name__ == "__main__":
    main()
