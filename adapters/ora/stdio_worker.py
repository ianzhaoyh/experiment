"""Run one isolated PEGS EnvironmentSession over an authenticated SSH stdio stream."""

import argparse
import base64
from contextlib import redirect_stdout
import gzip
import json
from pathlib import Path
import sys
import traceback

import cv2

from pegs_backend import ORAPegsSession


def serve(session, stream, output):
    observations = session.root / "observations"
    methods = {
        "start": session.start,
        "execute": session.execute,
        "status": session.status,
        "abort": session.abort,
        "begin_action_sequence": session.begin_action_sequence,
        "end_action_sequence": session.end_action_sequence,
        "persist_official_verdict": session.persist_official_verdict,
    }
    try:
        for line in stream:
            op, args = json.loads(line)
            if op == "close":
                break
            try:
                if op == "observe":
                    observation, _ = session.observe(observations)
                    folder = observations / observation["observation_id"]
                    paths = [folder / "observation.json"]
                    for camera in observation["cameras"].values():
                        paths.extend(folder / ref["path"] for ref in camera["files"].values())
                    files = {p.relative_to(folder).as_posix(): base64.b64encode(gzip.compress(p.read_bytes(), compresslevel=1)).decode()
                             for p in paths}
                    result = {"observation": observation, "files": files}
                else:
                    result = methods[op](*args)
                response = {"result": result}
            except Exception as exc:
                traceback.print_exc()
                response = {"error": f"{type(exc).__name__}: {exc}"}
            print(json.dumps(response, allow_nan=False), file=output, flush=True)
    finally:
        session.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("family")
    parser.add_argument("clearance", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("state_id")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    output = sys.stdout
    with redirect_stdout(sys.stderr):
        serve(ORAPegsSession(args.output, args.family, args.clearance, args.seed, args.state_id), sys.stdin, output)
