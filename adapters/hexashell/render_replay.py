"""Render the recorded pilot trajectory through the two PEGS cameras."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import mujoco
import numpy as np

from pegs_session import CAMERAS, create_station


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args()
    info = json.loads((args.run / "result.json").read_text())
    step_limit = info["step_limit"]
    st, _ = create_station(info.get("family", "circle"), info["clearance_um_per_side"], step_limit)
    st.reset(info["seed"])
    data = np.r_[st.d.qpos, st.d.qvel, st.ref_p, st.ref_yaw]
    if sha256(data.tobytes()).hexdigest() != info["state_id"]:
        raise RuntimeError("Replay initial scene differs from the original run")
    samples = np.load(args.run / "trajectory.npz", allow_pickle=False)
    t, qpos = samples["t"], samples["qpos"]
    if len(t) < 2 or not np.all(np.diff(t) >= 0):
        raise ValueError("Invalid trajectory")
    fps, w, h = 25, 512, 384
    ids = np.r_[np.searchsorted(t, np.arange(t[0], t[-1], args.speed / fps)), len(t) - 1]
    output = args.run / "episode.mp4"
    command = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{w * len(CAMERAS)}x{h}", "-framerate", str(fps), "-i", "-",
               "-an", "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
               str(output)]
    with mujoco.Renderer(st.m, height=h, width=w) as render, subprocess.Popen(command, stdin=subprocess.PIPE) as enc:
        with enc.stdin as stream:
            for i in ids:
                st.d.qpos[:] = qpos[i]
                mujoco.mj_forward(st.m, st.d)
                images = []
                for name in CAMERAS.values():
                    render.update_scene(st.d, camera=name, scene_option=st.view_opt)
                    images.append(render.render().copy())
                stream.write(np.hstack(images).tobytes())
        if enc.wait() != 0:
            raise RuntimeError("Replay encoding failed")
    print(f"{output} ({len(ids)} frames)")


if __name__ == "__main__":
    main()
