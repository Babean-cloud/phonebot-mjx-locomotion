"""Play a recorded fixed-PD and PPO comparison in native MuJoCo."""

import argparse
from pathlib import Path
import time

import mujoco
import numpy as np


from phonebot_stand_model import STAND_MODEL


def show_poses(model, control_dt, poses):
    import mujoco.viewer

    data = mujoco.MjData(model)
    names = ("Fixed-position PD", "PPO + PD")
    selection = (0, None)

    def select(key):
        nonlocal selection
        if key in (ord("1"), ord("2")):
            selection = (key - ord("1"), time.monotonic())

    print("\nViewer: press 1 for fixed PD, 2 for PPO. Close the window to finish.", flush=True)
    with mujoco.viewer.launch_passive(model, data, key_callback=select) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = (0.0, 0.0, 0.25)
            viewer.cam.distance = 1.0
            viewer.cam.azimuth = 140
            viewer.cam.elevation = -15
        active_selection = None
        while viewer.is_running():
            if selection != active_selection:
                active_selection = selection
                print(f"Showing: {names[active_selection[0]]}", flush=True)
                playback_start = time.monotonic()
            frames = poses[active_selection[0]]
            cycle_time = (len(frames) - 1) * control_dt + 0.8
            elapsed = (time.monotonic() - playback_start) % cycle_time
            tick = min(int(elapsed / control_dt), len(frames) - 1)
            with viewer.lock():
                data.qpos[:] = frames[tick]
                data.time = tick * control_dt
                mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(0.01)


def read_recording(path, model):
    with np.load(path, allow_pickle=False) as archive:
        control_dt = archive["control_dt"].item()
        poses = (archive["pd"], archive["ppo"])
    if not np.isfinite(control_dt) or control_dt <= 0.0:
        raise ValueError("Recording control interval must be finite and positive.")
    for frames in poses:
        if frames.ndim != 2 or frames.shape[0] == 0 or frames.shape[1] != model.nq:
            raise ValueError("Recording poses do not match the standing model.")
        if not np.isfinite(frames).all():
            raise ValueError("Recording contains non-finite poses.")
    return control_dt, poses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Pose archive created by replay_phonebot_stand.py.")
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(STAND_MODEL))
    control_dt, poses = read_recording(args.recording, model)
    show_poses(model, control_dt, poses)


if __name__ == "__main__":
    main()
