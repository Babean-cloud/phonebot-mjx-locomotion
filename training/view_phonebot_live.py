"""Run a live PhoneBot standing push test in native MuJoCo."""

import argparse
from pathlib import Path
from queue import SimpleQueue
import time

import mujoco
import numpy as np

from phonebot_stand_model import (
    ACTION_SCALE,
    CONTROL_DT,
    MIN_PELVIS_HEIGHT,
    MIN_UPRIGHT,
    PUSH_DURATION_TICKS,
    STAND_MODEL,
    joint_state_indices,
    standing_observation,
)


TAP_FORCE = 3.0  # newtons, along world X


class StandingPolicy:
    """Evaluate the exported, deterministic Brax PPO actor using NumPy."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as archive:
            self.mean = archive["mean"]
            self.std = archive["std"]
            self.layers = tuple(
                (archive[f"kernel_{i}"], archive[f"bias_{i}"])
                for i in range(archive["layer_count"].item())
            )
            self.action_size = archive["action_size"].item()

    def __call__(self, observation):
        x = (np.asarray(observation, dtype=np.float32) - self.mean) / self.std
        for kernel, bias in self.layers[:-1]:
            x = x @ kernel + bias
            x = x / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))  # SiLU
        kernel, bias = self.layers[-1]
        logits = x @ kernel + bias
        return np.tanh(logits[:self.action_size])


class LiveStand:
    def __init__(self, model, policy):
        self.model = model
        self.policy = policy
        self.data = mujoco.MjData(model)
        self.root = model.body("root").id
        self.position_ids, self.velocity_ids = joint_state_indices(model)
        self.home_targets = model.qpos0[self.position_ids]
        self.n_substeps = round(CONTROL_DT / model.opt.timestep)
        if self.n_substeps < 1 or not np.isclose(CONTROL_DT, self.n_substeps * model.opt.timestep):
            raise ValueError("The control interval must be a multiple of the physics timestep.")
        self.reset(use_policy=False)

    def reset(self, use_policy):
        mujoco.mj_resetData(self.model, self.data)
        self.data.ctrl[:] = self.home_targets
        mujoco.mj_forward(self.model, self.data)
        self.use_policy = use_policy
        self.push_direction = 0
        self.push_ticks_left = 0
        self.stable_ticks = 0
        self.fell = False

    def push(self, direction):
        if not self.fell and not self.push_ticks_left:
            self.push_direction = direction
            self.push_ticks_left = PUSH_DURATION_TICKS

    def step(self):
        if self.fell:
            return

        data = self.data
        if self.use_policy:
            obs = standing_observation(
                data, self.root, self.position_ids, self.velocity_ids,
                self.home_targets, np.concatenate,
            )
            data.ctrl[:] = self.home_targets + ACTION_SCALE * self.policy(obs)

        # viewer.sync() supplies mouse forces. A keyboard tap is superimposed
        # only for this physics step so it never overwrites a mouse drag.
        mouse_force_x = data.xfrc_applied[self.root, 0]
        if self.push_ticks_left:
            data.xfrc_applied[self.root, 0] += self.push_direction * TAP_FORCE
            self.push_ticks_left -= 1
        mujoco.mj_step(self.model, data, nstep=self.n_substeps)
        data.xfrc_applied[self.root, 0] = mouse_force_x

        upright = data.xmat[self.root, 8]
        self.fell = data.qpos[2] < MIN_PELVIS_HEIGHT or upright < MIN_UPRIGHT
        speed = np.linalg.norm(data.qvel[:2])
        stable = upright >= np.cos(np.deg2rad(5.0)) and speed <= 0.03
        self.stable_ticks = self.stable_ticks + 1 if stable else 0

    def status(self):
        if self.fell:
            return "Fallen - press R"
        if self.push_ticks_left:
            return "Push"
        if self.stable_ticks >= 10:
            return "Steady"
        return "Moving"


def show_test(model, policy):
    import glfw
    import mujoco.viewer

    sim = LiveStand(model, policy)
    events = SimpleQueue()
    bindings = {glfw.KEY_1, glfw.KEY_2, glfw.KEY_R, glfw.KEY_LEFT, glfw.KEY_RIGHT}

    def on_key(key):
        if key in bindings:
            events.put(key)

    with mujoco.viewer.launch_passive(
        model, sim.data, key_callback=on_key, show_left_ui=False, show_right_ui=False,
    ) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = (0.0, 0.0, 0.25)
            viewer.cam.distance = 1.0
            viewer.cam.azimuth = 140
            viewer.cam.elevation = -15
        viewer.sync()
        while viewer.is_running():
            started = time.monotonic()
            with viewer.lock():
                while not events.empty():
                    key = events.get_nowait()
                    if key in (glfw.KEY_1, glfw.KEY_2):
                        sim.reset(use_policy=(key == glfw.KEY_2))
                    elif key == glfw.KEY_R:
                        sim.reset(use_policy=sim.use_policy)
                    else:
                        sim.push(-1 if key == glfw.KEY_LEFT else 1)
                sim.step()
                mode = "PPO + PD" if sim.use_policy else "Fixed PD"
                state = sim.status()
                mouse_force = np.linalg.norm(sim.data.xfrc_applied[:, :3])
            viewer.set_texts([
                (None, None, "Control\nStatus\nMouse force", f"{mode}\n{state}\n{mouse_force:.1f} N"),
                (None, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                 "1  Fixed PD  |  2  PPO + PD  |  R  Reset\n"
                 "Left / right arrows: 3 N tap\n"
                 "Double-click torso, then Ctrl + right-drag to push", None),
            ])
            viewer.sync()
            time.sleep(max(0.0, CONTROL_DT - (time.monotonic() - started)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path, help="NumPy policy from export_phonebot_policy.py.")
    args = parser.parse_args()
    policy = StandingPolicy(args.policy)
    spec = mujoco.MjSpec.from_file(str(STAND_MODEL))
    spec.modelname = "PhoneBot Live Push"
    show_test(spec.compile(), policy)


if __name__ == "__main__":
    main()
