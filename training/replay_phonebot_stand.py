"""Compare fixed-position PD and a saved PhoneBot policy under the same push."""

import argparse
from dataclasses import dataclass
from pathlib import Path

from brax.training.acme import running_statistics
from brax.training.agents.ppo import checkpoint, networks
import jax
import jax.numpy as jp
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
from train_phonebot_stand import EPISODE_LENGTH
from view_phonebot_recording import show_poses


PUSH_START_TICK = 50  # 1.00 s
PUSH_END_TICK = PUSH_START_TICK + PUSH_DURATION_TICKS
RECOVERY_TILT_DEG = 5.0
RECOVERY_SPEED = 0.03  # m/s
RECOVERY_HOLD_TICKS = 10  # 0.20 s


@dataclass
class Frame:
    qpos: np.ndarray
    tilt: float
    speed: float
    knee_target: float
    knee_angle: float
    knee_torque: float


@dataclass
class Trial:
    frames: list[Frame]
    fell: bool


def run_trial(model, push_force, policy=None):
    root = model.body("root").id
    knee = model.actuator("J04_right_knee_pitch").id
    position_ids, velocity_ids = joint_state_indices(model)
    home_targets = model.qpos0[position_ids]
    substeps = round(CONTROL_DT / model.opt.timestep)
    if substeps < 1 or not np.isclose(CONTROL_DT, substeps * model.opt.timestep):
        raise ValueError("The control period must be a multiple of the physics step.")

    data = mujoco.MjData(model)
    data.ctrl[:] = home_targets
    mujoco.mj_forward(model, data)

    def capture():
        return Frame(
            qpos=data.qpos.copy(),
            tilt=np.degrees(np.arccos(np.clip(data.xmat[root, 8], -1.0, 1.0))),
            speed=np.linalg.norm(data.qvel[:2]),
            knee_target=np.degrees(data.ctrl[knee] - home_targets[knee]),
            knee_angle=np.degrees(data.qpos[position_ids[knee]] - home_targets[knee]),
            knee_torque=data.qfrc_actuator[velocity_ids[knee]],
        )

    frames = [capture()]
    for tick in range(EPISODE_LENGTH):
        if policy is not None:
            obs = standing_observation(
                data, root, position_ids, velocity_ids, home_targets, np.concatenate,
            )
            action = np.asarray(policy(obs))
            if action.shape != (model.nu,) or not np.isfinite(action).all():
                raise ValueError("The checkpoint did not return 13 finite joint actions.")
            data.ctrl[:] = home_targets + ACTION_SCALE * np.clip(action, -1.0, 1.0)

        # xfrc_applied is a world-frame force and torque at the body's center of mass.
        pushing = PUSH_START_TICK <= tick < PUSH_END_TICK
        data.xfrc_applied[root, 0] = push_force if pushing else 0.0
        mujoco.mj_step(model, data, nstep=substeps)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise RuntimeError(f"Non-finite physics state at t={data.time:.2f} s.")

        frames.append(capture())
        if data.qpos[2] < MIN_PELVIS_HEIGHT or data.xmat[root, 8] < MIN_UPRIGHT:
            return Trial(frames, fell=True)

    return Trial(frames, fell=False)


def recovery_time(trial):
    if trial.fell:
        return None

    stable_start = None
    for tick in range(PUSH_END_TICK, len(trial.frames)):
        frame = trial.frames[tick]
        if frame.tilt <= RECOVERY_TILT_DEG and frame.speed <= RECOVERY_SPEED:
            if stable_start is None:
                stable_start = tick
            if tick - stable_start >= RECOVERY_HOLD_TICKS:
                return (tick - PUSH_END_TICK) * CONTROL_DT
        else:
            stable_start = None
    return None


def print_trial(name, trial):
    if trial.fell:
        end_time = (len(trial.frames) - 1) * CONTROL_DT
        print(f"\n{name}: fall threshold reached at t={end_time:.2f} s")
    else:
        print(f"\n{name}: remained standing for {EPISODE_LENGTH * CONTROL_DT:.2f} s")

    after_push_begins = trial.frames[PUSH_START_TICK:]
    if after_push_begins:
        peak_tilt = max(frame.tilt for frame in after_push_begins)
        min_height = min(frame.qpos[2] for frame in after_push_begins)
        print(f"  Peak tilt: {peak_tilt:.2f} deg | Lowest pelvis: {min_height:.3f} m")
    print(f"  Horizontal speed at end: {trial.frames[-1].speed:.3f} m/s")

    recovered = recovery_time(trial)
    recovery = f"{recovered:.2f} s after push ends" if recovered is not None else "not reached"
    print(f"  Recovery: {recovery}")
    print("  Time (s) | Knee target (deg) | Knee angle (deg) | Motor torque (N m)")
    # Sample at the push boundaries and at several times during recovery.
    sample_ticks = (PUSH_START_TICK, PUSH_END_TICK, PUSH_END_TICK + 10, 80, 100)
    for tick in sample_ticks:
        if tick < len(trial.frames):
            frame = trial.frames[tick]
            print(
                f"  {tick * CONTROL_DT:8.2f} | {frame.knee_target:17.2f} | "
                f"{frame.knee_angle:16.2f} | {frame.knee_torque:18.2f}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", required=True, type=Path,
        help="A saved step directory, such as 000000061440.",
    )
    parser.add_argument(
        "--push-force", type=float, default=3.0,
        help="Force in newtons along world X. Use a negative value for the opposite direction.",
    )
    parser.add_argument("--view", action="store_true", help="Replay both trials in MuJoCo.")
    parser.add_argument(
        "--recording-out", type=Path,
        help="Save a new .npz pose archive for replay on another platform.",
    )
    args = parser.parse_args()
    if not args.checkpoint.is_dir():
        parser.error(f"checkpoint directory does not exist: {args.checkpoint}")
    if not np.isfinite(args.push_force):
        parser.error("--push-force must be finite")
    if args.recording_out is not None:
        if args.recording_out.suffix.lower() != ".npz":
            parser.error("--recording-out must end with .npz")
        if args.recording_out.exists():
            parser.error(f"recording already exists: {args.recording_out}")

    model = mujoco.MjModel.from_xml_path(str(STAND_MODEL))
    print(f"Loading checkpoint: {args.checkpoint}", flush=True)
    # The standing trainer uses Brax's default PPO network with observation normalization.
    # Restoring its weights directly also works with Brax versions that fail to
    # deserialize the default (null) initializer in the saved network config.
    params = checkpoint.load(str(args.checkpoint))
    ppo_network = networks.make_ppo_networks(
        observation_size=6 + 2 * model.nu,
        action_size=model.nu,
        preprocess_observations_fn=running_statistics.normalize,
    )
    inference = jax.jit(networks.make_inference_fn(ppo_network)(params, deterministic=True))
    key = jax.random.PRNGKey(0)

    def policy(obs):
        action, _ = inference(jp.asarray(obs, dtype=jp.float32), key)
        return action

    print(
        f"Push: {args.push_force:g} N along world X, "
        f"t={PUSH_START_TICK * CONTROL_DT:.2f}–{PUSH_END_TICK * CONTROL_DT:.2f} s."
    )
    print("Recovery: tilt <= 5 deg and horizontal speed <= 0.03 m/s for 0.20 s.")
    print("Knee angles are relative to the home pose.")
    trials = (
        ("Fixed-position PD", run_trial(model, args.push_force)),
        ("PPO + PD", run_trial(model, args.push_force, policy=policy)),
    )
    for name, trial in trials:
        print_trial(name, trial)
    if args.recording_out is not None or args.view:
        poses = tuple(np.stack([frame.qpos for frame in trial.frames]) for _, trial in trials)
        if args.recording_out is not None:
            with args.recording_out.open("xb") as output:
                np.savez_compressed(output, control_dt=CONTROL_DT, pd=poses[0], ppo=poses[1])
            print(f"Saved pose recording: {args.recording_out}", flush=True)
        if args.view:
            show_poses(model, CONTROL_DT, poses)


if __name__ == "__main__":
    main()
