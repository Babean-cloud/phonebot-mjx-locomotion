"""Check or train the minimal PhoneBot standing task with MJX and Brax PPO."""

import argparse
from pathlib import Path

from brax.envs.wrappers.training import EvalWrapper
from brax.training.agents.ppo import train
import jax
import jax.numpy as jp
from ml_collections import config_dict
import mujoco
from mujoco import mjx
from mujoco_playground import wrapper
from mujoco_playground._src import mjx_env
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


EPISODE_LENGTH = 200  # 4 simulated seconds
PUSH_FIRST_TICK = 40  # 0.80 s
PUSH_LAST_TICK = 70  # 1.40 s


class PhoneBotStand(mjx_env.MjxEnv):
    def __init__(self, push_training=False):
        self._mj_model = mujoco.MjModel.from_xml_path(str(STAND_MODEL))
        sim_dt = self._mj_model.opt.timestep
        super().__init__(config_dict.create(ctrl_dt=CONTROL_DT, sim_dt=sim_dt))
        self._mjx_model = mjx.put_model(self._mj_model, impl="jax")
        self._position_ids, self._velocity_ids = joint_state_indices(self._mj_model)
        self._home = jp.asarray(self._mj_model.qpos0)
        self._home_targets = self._home[self._position_ids]
        self._root = self._mj_model.body("root").id
        self._right_knee = self._mj_model.actuator("J04_right_knee_pitch").id
        self.push_training = push_training

    @property
    def xml_path(self):
        return str(STAND_MODEL)

    @property
    def mj_model(self):
        return self._mj_model

    @property
    def mjx_model(self):
        return self._mjx_model

    @property
    def action_size(self):
        return self._mj_model.nu

    def _observation(self, data):
        return standing_observation(
            data, self._root, self._position_ids, self._velocity_ids,
            self._home_targets, jp.concatenate,
        )

    def reset(self, rng):
        data = mjx.make_data(self._mjx_model)
        # Each environment starts with a small horizontal velocity perturbation.
        horizontal = jax.random.uniform(rng, (2,), minval=-0.04, maxval=0.04)
        data = data.replace(
            qpos=self._home,
            qvel=jp.zeros_like(data.qvel).at[:2].set(horizontal),
            ctrl=self._home_targets,
        )
        data = mjx.forward(self._mjx_model, data)
        zero = jp.zeros((), dtype=data.qpos.dtype)
        metrics = {"upright": data.xmat[self._root, 2, 2], "pelvis_height": data.qpos[2]}
        info = {}
        if self.push_training:
            info = {"push_key": jax.random.fold_in(rng, 1), "push_episode": jp.int32(0)}
            metrics["push_impulse_ns"] = zero
        return mjx_env.State(
            data, self._observation(data), zero, zero, metrics, info,
        )

    def step(self, state, action):
        action = jp.clip(action, -1.0, 1.0)
        target = self._home_targets + ACTION_SCALE * action
        data = state.data
        info = state.info
        # EvalWrapper adds a reward entry before the inner scan.
        metrics = {**state.metrics}
        if self.push_training:
            # The cached auto-reset resets data.time but carries this counter in info.
            episode = info["push_episode"] + (data.time == 0).astype(jp.int32)
            info = {**info, "push_episode": episode}
            key = jax.random.fold_in(info["push_key"], episode)
            time_sample, magnitude_sample, direction_sample = jax.random.uniform(key, (3,))
            first_tick = PUSH_FIRST_TICK + (
                time_sample * (PUSH_LAST_TICK - PUSH_FIRST_TICK + 1)
            ).astype(jp.int32)
            tick = jp.rint(data.time / CONTROL_DT).astype(jp.int32)
            pushing = (tick >= first_tick) & (tick < first_tick + PUSH_DURATION_TICKS)
            magnitude = 0.5 + 2.5 * magnitude_sample
            direction = jp.sign(direction_sample - 0.4)
            # 40% +X, 40% -X, 20% no push. The pelvis receives a world-frame force.
            force = jp.where(pushing & (direction_sample < 0.8), direction * magnitude, 0.0)
            data = data.replace(xfrc_applied=data.xfrc_applied.at[self._root, 0].set(force))
            metrics["push_impulse_ns"] = jp.abs(force) * CONTROL_DT
        data = mjx_env.step(self._mjx_model, data, target, self.n_substeps)
        height = data.qpos[2]
        upright = data.xmat[self._root, 2, 2]
        finite = jp.all(jp.isfinite(data.qpos)) & jp.all(jp.isfinite(data.qvel))
        fallen = (height < MIN_PELVIS_HEIGHT) | (upright < MIN_UPRIGHT) | ~finite
        horizontal_speed_sq = jp.sum(data.qvel[:2] ** 2)
        pose_cost = jp.mean((data.qpos[self._position_ids] - self._home_targets) ** 2)
        action_cost = jp.mean(action**2)
        reward = self.dt * (
            upright - 2.0 * horizontal_speed_sq - 0.5 * pose_cost - 0.05 * action_cost
        )
        return state.replace(
            data=data,
            obs=jp.nan_to_num(self._observation(data), posinf=0.0, neginf=0.0),
            reward=jp.where(fallen, -1.0, reward),
            done=fallen.astype(reward.dtype),
            info=info,
            metrics={
                **metrics,
                "upright": jp.where(finite, upright, 0.0),
                "pelvis_height": jp.where(finite, height, 0.0),
            },
        )


def check_environment(env, count):
    keys = jax.random.split(jax.random.PRNGKey(1), count)
    eval_env = EvalWrapper(wrapper.wrap_for_brax_training(
        env, episode_length=EPISODE_LENGTH, action_repeat=1,
    ))
    zero_action = jp.zeros((count, env.action_size))

    @jax.jit
    def check(keys):
        knee_action = zero_action.at[:, env._right_knee].set(1.0)
        knee_initial = eval_env.reset(keys)
        initial_targets = knee_initial.data.ctrl[0]
        knee_step = eval_env.step(knee_initial, knee_action)
        initial = eval_env.reset(keys)
        settled = jax.lax.fori_loop(
            0, 20, lambda _, state: eval_env.step(state, zero_action), initial,
        )
        return settled, knee_step.data.ctrl[0] - initial_targets

    print(f"Compiling environment check for {count} parallel PhoneBots...", flush=True)
    state, command_change = check(keys)
    height = np.asarray(state.data.qpos[:, 2])
    # Three gravity components, three angular velocities, and two values per joint.
    expected_shape = (count, 6 + 2 * env.action_size)
    assert state.obs.shape == expected_shape, (state.obs.shape, expected_shape)
    assert np.isfinite(np.asarray(state.data.qpos)).all()
    assert np.isfinite(np.asarray(state.obs)).all()
    assert np.isfinite(np.asarray(state.reward)).all()
    assert np.isfinite(np.asarray(state.info["eval_metrics"].episode_metrics["reward"])).all()
    np.testing.assert_allclose(state.data.time, 20 * CONTROL_DT, atol=1e-6)
    assert not np.asarray(state.done).any(), "At least one standing baseline ended early"
    assert (height > 0.26).all() and (height < 0.32).all(), height
    expected = np.zeros(env.action_size)
    expected[env._right_knee] = ACTION_SCALE
    np.testing.assert_allclose(command_change, expected, atol=1e-6)
    print(f"Device: {state.obs.device}; observations: {state.obs.shape}; actions: {env.action_size}")
    print(f"Pelvis height after 0.4 s: {height.min():.4f}–{height.max():.4f} m")
    print(f"J04-only action changed its target by {float(command_change[env._right_knee]):.3f} rad")
    print("Brax evaluation wrapper preserved reward across steps.")
    print("PhoneBot environment check passed.")


def run_ppo(env, count, steps, checkpoint_dir, num_evals=4):
    def progress(n, metrics):
        reward = float(metrics["eval/episode_reward"])
        sps = metrics.get("training/sps")
        if not np.isfinite(reward) or (sps is not None and not np.isfinite(sps)):
            raise RuntimeError(f"Non-finite PPO metrics at {n} steps.")
        speed = "-" if sps is None else f"{float(sps):.1f}"
        impulse = metrics.get("eval/episode_push_impulse_ns")
        push = "" if impulse is None else f" eval_push_impulse_Ns={float(impulse):.3f}"
        print(f"steps={n} eval_reward={reward:.3f} sps={speed}{push}", flush=True)

    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    train.train(
        environment=env, num_timesteps=steps, num_envs=count,
        batch_size=count // 4, num_minibatches=4, unroll_length=16,
        episode_length=EPISODE_LENGTH, action_repeat=1, num_updates_per_batch=4,
        num_evals=num_evals, num_eval_envs=8, deterministic_eval=True,
        normalize_observations=True, learning_rate=3e-4, seed=1,
        wrap_env_fn=wrapper.wrap_for_brax_training, progress_fn=progress,
        save_checkpoint_path=str(checkpoint_dir) if checkpoint_dir is not None else None,
    )
    print("PhoneBot PPO training completed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Run PPO instead of the environment check")
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--steps", type=int, default=61_440)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument(
        "--num-evals", type=int, default=4,
        help="Number of PPO evaluations including the initial evaluation.",
    )
    parser.add_argument(
        "--push-training", action="store_true", help="Train with randomized mid-episode pushes.",
    )
    args = parser.parse_args()
    count = args.num_envs if args.num_envs is not None else (64 if args.train else 8)
    if count < 1 or (args.train and (count % 4 or args.steps < 1)):
        parser.error("use a positive env count; training requires a multiple of 4 and positive steps")
    if args.num_evals < 2:
        parser.error("--num-evals must be at least 2")
    env = PhoneBotStand(push_training=args.push_training)
    if args.train:
        run_ppo(env, count, args.steps, args.checkpoint_dir, args.num_evals)
    else:
        check_environment(env, count)


if __name__ == "__main__":
    main()
