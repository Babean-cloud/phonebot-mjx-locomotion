"""Reference walking run: Playground's Berkeley Humanoid joystick task, unchanged.

Purpose: see what a healthy PPO learning curve and training speed look like,
to compare against the PhoneBot stand-push run (reward 3.989 -> 3.994, ~800 SPS).
"""

import argparse
from functools import partial
from pathlib import Path
import time

from brax.training.agents.ppo import networks, train
from mujoco_playground import registry, wrapper
from mujoco_playground.config import locomotion_params

NAME = "BerkeleyHumanoidJoystickFlatTerrain"

parser = argparse.ArgumentParser()
parser.add_argument("--num-envs", type=int, default=2048)
parser.add_argument("--steps", type=int, default=150_000_000)
parser.add_argument("--num-evals", type=int, default=16)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

cfg = locomotion_params.brax_ppo_config(NAME, "jax").to_dict()
network = partial(networks.make_ppo_networks, **cfg.pop("network_factory"))
# Paper-default is 8192 envs; the 8 GB laptop GPU gets fewer. Keep
# batch_size * num_minibatches (= 8192) a multiple of num_envs.
cfg.update(num_envs=args.num_envs, num_timesteps=args.steps, num_evals=args.num_evals)
args.out.mkdir(parents=True, exist_ok=True)

start = time.time()


def progress(steps, metrics):
    minutes = (time.time() - start) / 60
    sps = metrics.get("training/sps", float("nan"))
    parts = [f"steps={steps:>11,}", f"min={minutes:6.1f}", f"sps={float(sps):8.0f}",
             f"reward={float(metrics['eval/episode_reward']):8.2f}"]
    # A few reward components, so we can see which terms the policy improves first.
    for key in ("tracking_lin_vel", "tracking_ang_vel", "feet_air_time", "termination"):
        value = metrics.get(f"eval/episode_reward/{key}")
        if value is not None:
            parts.append(f"{key}={float(value):7.2f}")
    print("  ".join(parts), flush=True)


env = registry.load(NAME, config_overrides={"impl": "jax"})
print(f"Env {NAME}: {args.num_envs} envs, {args.steps:,} steps -> {args.out}", flush=True)
train.train(
    environment=env, network_factory=network,
    wrap_env_fn=wrapper.wrap_for_brax_training,
    progress_fn=progress, seed=1,
    save_checkpoint_path=str(args.out.resolve()), **cfg,
)
print(f"Done in {(time.time() - start) / 60:.1f} min.", flush=True)
