"""Random-direction push test at several push sizes in one compile (PhoneBot only).

  python -B eval_push_sweep.py CHECKPOINT [CHECKPOINT ...] [--push 0.2 0.4 0.6 0.8 1.0]

Same test as eval_berkeley_ref.py --env phonebot --push P (vx = 0.3, 128 robots x 10 s,
a push every 3 s in a random direction), but all push sizes run side by side: the env
pushes at magnitude 1 times a per-robot info["push_scale"]. One compile per checkpoint
instead of one per push size (~2 min each). Numbers match eval_berkeley_ref.py
statistically, not robot for robot (different random streams). Run in WSL.
"""

import argparse
from pathlib import Path
import sys

from brax.training.acme import running_statistics
from brax.training.agents.ppo import checkpoint, networks
import jax
import jax.numpy as jp
from mujoco_playground.config import locomotion_params
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phonebot_walk_env import PhoneBotWalk, config_for_checkpoint

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("checkpoints", type=Path, nargs="+")
parser.add_argument("--push", type=float, nargs="+", default=[0.2, 0.4, 0.6, 0.8, 1.0])
parser.add_argument("--robots", type=int, default=128, help="per push size")
parser.add_argument("--cmd", type=float, nargs=3, default=[0.3, 0.0, 0.0])
parser.add_argument("--seconds", type=float, default=10.0)
parser.add_argument("--push-every", type=float, default=3.0)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

for ck in args.checkpoints:
    config = config_for_checkpoint(ck)
    config.push_config.enable = True
    config.push_config.magnitude_range = [1.0, 1.0]
    config.push_config.interval_range = [args.push_every, args.push_every]
    env = PhoneBotWalk(config)
    net_cfg = locomotion_params.brax_ppo_config("BerkeleyHumanoidJoystickFlatTerrain", "jax").network_factory
    net = networks.make_ppo_networks(env.observation_size, env.action_size,
                                     preprocess_observations_fn=running_statistics.normalize, **net_cfg)
    policy = jax.jit(networks.make_inference_fn(net)(checkpoint.load(str(ck)), deterministic=True))
    reset, step = jax.jit(jax.vmap(env.reset)), jax.jit(jax.vmap(env.step))
    local_linvel = jax.jit(jax.vmap(env.get_local_linvel))

    k, n = len(args.push), args.robots
    scale = jp.repeat(jp.asarray(args.push), n)
    state = reset(jax.random.split(jax.random.PRNGKey(args.seed), k * n))
    state = state.replace(info={**state.info, "command": jp.tile(jp.asarray(args.cmd), (k * n, 1)),
                                "push_scale": scale})
    alive = np.ones(k * n, bool)
    fwd, counted = np.zeros(k * n), np.zeros(k * n)
    warmup = int(round(1.0 / env.dt))
    for t in range(int(round(args.seconds / env.dt))):
        action, _ = policy(state.obs, jax.random.PRNGKey(0))
        state = step(state, action)
        alive &= ~(np.asarray(state.done) > 0)
        if t >= warmup:
            v = np.asarray(local_linvel(state.data))[:, 0]
            fwd += np.where(alive, v, 0)
            counted += alive
    print(f"\n### {ck}\n  vx={args.cmd[0]:g}, {n} robots x {args.seconds:g} s per push size, push every {args.push_every:g} s")
    for i, p in enumerate(args.push):
        a = alive[i * n:(i + 1) * n]
        speed = np.mean((fwd / np.maximum(counted, 1))[i * n:(i + 1) * n][a]) if a.any() else float("nan")
        print(f"  push {p:g}: fell {(~a).sum():3d}/{n} ({100 * (~a).mean():5.1f}%)  forward speed {speed:.3f}", flush=True)
