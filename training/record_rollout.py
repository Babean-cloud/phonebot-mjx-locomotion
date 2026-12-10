"""Record one robot's trajectory from a checkpoint (any variant), for rendering GIFs.

  python -B record_rollout.py CHECKPOINT out.npz [--cmd 0.3 0 0] [--seconds 10]
         [--push T VX VY ...]   # velocity kicks (m/s) at time T (s), e.g. --push 3 0 0.6 6 0 -0.6

Runs PhoneBotWalk itself (JAX), deterministic policy, no random pushes, randomization off.
Saves qpos and servo torque (actuator order) per control step, dt and the variant; render with render_rollout.py on Windows.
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
parser.add_argument("checkpoint", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--cmd", type=float, nargs=3, default=[0.3, 0.0, 0.0])
parser.add_argument("--seconds", type=float, default=10.0)
parser.add_argument("--push", type=float, nargs="*", default=[], help="triples: time vx vy")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
assert len(args.push) % 3 == 0, "--push takes triples"
pushes = {int(round(t / 0.02)): (vx, vy) for t, vx, vy in np.reshape(args.push, (-1, 3))}

config = config_for_checkpoint(args.checkpoint)
config.push_config.enable = False
config.randomize.enable = False
config.noise_config.level = 0.0
env = PhoneBotWalk(config)
net_cfg = locomotion_params.brax_ppo_config("BerkeleyHumanoidJoystickFlatTerrain", "jax").network_factory
net = networks.make_ppo_networks(env.observation_size, env.action_size,
                                 preprocess_observations_fn=running_statistics.normalize, **net_cfg)
policy = jax.jit(networks.make_inference_fn(net)(checkpoint.load(str(args.checkpoint)), deterministic=True))
reset, step = jax.jit(env.reset), jax.jit(env.step)

state = reset(jax.random.PRNGKey(args.seed))
state = state.replace(info={**state.info, "command": jp.asarray(args.cmd)})
qpos, tau, fell = [np.asarray(state.data.qpos)], [np.zeros(env.mj_model.nu)], None
for t in range(int(round(args.seconds / env.dt))):
    if t in pushes:
        kick = jp.asarray(pushes[t])
        # kick in the robot's heading frame, like a shove from the side or front
        quat = state.data.qpos[3:7]
        yaw = jp.arctan2(2 * (quat[0] * quat[3] + quat[1] * quat[2]), 1 - 2 * (quat[2] ** 2 + quat[3] ** 2))
        world = jp.array([jp.cos(yaw) * kick[0] - jp.sin(yaw) * kick[1], jp.sin(yaw) * kick[0] + jp.cos(yaw) * kick[1]])
        state = state.replace(data=state.data.replace(qvel=state.data.qvel.at[:2].add(world)))
    action, _ = policy(state.obs, jax.random.PRNGKey(0))
    state = step(state, action)
    state = state.replace(info={**state.info, "command": jp.asarray(args.cmd), "step": jp.int32(0)})
    if float(state.done) > 0 and fell is None:
        fell = (t + 1) * env.dt
        break
    qpos.append(np.asarray(state.data.qpos))
    tau.append(np.asarray(state.info["tau"]))
np.savez(args.output, qpos=np.array(qpos), tau=np.array(tau), dt=env.dt, variant=str(config.get("variant", "xl430-13")),
         cmd=np.asarray(args.cmd), pushes=np.asarray(args.push, float), fell=-1.0 if fell is None else fell)
q = np.array(qpos)
print(f"{args.checkpoint.name}: {len(q) * env.dt:.1f} s, fell {fell}, "
      f"distance {np.linalg.norm(q[-1, :2] - q[0, :2]):.2f} m -> {args.output}")
