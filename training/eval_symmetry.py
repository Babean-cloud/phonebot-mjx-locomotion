"""Left-right symmetry of a PhoneBot walking policy (paper Fig. 5 style).

  python -B training/eval_symmetry.py --checkpoint <run>/<steps> [--vx 0.3]

Nominal deterministic simulation (no noise, nominal XL430, no offset/backlash/pushes,
gait 1.5 Hz), straight-ahead command (vx, 0, 0), which is its own mirror image.
Two rollouts start from the home pose with the gait phases swapped:
  A: (right, left) = (0, pi)      B: (right, left) = (pi, 0)
A symmetric policy makes B the mirror image of A. Reported, after the first second:
  1. mirror RMSE: RMS over time and joints of q_B - mirror(q_A), in degrees
     (paper Fig. 5a; 0 = perfectly symmetric)
  2. torque share: mean |tau| of the right leg / both legs in rollout A (0.50 = even)
  3. mean posture offset: time-averaged q_A minus its own mirror, per joint pair,
     in degrees. A "one foot always in front" gait shows up in hip/ankle pitch.
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

from brax.training.acme import running_statistics
from brax.training.agents.ppo import checkpoint, networks
import jax
import jax.numpy as jp
from mujoco import mjx
from mujoco_playground.config import locomotion_params
import numpy as np

import phonebot_mirror as M
from phonebot_walk_env import PhoneBotWalk, config_for_checkpoint

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--vx", type=float, default=0.3)
parser.add_argument("--seconds", type=float, default=10.0)
args = parser.parse_args()

config = config_for_checkpoint(args.checkpoint)
config.noise_config.level = 0.0
config.randomize.enable = False
config.xl430.offset = 0.0
config.xl430.backlash = [0.0, 0.0]
config.push_config.enable = False
config.gait_frequency = [1.5, 1.5]
env = PhoneBotWalk(config)

net_cfg = locomotion_params.brax_ppo_config("BerkeleyHumanoidJoystickFlatTerrain", "jax").network_factory
ppo_network = networks.make_ppo_networks(env.observation_size, env.action_size,
                                         preprocess_observations_fn=running_statistics.normalize, **net_cfg)
policy = jax.jit(networks.make_inference_fn(ppo_network)(checkpoint.load(str(args.checkpoint)), deterministic=True))
step = jax.jit(env.step)
names = [env.mj_model.joint(j).name for j in env.mj_model.actuator_trnid[:, 0]]


def rollout(phase):
    s = env.reset(jax.random.PRNGKey(0))
    data = mjx.forward(env.mjx_model, s.data.replace(qpos=env._init_q, qvel=jp.zeros_like(s.data.qvel)))
    info = {**s.info, "command": jp.array([args.vx, 0.0, 0.0]), "phase": jp.asarray(phase),
            "last_act": jp.zeros(13)}
    s = s.replace(data=data, info=info)
    s = s.replace(obs=env._get_obs(s.data, s.info, jp.zeros(2, bool)))
    q, tau, fell = [], [], None
    key = jax.random.PRNGKey(0)
    for t in range(int(round(args.seconds / env.dt))):
        a, _ = policy(s.obs, key)
        s = step(s, a)
        if float(s.done) > 0 and fell is None:
            fell = (t + 1) * env.dt
        q.append(np.asarray(s.data.qpos[env._qadr]))
        tau.append(np.asarray(s.info["tau"]))
    return np.array(q), np.array(tau), fell


print(f"Compiling, then two {args.seconds:g} s rollouts at vx = {args.vx:g} m/s ...", flush=True)
qa, ta, fa = rollout([0.0, np.pi])
qb, tb, fb = rollout([np.pi, 0.0])
if fa or fb:
    print(f"Warning: fell at A {fa} s / B {fb} s; numbers after a fall are meaningless.")
w = int(round(1.0 / env.dt))
qa, qb, ta = qa[w:], qb[w:], ta[w:]

rmse = np.degrees(np.sqrt(np.mean((qb - M.mirror_joints(qa)) ** 2)))
right, left = np.abs(ta[:, 0:6]).mean(), np.abs(ta[:, 6:12]).mean()
offset = np.degrees(qa.mean(axis=0) - M.mirror_joints(qa.mean(axis=0)))

print(f"\nCheckpoint: {args.checkpoint}")
print(f"1. Mirror RMSE (B vs mirrored A): {rmse:.2f} deg   (0 = symmetric)")
print(f"2. Torque share, right leg: {right / (right + left):.3f}   (0.500 = even; "
      f"right {right:.3f}, left {left:.3f} N m)")
print("3. Mean posture offset, right minus mirrored left (deg):")
for i in range(6):
    print(f"   {names[i][4:]:18s} {offset[i]:+6.2f}")
print(f"   {'torso_yaw':18s} {offset[12] / 2:+6.2f}  (torso yaw itself; 0 = centred)")
