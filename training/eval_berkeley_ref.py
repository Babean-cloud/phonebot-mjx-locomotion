"""Evaluate and render the Berkeley Humanoid reference policy.

The training log mixes two questions: random commands and random pushes.
This script asks them one at a time:
  1. Can it walk?          fixed command, --push 0
  2. How hard a push?      same command, raise --push step by step
Run it in WSL (playground-jax). The GIF opens in Windows.
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # offscreen rendering inside WSL

from brax.training.acme import running_statistics
from brax.training.agents.ppo import checkpoint, networks
import jax
import jax.numpy as jp
from mujoco_playground import registry
from mujoco_playground.config import locomotion_params
import numpy as np

NAME = "BerkeleyHumanoidJoystickFlatTerrain"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--env", choices=["berkeley", "phonebot"], default="berkeley",
                    help="phonebot = training/phonebot_walk_env.py (commands within ±0.5 m/s, pushes ~0.1-0.4 m/s)")
parser.add_argument("--robots", type=int, default=128, help="parallel robots, each one episode")
parser.add_argument("--seconds", type=float, default=10.0, help="at most 10: the env resamples the command after 500 steps")
parser.add_argument("--cmd", type=float, nargs=3, default=[0.5, 0.0, 0.0], metavar=("VX", "VY", "WZ"),
                    help="command in m/s, m/s, rad/s (training range is ±1 each)")
parser.add_argument("--push", type=float, default=0.0, help="push size in m/s added to the body; 0 turns pushes off")
parser.add_argument("--push-every", type=float, default=3.0, help="seconds between pushes")
parser.add_argument("--video", type=Path, help="write a GIF of robot 0, e.g. walk.gif")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--boxes", action="store_true", help="phonebot: render the collision boxes instead of the CAD model")
parser.add_argument("--height", type=int, default=480, help="phonebot CAD video height in pixels")
args = parser.parse_args()
if not 0 < args.seconds <= 10:
    parser.error("--seconds must be in (0, 10]")

if args.env == "phonebot":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from phonebot_walk_env import PhoneBotWalk, config_for_checkpoint
    config = config_for_checkpoint(args.checkpoint)  # the run's own home key etc.
    print(f"PhoneBot env: home key '{config.home_key}'")
else:
    config = registry.get_default_config(NAME)
config.push_config.enable = args.push > 0
config.push_config.magnitude_range = [args.push, args.push]
config.push_config.interval_range = [args.push_every, args.push_every]
if args.env == "phonebot":
    env = PhoneBotWalk(config)
else:
    env = registry.load(NAME, config=config, config_overrides={"impl": "jax"})
# Both envs train with the Berkeley PPO config (same network sizes and obs keys).
# checkpoint.load_policy() trips over the saved network config (KeyError: None)
# in brax 0.14.2, so rebuild the network from the training config instead.
net_cfg = locomotion_params.brax_ppo_config(NAME, "jax").network_factory
ppo_network = networks.make_ppo_networks(
    env.observation_size, env.action_size,
    preprocess_observations_fn=running_statistics.normalize, **net_cfg,
)
params = checkpoint.load(str(args.checkpoint))
policy = jax.jit(networks.make_inference_fn(ppo_network)(params, deterministic=True))

reset = jax.jit(jax.vmap(env.reset))
step = jax.jit(jax.vmap(env.step))
local_linvel = jax.jit(jax.vmap(env.get_local_linvel))
gyro = jax.jit(jax.vmap(env.get_gyro))

n = args.robots
cmd = jp.asarray(args.cmd)
state = reset(jax.random.split(jax.random.PRNGKey(args.seed), n))
# Override the random command; the observation catches up after one step.
state = state.replace(info={**state.info, "command": jp.tile(cmd, (n, 1))})

steps = int(round(args.seconds / env.dt))
warmup = int(round(1.0 / env.dt))  # ignore the first second while it gets going
alive = np.ones(n, bool)
fall_time = np.full(n, np.nan)
vel_err, yaw_err, fwd_speed, counted = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
key = jax.random.PRNGKey(0)  # unused by a deterministic policy
trajectory = []

print(f"Compiling, then running {n} robots for {args.seconds:g} s ...", flush=True)
for t in range(steps):
    action, _ = policy(state.obs, key)
    state = step(state, action)
    done = np.asarray(state.done) > 0
    fall_time[alive & done] = (t + 1) * env.dt
    alive &= ~done
    if t >= warmup:
        v = np.asarray(local_linvel(state.data))[:, :2]
        w = np.asarray(gyro(state.data))[:, 2]
        ok = alive & np.isfinite(v).all(axis=1)
        vel_err += np.where(ok, np.linalg.norm(v - np.asarray(cmd[:2]), axis=1), 0)
        yaw_err += np.where(ok, np.abs(w - float(cmd[2])), 0)
        fwd_speed += np.where(ok, v[:, 0], 0)
        counted += ok
    if args.video:
        trajectory.append(jax.tree.map(lambda x: x[0], state))

fell = ~alive
c = np.maximum(counted, 1)
push = f"push {args.push:g} m/s every {args.push_every:g} s" if args.push > 0 else "no push"
print(f"\nCommand vx={args.cmd[0]:g} vy={args.cmd[1]:g} wz={args.cmd[2]:g} | {push} | {n} robots x {args.seconds:g} s")
print(f"Fell:          {fell.sum()}/{n} ({100 * fell.mean():.1f}%)"
      + (f", median fall time {np.nanmedian(fall_time):.1f} s" if fell.any() else ""))
print(f"Speed error:   {np.mean((vel_err / c)[alive]) if alive.any() else float('nan'):.3f} m/s"
      f"  (mean |v_cmd - v|, standing robots, after 1 s)")
print(f"Yaw error:     {np.mean((yaw_err / c)[alive]) if alive.any() else float('nan'):.3f} rad/s")
print(f"Forward speed: {np.mean((fwd_speed / c)[alive]) if alive.any() else float('nan'):.3f} m/s  (asked {args.cmd[0]:g})")

if args.video:
    from PIL import Image

    names = [env.mj_model.camera(i).name for i in range(env.mj_model.ncam)]
    camera = "track" if "track" in names else None
    if args.env == "phonebot" and not args.boxes:
        # Same joints as the training model, plus the 509 CAD meshes: replay qpos only.
        import mujoco
        visual = mujoco.MjModel.from_xml_path(
            str(Path(__file__).resolve().parents[1] / "mjcf" / "phonebot_walk_visual.xml"))
        visual.vis.global_.offwidth, visual.vis.global_.offheight = 1920, 1080
        vdata = mujoco.MjData(visual)
        renderer = mujoco.Renderer(visual, height=args.height, width=args.height * 4 // 3)
        frames = []
        for s in trajectory[::2]:  # 25 fps
            vdata.qpos[:] = np.asarray(s.data.qpos)  # qpos is absolute: no home key needed here
            mujoco.mj_forward(visual, vdata)
            renderer.update_scene(vdata, camera="track")
            frames.append(renderer.render())
    else:
        frames = env.render(trajectory[::2], height=360, width=480, camera=camera)  # 25 fps
    images = [Image.fromarray(np.asarray(f)) for f in frames]
    args.video.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(args.video, save_all=True, append_images=images[1:], duration=40, loop=0)
    print(f"Video (robot 0, {'fell' if fell[0] else 'stayed up'}): {args.video}")
