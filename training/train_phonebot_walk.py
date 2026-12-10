"""Check or train the PhoneBot walking environment (phonebot_walk_env.py).

  python -B training/train_phonebot_walk.py check            # 8 robots, zero action, 2 s
  python -B training/train_phonebot_walk.py train --out ~/phonebot-checkpoints/walk-v1-<date>
  python -B training/train_phonebot_walk.py train --seed 2 --out ...           # same run, other seed
  python -B training/train_phonebot_walk.py train --curriculum 0.4 0.7 1.0 --out ...
  python -B training/train_phonebot_walk.py train --mirror --out ...

Speed: read `sps` from the training log. Timing env.step one call at a time from Python
says ~2000 steps/s and is meaningless; PPO's compiled rollout ran ~370k steps/s (11-25).

PPO settings are Playground's Berkeley Humanoid joystick config (the reference run
that worked on this laptop), with 2048 envs.
"""

import argparse
from functools import partial
from pathlib import Path
import time

import jax
import jax.numpy as jp
import numpy as np

from phonebot_walk_env import PhoneBotWalk, VARIANTS, config_for_variant


def check(env, n=8, seconds=2.0):
    """Batch the environment and check the home pose under zero actions."""
    print(f"Checking {env._variant}: {env.mj_model.nu} motors, {env.action_size} actions", flush=True)
    reset = jax.jit(jax.vmap(env.reset))
    step = jax.jit(jax.vmap(env.step))
    state = reset(jax.random.split(jax.random.PRNGKey(0), n))
    print(f"obs: state {state.obs['state'].shape}, privileged {state.obs['privileged_state'].shape}")
    n_joints = env.mj_model.nu
    assert state.obs["state"].shape[-1] == 13 + 3 * n_joints
    assert state.obs["privileged_state"].shape[-1] == 42 + 6 * n_joints
    zero = jp.zeros((n, env.action_size))
    dones, heights, rewards = [], [], []
    t0 = time.time()
    for _ in range(int(seconds / env.dt)):
        state = step(state, zero)
        dones.append(np.asarray(state.done))
        heights.append(np.asarray(state.data.qpos[:, 2]))
        rewards.append(np.asarray(state.reward))
    jax.block_until_ready(state.data.qpos)
    dones, heights = np.array(dones), np.array(heights)
    tau = np.abs(np.asarray(state.info["tau"]))
    print(f"ran {seconds:g} s in {time.time() - t0:.1f} s (incl. compile)")
    print(f"done any: {dones.any(axis=0)}")
    print(f"height start {heights[0].round(3)} end {heights[-1].round(3)}")
    print(f"max |tau| at end per robot: {tau.max(axis=1).round(3)} N m")
    print(f"mean reward per step: {np.mean(rewards):.4f}")
    terms = {k: float(np.mean(v)) for k, v in state.metrics.items() if k.startswith("reward/")}
    print("last-step weighted terms:", {k[7:]: round(v, 3) for k, v in terms.items() if abs(v) > 1e-4})
    assert np.isfinite(np.asarray(state.obs["state"])).all()


def latest_checkpoint(run_dir: Path) -> Path:
    steps = sorted(d for d in run_dir.iterdir() if d.is_dir() and d.name.isdigit())
    if not steps:
        raise FileNotFoundError(f"no checkpoint in {run_dir}")
    return steps[-1]


def train(env, args):
    from brax.training.agents.ppo import networks, train as ppo
    from mujoco_playground import wrapper
    from mujoco_playground.config import locomotion_params

    cfg = locomotion_params.brax_ppo_config("BerkeleyHumanoidJoystickFlatTerrain", "jax").to_dict()
    network = partial(networks.make_ppo_networks, **cfg.pop("network_factory"))
    cfg.update(num_envs=args.num_envs, num_timesteps=args.steps, num_evals=args.num_evals,
               episode_length=env._config.episode_length)
    if args.num_eval_envs is not None:
        cfg["num_eval_envs"] = args.num_eval_envs
    if args.smoke:  # tiny run: only checks that PPO compiles and runs on this env
        n = args.num_envs
        cfg.update(batch_size=n, num_minibatches=4, unroll_length=10,
                   num_timesteps=2 * n * 10 * 4, num_evals=2, episode_length=50,
                   num_eval_envs=args.num_eval_envs or min(16, n), num_resets_per_eval=1)
    args.out.mkdir(parents=True, exist_ok=True)
    # Saved next to the checkpoints so eval/export rebuild the same env (home key, push range).
    (args.out / "env_config.json").write_text(env._config.to_json_best_effort(indent=2))
    pc = env._config.push_config
    print(f"PhoneBot {env._variant}: {cfg['num_envs']} envs, {cfg['num_timesteps']:,} steps -> {args.out}\n"
          f"  home key '{env._config.home_key}', pushes {pc.magnitude_range} m/s every {pc.interval_range} s",
          flush=True)
    print({k: v for k, v in cfg.items() if not callable(v)}, flush=True)
    start = time.time()

    def progress(steps, metrics):
        minutes = (time.time() - start) / 60
        parts = [f"steps={steps:>11,}", f"min={minutes:6.1f}",
                 f"sps={float(metrics.get('training/sps', float('nan'))):7.0f}",
                 f"reward={float(metrics['eval/episode_reward']):8.2f}",
                 f"len={float(metrics.get('eval/avg_episode_length', float('nan'))):6.0f}"]
        for key in ("tracking_lin_vel", "tracking_ang_vel", "feet_air_time", "feet_phase", "orientation", "pose",
                    "feet_distance", "self_collision", "clock_rate"):
            value = metrics.get(f"eval/episode_reward/{key}")
            if value is not None:
                parts.append(f"{key}={float(value):8.1f}")
        print("  ".join(parts), flush=True)
        if args.mirror and "training/log_ratio_absmax" in metrics:  # see brax_ppo_mirror.py
            print("    mirror: " + "  ".join(
                f"{k}={float(metrics['training/' + k]):.3g}" for k in (
                    "mirror_logp_gap_mean", "mirror_logp_gap_min", "log_ratio_absmax",
                    "log_ratio_clip_frac", "dual_clip_frac", "policy_dist_min_std")), flush=True)
        if not np.isfinite(float(metrics["eval/episode_reward"])):
            raise SystemExit("eval reward is NaN: the policy diverged, stopping this run")

    if args.restore is not None:
        print(f"  starting from {args.restore} (policy, value, obs normalizer; fresh optimizer)", flush=True)
    if args.mirror:  # paper Sec. IV-C, see brax_ppo_mirror.py and phonebot_mirror.py
        import brax_ppo_mirror as ppo
        import phonebot_mirror
        obs_fn, action_fn = (phonebot_mirror.reduced_mirror() if env.mj_model.nu == 8 else
                             (phonebot_mirror.mirror_obs, phonebot_mirror.mirror_action))
        cfg.update(mirror_obs_fn=obs_fn, mirror_action_fn=action_fn)
        (args.out / "MIRROR").write_text("trained with sagittal mirror augmentation, behaviour "
                                         f"log-prob '{ppo.MIRROR_BEHAVIOUR}' (brax_ppo_mirror.py)\n")
        print("  sagittal mirroring ON: each SGD batch = real + mirrored samples", flush=True)
    ppo.train(environment=env, network_factory=network, wrap_env_fn=wrapper.wrap_for_brax_training,
              progress_fn=progress, seed=args.seed, save_checkpoint_path=str(args.out.resolve()),
              restore_checkpoint_path=None if args.restore is None else str(args.restore.resolve()), **cfg)
    print(f"Done in {(time.time() - start) / 60:.1f} min.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["check", "train"])
    parser.add_argument("--variant", choices=VARIANTS, default="xl430-13",
                        help="13-axis baseline or fixed-joint 8-axis model with the selected servos")
    parser.add_argument("--num-envs", type=int, nargs="+", default=None)
    parser.add_argument("--steps", type=int, default=100_000_000,
                        help="v0 plateaued after ~60M; v1's bigger pushes may need longer")
    parser.add_argument("--num-evals", type=int, default=3,
                        help="each eval takes ~5 min (128 envs x 1000 steps); v0's 16 evals were "
                             "~84 of its 92 minutes, the training itself ~8. Judge runs afterwards "
                             "with eval_berkeley_ref.py instead.")
    parser.add_argument("--num-eval-envs", type=int, help="reduce concurrent eval episodes on a slower machine")
    parser.add_argument("--push-max", type=float, default=None,
                        help="upper end of the push range in m/s (default from the env config, 1.0)")
    parser.add_argument("--curriculum", type=float, nargs="+", default=None, metavar="PUSH_MAX",
                        help="train in stages with these push maxima, e.g. 0.4 0.7 1.0; --steps is split "
                             "evenly and each stage starts from the previous stage's last checkpoint")
    parser.add_argument("--restore", type=Path, default=None, help="checkpoint to start from")
    parser.add_argument("--mirror", action="store_true",
                        help="sagittal mirror augmentation (paper Sec. IV-C); test first with test_mirror.py")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--sole-trim", type=float, default=None, metavar="M",
                        help="v5: metres cut off the inner sole edge (default config: 0.0075); "
                             "min_feet_lateral follows as 0.065 - 2 * M")
    parser.add_argument("--min-feet-lateral", type=float, default=None, metavar="M",
                        help="v5b: override the feet_distance floor (applied after --sole-trim)")
    parser.add_argument("--no-clock", action="store_true", help="fixed gait clock with only joint actions")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke", action="store_true", help="train mode only: a 1-minute pipeline test")
    args = parser.parse_args()
    def make_env(push_max):
        config = config_for_variant(args.variant)
        if args.sole_trim is not None:
            config.sole_trim = args.sole_trim
            config.reward_config.min_feet_lateral = 0.065 - 2 * args.sole_trim
        if args.min_feet_lateral is not None:
            config.reward_config.min_feet_lateral = args.min_feet_lateral
        if args.no_clock:
            config.clock_control.enable = False
        if push_max is not None:
            config.push_config.magnitude_range = [config.push_config.magnitude_range[0], push_max]
        return PhoneBotWalk(config)

    if args.mode == "check":
        check(make_env(args.push_max))
        return
    if args.out is None:
        parser.error("train needs --out")
    args.num_envs = (args.num_envs or [64 if args.smoke else 2048])[0]
    if not args.curriculum:
        train(make_env(args.push_max), args)
        return
    # Push curriculum: one PPO run per stage, each restarting from the last checkpoint.
    run_dir, total = args.out, args.steps
    for i, push_max in enumerate(args.curriculum, start=1):
        args.out = run_dir / f"stage{i}-push{push_max:g}"
        args.steps = total // len(args.curriculum)
        print(f"\n=== stage {i}/{len(args.curriculum)}: pushes up to {push_max:g} m/s ===", flush=True)
        train(make_env(push_max), args)
        args.restore = latest_checkpoint(args.out)
    print(f"Curriculum done. Final checkpoint: {args.restore}", flush=True)


if __name__ == "__main__":
    main()
