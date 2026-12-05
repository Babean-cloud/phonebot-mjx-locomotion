"""Export a PhoneBot walking checkpoint for the Windows live window, and check the port.

  JAX_PLATFORMS=cpu python -B export_walk_policy.py <checkpoint dir> policies/walk-v0.npz

Three checks before the .npz is kept:
  1. NumPy actor == Brax inference (33 observations).
  2. phonebot_walk_numpy.WalkSim == PhoneBotWalk (nominal config): observation and
     one control step from the same state, 20 states along a policy rollout.
  3. Closed loop in plain MuJoCo (CPU): a few fixed commands for 10 s each.
Runs on CPU on purpose, so it does not compete with a training run for the GPU.
"""

import argparse
import json
from pathlib import Path
import sys

from brax.training.acme import running_statistics
from brax.training.agents.ppo import checkpoint, networks
import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phonebot_walk_numpy as port
from phonebot_walk_env import PhoneBotWalk, config_for_checkpoint


def nominal_config(c):
    """The run's config with randomization switched to the NumPy port's nominal values."""
    c = c.copy_and_resolve_references()
    c.randomize.enable = False
    c.noise_config.level = 0.0
    c.xl430.offset = 0.0
    c.xl430.backlash = [port.BACKLASH, port.BACKLASH]
    c.gait_frequency = [port.GAIT_FREQUENCY, port.GAIT_FREQUENCY]
    c.push_config.enable = False
    return c


def export(ckpt, out, run_config):
    config = json.loads((ckpt / "ppo_network_config.json").read_text())
    kw = config["network_factory_kwargs"]
    n_act = config["action_size"]  # 13 joints, + 1 clock entry for v4 runs
    assert n_act == PhoneBotWalk(run_config).action_size, n_act
    assert n_act in (13, 14) and config["observation_size"]["state"]["shape"] == [52], config
    assert kw["activation"] == "silu" and kw["distribution_type"] == "tanh_normal" and kw["policy_obs_key"] == "state"
    assert kw["mean_clip_scale"] is None and not kw["state_dependent_std"], kw

    params = checkpoint.load(str(ckpt))
    norm, weights = params[0], params[1]["params"]
    hidden = sorted((k for k in weights if k.startswith("hidden_")), key=lambda k: int(k.split("_")[1]))
    arrays = {"mean": np.asarray(norm.mean["state"]), "std": np.asarray(norm.std["state"]),
              "layer_count": len(hidden), "action_size": n_act, "home_key": np.array(run_config.home_key)}
    if n_act == 14:
        arrays["clock_max_rate"] = np.float32(run_config.clock_control.max_rate)
    if run_config.get("sole_trim", 0.0) > 0:  # v5
        arrays["sole_trim"] = np.float32(run_config.sole_trim)
    for i, k in enumerate(hidden):
        arrays[f"kernel_{i}"] = np.asarray(weights[k]["kernel"])
        arrays[f"bias_{i}"] = np.asarray(weights[k]["bias"])
    with out.open("xb") as f:
        np.savez_compressed(f, **arrays)

    net = networks.make_ppo_networks(
        {"state": (52,), "privileged_state": (120,)}, n_act,
        preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=tuple(kw["policy_hidden_layer_sizes"]),
        value_hidden_layer_sizes=tuple(kw["value_hidden_layer_sizes"]),
        policy_obs_key="state", value_obs_key="privileged_state")
    infer = jax.jit(networks.make_inference_fn(net)(params, deterministic=True))
    rng = np.random.default_rng(0)
    obs = np.vstack([arrays["mean"], arrays["mean"] + rng.normal(size=(32, 52)).astype(np.float32) * arrays["std"]])
    expected, _ = infer({"state": jp.asarray(obs), "privileged_state": jp.zeros((33, 120))}, jax.random.PRNGKey(0))
    policy = port.WalkPolicy(out)
    actual = np.stack([policy(o) for o in obs])
    err = np.abs(actual - np.asarray(expected)).max()
    print(f"[1] NumPy actor vs Brax: max |da| = {err:.2e}")
    assert err < 1e-4
    return policy


def check_port(policy, run_config):
    env = PhoneBotWalk(nominal_config(run_config))
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    state = reset(jax.random.PRNGKey(3))
    state = state.replace(info={**state.info, "command": jp.array([0.3, 0.0, 0.0])})
    state = step(state, jp.zeros(env.action_size))  # let the observation pick up the command
    sim = port.WalkSim(mujoco.MjModel.from_xml_path(str(port.WALK_MODEL)), home_key=run_config.home_key,
                       sole_trim=float(run_config.get("sole_trim", 0.0)))
    sim.clock_max = policy.clock_max_rate
    obs_err, q_err = [], []
    for t in range(60):
        # Copy the whole JAX state into the NumPy sim. No mj_forward: after a step,
        # sensordata / site_xmat / qacc belong to the state before the last
        # integration (2 ms old), in MJX and in C MuJoCo alike. Recomputing them
        # here would compare two different moments.
        sim.data = mjx.get_data(env.mj_model, state.data)
        sim.command = np.asarray(state.info["command"])
        sim.phase = np.asarray(state.info["phase"])
        sim.tau = np.asarray(state.info["tau"])
        sim.last_act = np.asarray(state.info["last_act"])
        sim.fell = False
        o = sim.observation()
        action = policy(o)
        if t % 3 == 0:  # 20 samples
            diff = np.abs(o - np.asarray(state.obs["state"]))
            obs_err.append(diff.max())
            if diff.max() > 1e-3:
                print(f"    t={t}: obs dims off by >1e-3: {np.flatnonzero(diff > 1e-3).tolist()}")
        state = step(state, jp.asarray(action))
        sim.step(action)
        if t % 3 == 0:
            q_err.append(np.abs(sim.data.qpos - np.asarray(state.data.qpos)).max())
    print(f"[2] obs vs JAX env: max {max(obs_err):.2e};  qpos after one control step: "
          f"median {np.median(q_err):.2e}, max {max(q_err):.2e}  (MJX vs C solver, small differences expected)")
    assert max(obs_err) < 1e-3, obs_err
    assert max(q_err) < 1e-2, q_err


def check_closed_loop(policy):
    print("[3] closed loop, plain MuJoCo, 10 s each (vx, vy, wz measured after 1 s):")
    ok = True
    for cmd in ([0.3, 0, 0], [0, 0, 0], [0.5, 0, 0], [-0.3, 0, 0], [0, 0.3, 0], [0, 0, 0.8]):
        fell, t, v = port.rollout(policy, cmd)
        if fell:
            print(f"    cmd {cmd}: FELL at {t:.1f} s")
            ok = False
        else:
            print(f"    cmd {cmd}: stayed up, measured {np.round(v, 2)}")
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.suffix != ".npz" or args.output.exists():
        parser.error("output must be a new .npz path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run_config = config_for_checkpoint(args.checkpoint)
    print(f"Run config: home key '{run_config.home_key}'")
    try:
        policy = export(args.checkpoint, args.output, run_config)
        check_port(policy, run_config)
        ok = check_closed_loop(policy)
    except BaseException:
        args.output.unlink(missing_ok=True)
        raise
    print(f"Exported: {args.output}" + ("" if ok else "  (some closed-loop commands fell; see above)"))


if __name__ == "__main__":
    main()
