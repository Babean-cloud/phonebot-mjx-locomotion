"""Check the mirror maps in phonebot_mirror.py against the simulator.

  JAX_PLATFORMS=cpu python -B training/test_mirror.py

1. Kinematic: a random joint configuration and its mirror (joint map applied)
   give geometry that is the reflection x -> -x of the original (world +y is forward).
2. Dynamic: start the env from a random state S and from its reflection S', step both
   with random actions a_t and mirror(a_t), and compare obs(S'_t) with mirror(obs(S_t)).
   Noise, actuator randomization, offsets, backlash and pushes are off so the two
   rollouts are deterministic. The same check with a deliberately wrong map
   (joint signs +1) shows how large a real sign error would look.
The CAD is not perfectly left-right symmetric (~1 mm), so errors are small, not zero.
"""

import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx
import numpy as np

import phonebot_mirror as M
from phonebot_walk_env import PhoneBotWalk, default_config

BLOCKS = {"gyro": slice(0, 3), "gravity": slice(3, 6), "command": slice(6, 9), "q": slice(9, 22),
          "qd": slice(22, 35), "last_act": slice(35, 48), "phase": slice(48, 52)}


def kinematic(env, rng):
    m = env.mj_model
    d = mujoco.MjData(m)
    qadr = np.asarray(env._qadr)
    home = np.asarray(env._init_q)

    def geoms(q):
        d.qpos[:] = home
        d.qpos[0:3], d.qpos[3:7] = [0, 0, 0.3], [1, 0, 0, 0]
        d.qpos[qadr] = q
        mujoco.mj_kinematics(m, d)
        return {m.geom(g).name: d.geom_xpos[g].copy() for g in range(1, m.ngeom)}

    def partner(n):
        return n.replace("left", "#").replace("right", "left").replace("#", "right")

    worst = 0.0
    for _ in range(20):
        q = home[qadr] + rng.uniform(-0.6, 0.6, 13)
        a, b = geoms(q), geoms(M.mirror_joints(q))
        worst = max(worst, max(np.abs(b[partner(n)] - a[n] * [-1, 1, 1]).max() for n in a))
    hm = M.mirror_joints(home[qadr])
    print(f"[kinematic] worst geom mismatch over 20 random poses: {1000 * worst:.2f} mm")
    print(f"[kinematic] home pose mirror error: {np.abs(hm - home[qadr]).max():.1e} rad")
    return worst


def mirror_state(env, state, joints):
    """Reflect the physical state through the sagittal plane (world x -> -x)."""
    qpos, qvel = state.data.qpos, state.data.qvel
    qadr, dadr = env._qadr, env._dadr
    w, x, y, z = qpos[3:7]
    qpos_m = qpos.at[0].multiply(-1).at[3:7].set(jp.array([w, x, -y, -z]))
    qpos_m = qpos_m.at[qadr].set(joints(qpos[qadr]))
    qvel_m = qvel.at[0].multiply(-1)                                  # world linear velocity
    qvel_m = qvel_m.at[3:6].set(qvel[3:6] * jp.array([1.0, -1, -1]))  # body-frame angular velocity
    qvel_m = qvel_m.at[dadr].set(joints(qvel[dadr]))
    data = mjx.forward(env.mjx_model, state.data.replace(qpos=qpos_m, qvel=qvel_m))
    info = dict(state.info)
    c = info["command"]
    info["command"] = jp.array([c[0], -c[1], -c[2]])
    info["phase"] = info["phase"][::-1]
    info["last_act"] = joints(info["last_act"])
    return state.replace(data=data, info=info)


def dynamic(env, joints, label, seed=1, steps=25):
    key = jax.random.PRNGKey(seed)
    k_reset, k_q, k_v, k_cmd, k_act = jax.random.split(key, 5)
    s = env.reset(k_reset)
    qpos = s.data.qpos.at[0:2].set(0.0)  # at the origin, facing +y, so the plane is x = 0
    qpos = qpos.at[3:7].set(env._init_q[3:7])
    qpos = qpos.at[env._qadr].add(jax.random.uniform(k_q, (13,), minval=-0.1, maxval=0.1))
    qvel = jp.zeros_like(s.data.qvel).at[0:6].set(jax.random.uniform(k_v, (6,), minval=-0.2, maxval=0.2))
    data = mjx.forward(env.mjx_model, s.data.replace(qpos=qpos, qvel=qvel))
    info = dict(s.info)
    info["command"] = jp.array([0.3, 0.2, 0.5])
    info["phase"] = jp.array([0.4, 0.4 + jp.pi])
    s = s.replace(data=data, info=info)
    sm = mirror_state(env, s, joints)

    step = jax.jit(env.step)
    actions = 0.5 * jax.random.normal(k_act, (steps, env.action_size))  # 14 with the v4 clock
    report = {}
    for t in range(steps):
        a_m = jp.concatenate([joints(actions[t][:13]), actions[t][13:]])  # clock entry kept
        s, sm = step(s, actions[t]), step(sm, a_m)
        if t + 1 in (1, 5, steps):
            want = M.mirror_obs(s.obs["state"]) if joints is M.mirror_joints else \
                _wrong_obs(s.obs["state"])
            diff = np.abs(np.asarray(sm.obs["state"] - want))
            report[t + 1] = {k: float(diff[v].max()) for k, v in BLOCKS.items()}
    print(f"[dynamic, {label}] max |obs(mirrored run) - mirror(obs(run))| per block:")
    for t, r in report.items():
        print(f"   step {t:2d}: " + "  ".join(f"{k} {v:.3f}" for k, v in r.items()))
    return report


def _wrong_joints(v):
    return v[..., M.JOINT_PERM]  # swap legs but forget the sign flip


def _wrong_obs(obs):
    out = M.mirror_obs(obs)
    for start in (9, 22, 35):
        out = out.at[..., start:start + 13].multiply(-1)  # undo the joint signs
    return out


def main():
    config = default_config()
    config.noise_config.level = 0.0
    config.randomize.enable = False
    config.xl430.offset = 0.0
    config.xl430.backlash = [0.0, 0.0]
    config.push_config.enable = False
    env = PhoneBotWalk(config)
    kin = kinematic(env, np.random.default_rng(0))
    good = dynamic(env, M.mirror_joints, "map in phonebot_mirror.py")
    bad = dynamic(env, _wrong_joints, "wrong map: joint signs +1")
    ok = kin < 2e-3 and max(good[5].values()) < 0.1
    print("PASS" if ok else "FAIL", "- good map at step 5:", round(max(good[5].values()), 3),
          "| wrong map at step 5:", round(max(bad[5].values()), 3))


if __name__ == "__main__":
    main()
