"""Sagittal (left-right) mirroring for PhoneBot, paper Sec. IV-C.

IMU frame: +x forward, +y left, +z up. Mirroring flips y.
  polar vectors (gravity, linear velocity)  diag( 1, -1,  1)
  axial vectors (angular rates)             diag(-1,  1, -1)
  command (vx, vy, wz)                      diag( 1, -1, -1)
  joints: swap J01-J06 <-> J07-J12, keep J13, then negate all 13.
  gait phase: swap right/left.
  clock action (v4, 14th action entry): kept, the gait speed has no side.

The joint signs were found, not assumed (11-26, `test_mirror.py` kinematic test):
our MJCF joint axes differ from the paper's "+z everywhere", but each left/right
pair is mirrored consistently, so all 13 signs still come out -1.

Actor obs layout (phonebot_walk_env.py, 52 dims):
  gyro 3 | gravity 3 | command 3 | q-home 13 | qd 13 | last action 13 | cos(phR, phL) | sin(phR, phL)
"""

import numpy as np

JOINT_PERM = np.array(list(range(6, 12)) + list(range(0, 6)) + [12])  # J01..J06 <-> J07..J12
JOINT_SIGN = -np.ones(13)


def _obs_perm_sign(joint_perm=JOINT_PERM, joint_sign=JOINT_SIGN):
    perm, sign = [], []

    def block(p, s, offset):
        perm.extend(offset + np.asarray(p))
        sign.extend(s)

    block([0, 1, 2], [-1, 1, -1], 0)          # gyro (axial)
    block([0, 1, 2], [1, -1, 1], 3)           # gravity (polar)
    block([0, 1, 2], [1, -1, -1], 6)          # command
    n = len(joint_perm)
    for offset in (9, 9 + n, 9 + 2 * n):     # q - home, qd, last action
        block(joint_perm, joint_sign, offset)
    block([1, 0], [1, 1], 9 + 3 * n)         # cos phase: swap R/L
    block([1, 0], [1, 1], 11 + 3 * n)        # sin phase: swap R/L
    return np.asarray(perm), np.asarray(sign, float)


OBS_PERM, OBS_SIGN = _obs_perm_sign()
assert sorted(OBS_PERM) == list(range(52))


def mirror_obs(obs):
    """Works for numpy or jax arrays with the 52 obs dims last."""
    return obs[..., OBS_PERM] * OBS_SIGN


def mirror_joints(v):
    """Joint-space vectors (actions, q - home, raw pre-tanh actions); last dim 13."""
    return v[..., JOINT_PERM] * JOINT_SIGN


def mirror_action(v):
    """Policy actions (or raw pre-tanh actions): 13 joints, optionally + 1 clock entry (v4)."""
    if v.shape[-1] == 13:
        return mirror_joints(v)
    assert v.shape[-1] == 14, v.shape
    return np.concatenate([mirror_joints(v[..., :13]), v[..., 13:]], axis=-1) if isinstance(v, np.ndarray)         else _jnp().concatenate([mirror_joints(v[..., :13]), v[..., 13:]], axis=-1)


def reduced_mirror():
    """Mirror actions and actor observations for J02-J05 / J08-J11."""
    perm = np.array([4, 5, 6, 7, 0, 1, 2, 3])
    obs_perm, obs_sign = _obs_perm_sign(perm, -np.ones(8))

    def mirror_reduced_obs(obs):
        return obs[..., obs_perm] * obs_sign

    def mirror_reduced_action(action):
        assert action.shape[-1] in (8, 9), action.shape
        if action.shape[-1] == 8:
            return -action[..., perm]
        concatenate = np.concatenate if isinstance(action, np.ndarray) else _jnp().concatenate
        return concatenate([-action[..., perm], action[..., 8:]], axis=-1)

    return mirror_reduced_obs, mirror_reduced_action


def _jnp():
    import jax.numpy as jnp
    return jnp


# Both maps are involutions: applying twice gives the identity.
assert np.allclose(mirror_obs(mirror_obs(np.arange(52.0))), np.arange(52.0))
assert np.allclose(mirror_joints(mirror_joints(np.arange(13.0))), np.arange(13.0))
assert np.allclose(mirror_action(mirror_action(np.arange(14.0))), np.arange(14.0))
