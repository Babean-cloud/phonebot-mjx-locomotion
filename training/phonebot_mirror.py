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


def _obs_perm_sign():
    perm, sign = [], []

    def block(p, s, offset):
        perm.extend(offset + np.asarray(p))
        sign.extend(s)

    block([0, 1, 2], [-1, 1, -1], 0)          # gyro (axial)
    block([0, 1, 2], [1, -1, 1], 3)           # gravity (polar)
    block([0, 1, 2], [1, -1, -1], 6)          # command
    for offset in (9, 22, 35):                # q - home, qd, last action
        block(JOINT_PERM, JOINT_SIGN, offset)
    block([1, 0], [1, 1], 48)                 # cos phase: swap R/L
    block([1, 0], [1, 1], 50)                 # sin phase: swap R/L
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


def _jnp():
    import jax.numpy as jnp
    return jnp


# Both maps are involutions: applying twice gives the identity.
assert np.allclose(mirror_obs(mirror_obs(np.arange(52.0))), np.arange(52.0))
assert np.allclose(mirror_joints(mirror_joints(np.arange(13.0))), np.arange(13.0))
assert np.allclose(mirror_action(mirror_action(np.arange(14.0))), np.arange(14.0))
