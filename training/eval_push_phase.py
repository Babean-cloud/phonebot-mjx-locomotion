"""Push test locked to the gait: which push direction / gait moment knocks the policy over?

  python -B training/eval_push_phase.py policies/walk-v2-mirror-102M.npz [more .npz] [--mags 0.4 0.5 0.6]

Random-direction push tests (eval_berkeley_ref.py) mix easy and hard cases. Hand tests
on v2 (11-27) found the hard one: a sideways push toward the foot that has just landed.
The free foot cannot cross over (leg collisions) and the gait clock says "wait", so the
robot shuffles the other foot into the stance foot and falls. A push toward the foot
that is in the air is easy: it just reaches out.

Conditions, each done for the left and the right side (robot frame, +-15 deg jitter):
  stance@touchdown  push toward a foot right as it touches down
  stance@mid        push toward the stance foot while the other foot is mid-swing
  swing@mid         push toward a foot while it is mid-swing
  forward/backward  push along the heading right after a touchdown
A trial: walk at --cmd for 2-2.7 s, wait for the event, kick the base, count a fall
within 3 s. Plain MuJoCo on CPU (phonebot_walk_numpy.py) with the training's per-joint
servo randomization per trial (--nominal to switch it off), so it runs next to training.
"""

import argparse
from pathlib import Path
import sys

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phonebot_walk_numpy import CTRL_DT, WALK_MODEL, XL430, WalkPolicy, WalkSim

CONDITIONS = ("stance@touchdown", "stance@mid", "swing@mid", "forward", "backward")
MID_SWING = 0.12  # s in the air ~ middle of the 0.33 s swing at 1.5 Hz
RANDOMIZE = dict(kp=(0.7, 1.3), tau=(0.75, 1.1), breakpoints=(0.9, 1.1), rho=(0.5, 1.5))  # env config


def randomized_servo(rng, n):
    f = {k: rng.uniform(lo, hi, n) for k, (lo, hi) in RANDOMIZE.items()}
    p = dict(XL430)
    p.update(kp=XL430["kp"] * f["kp"], kd=XL430["kd"] * f["kp"], kd_min=XL430["kd_min"] * f["breakpoints"],
             rho=XL430["rho"] * f["rho"], tau_max=XL430["tau_max"] * f["tau"],
             tau_residual=XL430["tau_residual"] * f["tau"], v_taper=XL430["v_taper"] * f["breakpoints"],
             v_max=XL430["v_max"] * f["breakpoints"])
    return p


def trial(sim, rng, condition, side, mag, cmd, nominal):
    """side 0 = right, 1 = left. Returns (event found, fell, seconds from push to fall)."""
    sim.reset()
    sim.xl430 = dict(XL430) if nominal else randomized_servo(rng, len(sim.qadr))
    sim.command = np.asarray(cmd, float)
    warmup = int(round(rng.uniform(2.0, 2.7) / CTRL_DT))
    air = np.zeros(2)  # seconds each foot has been off the floor
    last = sim.contact()
    for t in range(warmup + int(round(2.0 / CTRL_DT))):
        sim.step()
        if sim.fell:
            return False, False, None  # fell before the push: not this test's business
        c = sim.contact()
        touchdown = c & ~last & (air > 0.1)
        air = np.where(c, 0.0, air + CTRL_DT)
        last = c
        if t < warmup:
            continue
        other = 1 - side
        if condition == "stance@touchdown":
            hit = touchdown[side]
        elif condition == "stance@mid":
            hit = c[side] and MID_SWING <= air[other] < MID_SWING + CTRL_DT
        elif condition == "swing@mid":
            hit = MID_SWING <= air[side] < MID_SWING + CTRL_DT
        else:
            hit = touchdown.any()
        if hit:
            break
    else:
        return False, False, None  # event never happened (e.g. not stepping)
    fwd, left = sim.heading()
    direction = {"forward": fwd, "backward": -fwd}.get(condition, left if side == 1 else -left)
    jitter = np.deg2rad(rng.uniform(-15, 15))
    c_, s_ = np.cos(jitter), np.sin(jitter)
    direction = np.array([c_ * direction[0] - s_ * direction[1], s_ * direction[0] + c_ * direction[1]])
    sim.step(kick=tuple(mag * direction))
    for k in range(int(round(3.0 / CTRL_DT))):
        if sim.fell:
            return True, True, (k + 1) * CTRL_DT
        sim.step()
    return True, sim.fell, None


def run(path, mags, trials, cmd, nominal, seed):
    sim = WalkSim(mujoco.MjModel.from_xml_path(str(WALK_MODEL)), WalkPolicy(path))
    print(f"\n### {path.name}  (cmd {cmd}, {trials} trials per cell, half left / half right, "
          f"{'nominal' if nominal else 'randomized'} servos)")
    print("fall rate within 3 s of the push; (right falls / left falls); '!' = some trials had no event")
    print(f"{'condition':18s}" + "".join(f"{f'push {m:g}':>18s}" for m in mags))
    for condition in CONDITIONS:
        row = f"{condition:18s}"
        for mag in mags:
            rng = np.random.default_rng(seed)
            falls, n, missing = np.zeros(2, int), np.zeros(2, int), 0
            for i in range(trials):
                side = i % 2
                found, fell, _ = trial(sim, rng, condition, side, mag, cmd, nominal)
                if not found:
                    missing += 1
                    continue
                n[side] += 1
                falls[side] += fell
            rate = 100 * falls.sum() / max(n.sum(), 1)
            row += f"{rate:7.0f}% ({falls[0]:>2d}/{falls[1]:<2d}){'!' if missing else ' '}"
        print(row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policies", type=Path, nargs="+")
    parser.add_argument("--mags", type=float, nargs="+", default=[0.4, 0.5, 0.6])
    parser.add_argument("--trials", type=int, default=32)
    parser.add_argument("--cmd", type=float, nargs=3, default=[0.3, 0.0, 0.0])
    parser.add_argument("--nominal", action="store_true", help="no servo randomization")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    for p in args.policies:
        run(p, args.mags, args.trials, args.cmd, args.nominal, args.seed)
