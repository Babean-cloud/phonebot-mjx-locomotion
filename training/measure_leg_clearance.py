"""How close do the two legs get? Left-vs-right collision boxes along policy rollouts.

  python -B training/measure_leg_clearance.py policies/walk-v1-103M.npz policies/walk-v1-mirror3-102M.npz

The walk model only has sole-floor contacts, so the legs pass through each other in
simulation without any force. This measures, per control step, the signed distance
between every left-leg and every right-leg collision box (mj_geomDistance; < 0 means
the boxes overlap, i.e. on the real robot the legs would hit). Plain MuJoCo on CPU,
nominal servo model (phonebot_walk_numpy.py), so it can run next to a training job.
"""

import argparse
from pathlib import Path
import sys

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phonebot_walk_numpy import CTRL_DT, WALK_MODEL, WalkPolicy, WalkSim

if int(mujoco.__version__.split(".")[0]) < 4:  # 11-28: WSL MuJoCo 3.6 gave false 0.0 mm distances
    print(f"WARNING: MuJoCo {mujoco.__version__}; mj_geomDistance gave false zeros on 3.6 - "
          "run this in the Windows robot-sim env (MuJoCo 4.0)", flush=True)

SCENARIOS = [  # (label, command, push size in m/s every 3 s or 0)
    ("forward 0.3", (0.3, 0, 0), 0.0),
    ("stand", (0, 0, 0), 0.0),
    ("left 0.3", (0, 0.3, 0), 0.0),
    ("right 0.3", (0, -0.3, 0), 0.0),
    ("turn 0.8", (0, 0, 0.8), 0.0),
    ("forward 0.3 + push 0.4", (0.3, 0, 0), 0.4),
    ("forward 0.3 + push 0.6", (0.3, 0, 0), 0.6),
]


def leg_geoms(m):
    names = [m.geom(i).name for i in range(m.ngeom)]
    left = [i for i, n in enumerate(names) if n.startswith("left_") and n.endswith("_col")]
    right = [i for i, n in enumerate(names) if n.startswith("right_") and n.endswith("_col")]
    return left, right


def clearance(m, d, left, right):
    """Smallest signed distance over all left/right box pairs, and the pair."""
    best, pair = np.inf, None
    fromto = np.zeros(6)
    for a in left:
        for b in right:
            dist = mujoco.mj_geomDistance(m, d, a, b, 0.05, fromto)
            if dist < best:
                best, pair = dist, (a, b)
    return best, pair


def run(policy_path, seconds=10.0, seeds=4):
    m = mujoco.MjModel.from_xml_path(str(WALK_MODEL))
    left, right = leg_geoms(m)
    policy = WalkPolicy(policy_path)
    sim = WalkSim(m, policy)
    print(f"\n### {policy_path.name}")
    home, _ = clearance(m, sim.data, left, right)
    print(f"home pose clearance: {1000 * home:.1f} mm")
    print(f"{'scenario':26s} {'fell':>5s} {'overlap steps':>14s} {'min mm':>7s}  closest pair")
    for label, cmd, push in SCENARIOS:
        n_runs = seeds if push > 0 else 1
        overlap, steps, worst, worst_pair, falls = 0, 0, np.inf, None, 0
        for s in range(n_runs):
            rng = np.random.default_rng(s)
            sim.reset()
            sim.command = np.asarray(cmd, float)
            every = int(round(3.0 / CTRL_DT))
            for t in range(int(round(seconds / CTRL_DT))):
                kick = (0.0, 0.0)
                if push > 0 and t > 0 and t % every == 0:
                    angle = rng.uniform(0, 2 * np.pi)
                    kick = (push * np.cos(angle), push * np.sin(angle))
                sim.step(kick=kick)
                if sim.fell:
                    falls += 1
                    break
                dist, pair = clearance(m, sim.data, left, right)
                steps += 1
                overlap += dist < 0
                if dist < worst:
                    worst, worst_pair = dist, pair
        names = "-" if worst_pair is None else \
            f"{m.geom(worst_pair[0]).name[5:-4]} / {m.geom(worst_pair[1]).name[6:-4]}"
        print(f"{label:26s} {falls:>2d}/{n_runs:<2d} {100 * overlap / max(steps, 1):12.1f} % "
              f"{1000 * worst:7.1f}  {names}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policies", type=Path, nargs="+")
    args = parser.parse_args()
    for p in args.policies:
        run(p)
