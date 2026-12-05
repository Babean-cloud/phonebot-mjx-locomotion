"""Stance-side push 0.5: does the first leg contact come BEFORE the torso starts tipping (cause) or after (effect)?"""
import sys
from pathlib import Path
import numpy as np
import mujoco

T = Path(r"E:\UserFiles\Desktop\PhoneBot\training")
sys.path.insert(0, str(T))
import eval_push_phase as E
from measure_leg_clearance import clearance, leg_geoms
from phonebot_walk_numpy import CTRL_DT, WALK_MODEL, WalkPolicy, WalkSim

TILT = np.deg2rad(20)
for name in sys.argv[1:]:
    m = mujoco.MjModel.from_xml_path(str(WALK_MODEL))
    left, right = leg_geoms(m)
    sim = WalkSim(m, WalkPolicy(T / "policies" / name))
    torso = 1
    orig = sim.step
    print(f"\n### {name}: times after the push (s): first leg contact, torso tilt > 20 deg")
    for cond in ("stance@touchdown", "stance@mid"):
        rng = np.random.default_rng(0)
        rows = {True: [], False: []}
        for i in range(24):
            st = {"k": None, "contact": None, "tilt": None}
            def step(action=None, kick=(0.0, 0.0)):
                if kick != (0.0, 0.0):
                    st["k"] = 0
                orig(action, kick)
                if st["k"] is None or st["k"] > int(1.5 / CTRL_DT):
                    return
                st["k"] += 1
                t = st["k"] * CTRL_DT
                if st["contact"] is None and clearance(m, sim.data, left, right)[0] < 0:
                    st["contact"] = t
                if st["tilt"] is None and np.arccos(np.clip(sim.data.xmat[torso][8], -1, 1)) > TILT:
                    st["tilt"] = t
            sim.step = step
            found, fell, _ = E.trial(sim, rng, cond, i % 2, 0.5, [0.3, 0, 0], False)
            sim.step = orig
            if found:
                rows[fell].append((st["contact"], st["tilt"]))
        for fell in (True, False):
            r = rows[fell]
            if not r:
                continue
            both = [(c, t) for c, t in r if c is not None and t is not None]
            before = sum(c < t for c, t in both)
            lead = np.median([t - c for c, t in both]) if both else np.nan
            nc = sum(c is not None for c, _ in r)
            nt = sum(t is not None for _, t in r)
            print(f"  {cond:17s} {'fell ' if fell else 'stood'} n={len(r):2d}  contact {nc:2d}  tilt>20 {nt:2d}  "
                  f"contact first {before}/{len(both)}  median lead {lead:+.2f} s  "
                  f"median contact t {np.median([c for c, _ in r if c is not None]) if nc else np.nan:.2f}", flush=True)
