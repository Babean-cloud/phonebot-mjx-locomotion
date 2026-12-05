"""LIPM check: at the moment of a stance-side push, how far is the stance foot's OUTER sole edge
from the CoM along the push direction (e)? Zero-step capture needs e >= tau * v_push (+ pre-push
CoM velocity * tau). Compare stood vs fell and across policies."""
import sys
from pathlib import Path
import numpy as np
import mujoco

T = Path(r"E:\UserFiles\Desktop\PhoneBot\training")
sys.path.insert(0, str(T))
import eval_push_phase as E
from phonebot_walk_numpy import WALK_MODEL, WalkPolicy, WalkSim

G, MAG = 9.81, 0.5
for name in sys.argv[1:]:
    m = mujoco.MjModel.from_xml_path(str(WALK_MODEL))
    sim = WalkSim(m, WalkPolicy(T / "policies" / name))
    sole = [m.geom("right_sole_col").id, m.geom("left_sole_col").id]
    orig = sim.step
    print(f"\n### {name}")
    for cond in ("stance@touchdown", "stance@mid"):
        rng = np.random.default_rng(0)
        out = {True: [], False: []}
        for i in range(48):
            side = i % 2
            st = {}
            def step(action=None, kick=(0.0, 0.0)):
                if kick != (0.0, 0.0) and not st:
                    u = np.array(kick) / np.linalg.norm(kick)
                    g = sole[side]
                    R = sim.data.geom_xmat[g].reshape(3, 3)
                    # outer edge along u: centre + half extents projected on u
                    half = m.geom_size[g]
                    reach = sum(abs(u @ R[:2, k]) * half[k] for k in range(2))
                    mujoco.mj_subtreeVel(m, sim.data)
                    com = sim.data.subtree_com[1]
                    st["e"] = u @ (sim.data.geom_xpos[g][:2] - com[:2]) + reach
                    st["h"] = com[2] - sim.data.geom_xpos[g][2]
                    st["v0"] = u @ sim.data.subtree_linvel[1][:2]  # CoM velocity before the kick
                orig(action, kick)
            sim.step = step
            found, fell, _ = E.trial(sim, rng, cond, side, MAG, [0.3, 0, 0], False)
            sim.step = orig
            if found and st:
                tau = np.sqrt(st["h"] / G)
                out[fell].append((1000 * st["e"], 1000 * tau * (MAG + st["v0"]), 1000 * st["h"]))
        for fell in (False, True):
            a = np.array(out[fell])
            if len(a):
                print(f"  {cond:17s} {'fell ' if fell else 'stood'} n={len(a):2d}  e (CoM->outer edge) median {np.median(a[:, 0]):5.1f} mm"
                      f"  needed tau*(v+v0) {np.median(a[:, 1]):5.1f} mm  margin<0 in {np.mean(a[:, 0] < a[:, 1]):4.0%}"
                      f"  CoM height {np.median(a[:, 2]):.0f} mm", flush=True)
