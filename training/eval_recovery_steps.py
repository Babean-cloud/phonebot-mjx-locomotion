"""Stance-side push 0.5: what does the recovery look like? Per trial, along the push direction (+ = the way
the robot was pushed, i.e. outward past the stance foot):
  t1, d1: time of the swing foot's next touchdown and where it lands relative to the stance foot
  t2, d2: time the (old) stance foot touches down again after lifting, and where, relative to its old spot
  com:    CoM offset from the stance foot at t1
Grouped by outcome."""
import sys
from pathlib import Path
import numpy as np
import mujoco

T = Path(r"E:\UserFiles\Desktop\PhoneBot\training")
sys.path.insert(0, str(T))
import eval_push_phase as E
from phonebot_walk_numpy import CTRL_DT, WALK_MODEL, WalkPolicy, WalkSim

for name in sys.argv[1:]:
    m = mujoco.MjModel.from_xml_path(str(WALK_MODEL))
    sim = WalkSim(m, WalkPolicy(T / "policies" / name))
    sole = [m.geom("right_sole_col").id, m.geom("left_sole_col").id]
    orig = sim.step
    print(f"\n### {name}  (stance-side push 0.5, mm and s after the push; + = push direction)")
    for cond in ("stance@touchdown", "stance@mid"):
        rng = np.random.default_rng(0)
        out = {True: [], False: []}
        for i in range(32):
            side = i % 2
            st = {"k": None}
            def step(action=None, kick=(0.0, 0.0)):
                if kick != (0.0, 0.0):
                    u = np.array(kick) / np.linalg.norm(kick)
                    st.update(k=0, u=u, s0=sim.data.geom_xpos[sole[side]][:2].copy(),
                              last=sim.contact().copy(), t1=None, d1=None, com=None, up=False, t2=None, d2=None,
                              cvel=[], v0=float(u @ sim.data.qvel[:2]))
                orig(action, kick)
                if st["k"] is None or st["k"] >= int(1.5 / CTRL_DT):
                    return
                st["k"] += 1
                t = st["k"] * CTRL_DT
                c = sim.contact()
                down = c & ~st["last"]
                st["last"] = c.copy()
                u, s0 = st["u"], st["s0"]
                com = sim.data.subtree_com[1][:2]
                st["cvel"].append(float(u @ sim.data.qvel[:2]))
                if st["t1"] is None and down[1 - side]:
                    st["t1"] = t
                    st["d1"] = 1000 * u @ (sim.data.geom_xpos[sole[1 - side]][:2] - s0)
                    st["com"] = 1000 * u @ (com - s0)
                if not c[side]:
                    st["up"] = True
                if st["up"] and st["t2"] is None and down[side]:
                    st["t2"] = t
                    st["d2"] = 1000 * u @ (sim.data.geom_xpos[sole[side]][:2] - s0)
            sim.step = step
            found, fell, _ = E.trial(sim, rng, cond, side, 0.5, [0.3, 0, 0], False)
            sim.step = orig
            if found and st["k"] is not None:
                v = st["cvel"]
                out[fell].append([st[x] if st[x] is not None else np.nan for x in ("t1", "d1", "com", "t2", "d2")]
                                 + [max(v[:int(0.6 / CTRL_DT)]) if v else np.nan, st["v0"], v[int(0.1/CTRL_DT)] if len(v) > 5 else np.nan, int(np.argmax(v[:int(0.6/CTRL_DT)]))*CTRL_DT if v else np.nan])
        for fell in (False, True):
            a = np.array(out[fell], float)
            if not len(a):
                continue
            med = np.nanmedian(a, axis=0)
            got2 = np.mean(~np.isnan(a[:, 3]))
            print(f"  {cond:17s} {'fell ' if fell else 'stood'} n={len(a):2d}  swing lands t1 {med[0]:.2f} at d1 {med[1]:+6.1f}"
                  f"  CoM then {med[2]:+6.1f}  | stance re-steps {got2:4.0%} t2 {med[3]:.2f} at d2 {med[4]:+6.1f}"
                  f"  | vel pre {med[6]:+.2f} @0.1s {med[7]:.2f} peak {med[5]:.2f} at {med[8]:.2f}s", flush=True)
