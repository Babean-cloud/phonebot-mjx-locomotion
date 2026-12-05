"""Intervention: same stance-side pushes, but with the left/right leg contact pairs switched off
(pair margin -1 m, so they never activate). If falls drop a lot, the foot clash causes the falls;
if not, the clash is only a symptom."""
import sys
from pathlib import Path
import numpy as np
import mujoco

T = Path(r"E:\UserFiles\Desktop\PhoneBot\training")
sys.path.insert(0, str(T))
import eval_push_phase as E
from phonebot_walk_numpy import WALK_MODEL, WalkPolicy, WalkSim

TRIALS = 48
for name in sys.argv[1:]:
    m = mujoco.MjModel.from_xml_path(str(WALK_MODEL))
    sim = WalkSim(m, WalkPolicy(T / "policies" / name))
    names = lambda i: (m.geom(m.pair_geom1[i]).name, m.geom(m.pair_geom2[i]).name)
    leg = [i for i in range(m.npair)
           if {names(i)[0][:4], names(i)[1][:5]} == {"left", "right"} or
              {names(i)[0][:5], names(i)[1][:4]} == {"right", "left"}]
    margin0 = m.pair_margin.copy()
    print(f"\n### {name}: {len(leg)} leg-leg pairs of {m.npair}; stance-side push 0.5, {TRIALS} trials per cell")
    for label, off in (("contacts on ", False), ("contacts OFF", True)):
        m.pair_margin[:] = margin0
        if off:
            m.pair_margin[leg] = -1.0
        row = []
        for cond in ("stance@touchdown", "stance@mid"):
            rng = np.random.default_rng(0)
            n = f = 0
            for i in range(TRIALS):
                found, fell, _ = E.trial(sim, rng, cond, i % 2, 0.5, [0.3, 0, 0], False)
                n += found
                f += fell
            row.append(f"{cond} {100 * f / max(n, 1):3.0f}% (n={n})")
        print(f"  {label}  " + "   ".join(row), flush=True)
