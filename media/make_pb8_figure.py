"""Fall rate vs push size: official body (5 joints locked) vs the PB8 redesign, XL430 both.
Numbers from eval_push_sweep.py (vx 0.3, 128 robots x 10 s per push size, push every 3 s,
random direction), see docs/pb8_redesign_zh.md. Run: python media/make_pb8_figure.py media/pb8_results.png"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1]
GRAY, BLUE, ORANGE, INK, INK2, GRID = "#9c9c9c", "#257de0", "#e08a25", "#1a1a1a", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})

push = [0.6, 0.8, 1.0]
bodies = [  # name, colour, falls (%) per seed at 0.6 / 0.8 / 1.0 m/s
    ("Official body, 8 servos", GRAY, [[11.7, 81.2, 98.4], [23.4, 81.2, 96.9]]),
    ("PB8 redesign", BLUE, [[6.2, 51.6, 89.1], [3.1, 43.0, 85.2]]),
]
# ablation: PB8 with the knee and ankle servos at the joints they drive (no linkages)
ABLATION = ("PB8, servos at the joints (no linkage)", ORANGE, [[2.3, 49.2, 86.7], [0.8, 49.2, 83.6]])
# ablation: PB8 with the official 105 mm hip spacing (everything else as PB8)
NARROW = ("PB8 with official 105 mm hip spacing", "#8a5cc2", [[22.7, 68.8, 89.8], [14.8, 71.9, 93.0]])
if ABLATION:
    bodies.insert(1, NARROW)
    bodies.insert(2, ABLATION)

fig, ax = plt.subplots(figsize=(8, 4.4))
w = 0.8 / len(bodies)
for b, (name, c, seeds) in enumerate(bodies):
    for i in range(len(push)):
        x = i + (b - (len(bodies) - 1) / 2) * w
        vals = [s[i] for s in seeds]
        mean = sum(vals) / len(vals)
        ax.bar(x, mean, width=w * 0.85, color=c, alpha=0.35, zorder=2, label=name if i == 0 else None)
        ax.scatter([x - w * 0.15, x + w * 0.15][:len(vals)], vals, s=30, color=c, edgecolor="white",
                   linewidth=1.2, zorder=3)
        ax.text(x, max(vals) + 2.5, f"{mean:.0f}", ha="center", fontsize=8.5, color=INK)
ax.set_xticks(range(len(push)), [f"{p} m/s" for p in push])
ax.set_ylim(0, 108)
ax.set_ylabel("Falls under random push (%)")
ax.set_title("Same XL430 servos, task and rewards; only the body differs (dots = seeds)",
             loc="left", fontsize=10.5, color=INK)
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(length=0)
fig.text(0.01, 0.01, "No falls at 0-0.4 m/s for any run. Task: vx -0.2..0.4, vy +-0.2 m/s, no turning; "
         "training pushes 0.1-1.0 m/s; mirror PPO, 100 M steps.", fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(out, dpi=160, facecolor="white")
print("wrote", out)
