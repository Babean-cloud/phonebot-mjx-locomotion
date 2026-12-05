"""Results figure for the PhoneBot README. Numbers copied from the training log (README 训练记录)."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1]
GRAY, BLUE, INK, INK2, GRID = "#9c9c9c", "#257de0", "#1a1a1a", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})

# Panel 1: gait symmetry (mirror RMSE, deg) - lower is more symmetric
groups = [
    ("No mirroring\n(v0, v1, v1 seeds 2-3,\npush curriculum)", [2.36, 3.64, 3.38, 3.38, 2.82], GRAY),
    ("Sagittal mirroring\n(v2; v3, v4 x 2 seeds;\nleg collision on)", [0.86, 3.67, 0.78, 1.34, 0.39], BLUE),
]
for i, (name, vals, c) in enumerate(groups):
    xs = [i + (k - 2) * 0.06 for k in range(len(vals))]
    a1.scatter(xs, vals, s=60, color=c, edgecolor="white", linewidth=2, zorder=3)
    med = sorted(vals)[len(vals) // 2]
    a1.hlines(med, i - 0.25, i + 0.25, color=INK, linewidth=2, zorder=4)
    a1.text(i + 0.28, med, f"median {med:.2f}°", va="center", fontsize=9, color=INK)
a1.set_xticks([0, 1], [g[0] for g in groups], fontsize=8.5)
a1.set_xlim(-0.5, 1.9)
a1.set_ylim(0, 4.2)
a1.set_ylabel("Left-right mirror RMSE (deg)")
a1.set_title("Gait symmetry (lower = more symmetric)", loc="left", fontsize=11, color=INK)

# Panel 2: fall rate under random 0.6 m/s pushes (vx 0.3, 128 robots x 10 s, push every 3 s)
runs = [
    ("v0", [84.0]), ("v1", [72.7, 36.7, 37.5]), ("v2", [68.0]), ("v3", [28.9, 39.8]),
    ("v4", [43.0, 35.9]), ("v5b", [36.7, 53.9]), ("v5c", [28.1, 28.1]),
]
for i, (name, vals) in enumerate(runs):
    c = BLUE if name == "v5c" else GRAY
    mean = sum(vals) / len(vals)
    a2.bar(i, mean, width=0.55, color=c, alpha=0.35, zorder=2)
    xs = [i + (k - (len(vals) - 1) / 2) * 0.12 for k in range(len(vals))]
    a2.scatter(xs, vals, s=40, color=c, edgecolor="white", linewidth=1.5, zorder=3)
    a2.text(i, max(vals) + 3, f"{mean:.0f}%", ha="center", fontsize=9, color=INK)
a2.set_xticks(range(len(runs)), [r[0] for r in runs])
a2.set_ylim(0, 100)
a2.set_ylabel("Falls under 0.6 m/s random push (%)")
a2.set_title("Push robustness by version (dots = seeds)", loc="left", fontsize=11, color=INK)

for a in (a1, a2):
    a.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    a.spines[["top", "right"]].set_visible(False)
    a.tick_params(length=0)

fig.text(0.01, 0.01, "v0 was trained with pushes up to 0.4 m/s; v1+ up to 1.0 m/s. v2 onward adds leg-leg collision.\n"
         "Mirrored runs before v2 are excluded (their symmetry relied on legs passing through each other).",
         fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(out, dpi=160, facecolor="white")
