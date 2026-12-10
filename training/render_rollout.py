"""Render trajectories from record_rollout.py to a GIF (Windows, needs mujoco + Pillow).

  python -B render_rollout.py out.gif a.npz [b.npz ...] [--labels "official body" "PB8"]

Several .npz files are shown side by side, time-aligned. 8-joint runs on the official body
are drawn with the CAD visual model (the five locked joints held at 0); PB8 runs with
mjcf/pb8_walk.xml.
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

MJCF = Path(__file__).resolve().parents[1] / "mjcf"
EIGHT = ["J02", "J03", "J04", "J05", "J08", "J09", "J10", "J11"]


def scene(variant):
    """Model, a function mapping recorded qpos to the model's qpos, and geom groups to draw."""
    if variant.startswith("pb8"):
        xml = {"pb8-xl430": "pb8_walk.xml", "pb8-direct": "pb8_direct_walk.xml", "pb8-narrow": "pb8_narrow_walk.xml"}
        m = mujoco.MjModel.from_xml_path(str(MJCF / xml[variant]))
        return m, (lambda q: q), [1, 0, 1, 0, 0, 0]
    m = mujoco.MjModel.from_xml_path(str(MJCF / "phonebot_walk_visual.xml"))
    if variant == "xl430-13":
        return m, (lambda q: q), [1, 1, 1, 1, 1, 1]
    src = mujoco.MjModel.from_xml_path(str(MJCF / "phonebot_walk_8.xml"))  # where the recording came from

    def qadr(model, prefix):
        return model.jnt_qposadr[next(i for i in range(model.njnt) if model.joint(i).name.startswith(prefix))]
    dst_adr = [qadr(m, p) for p in EIGHT]
    src_adr = [qadr(src, p) for p in EIGHT]

    def full(q):
        out = np.zeros(m.nq)
        out[:7] = q[:7]
        out[dst_adr] = q[src_adr]
        return out
    return m, full, [1, 1, 1, 1, 1, 1]


def frames(path, label, size, every):
    rec = np.load(path)
    m, full, groups = scene(str(rec["variant"]))
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, size, size)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = groups
    cam = mujoco.MjvCamera()
    # the official model's root frame has x lateral, PB8's has x forward: same view needs -90 deg
    az = 135 if str(rec["variant"]).startswith("pb8") else 45
    cam.distance, cam.azimuth, cam.elevation = 0.95, az, -12
    out = []
    pushes = np.reshape(rec["pushes"], (-1, 3))
    for i in range(0, len(rec["qpos"]), every):
        d.qpos[:] = full(rec["qpos"][i])
        mujoco.mj_forward(m, d)
        cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.16]
        r.update_scene(d, cam, opt)
        img = Image.fromarray(r.render())
        draw = ImageDraw.Draw(img)
        t = i * float(rec["dt"])
        draw.text((8, 8), f"{label}  t = {t:4.1f} s", fill=(20, 20, 20))
        for tp, vx, vy in pushes:
            if 0 <= t - tp < 0.4:
                draw.text((8, 24), f"push {np.hypot(vx, vy):.1f} m/s", fill=(200, 30, 30))
        out.append(img)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("output", type=Path)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--labels", nargs="*", default=None)
    p.add_argument("--size", type=int, default=320)
    p.add_argument("--every", type=int, default=5, help="control steps per frame (5 -> 10 fps at 50 Hz)")
    a = p.parse_args()
    labels = a.labels or [x.stem for x in a.inputs]
    clips = [frames(x, l, a.size, a.every) for x, l in zip(a.inputs, labels)]
    n = max(len(c) for c in clips)
    clips = [c + [c[-1]] * (n - len(c)) for c in clips]  # a clip that fell holds its last frame
    joined = [Image.fromarray(np.hstack([np.asarray(c[i]) for c in clips])) for i in range(n)]
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=64) for f in joined]
    pal[0].save(a.output, save_all=True, append_images=pal[1:], duration=int(1000 * 0.02 * a.every), loop=0,
                optimize=True)
    print(f"{a.output}: {n} frames, {a.output.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
