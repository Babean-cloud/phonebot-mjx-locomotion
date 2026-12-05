"""PhoneBot walking: manual test in native MuJoCo (Windows).

  python -B view_phonebot_walk.py policies/walk-v0-172M.npz

Two windows:
  * The native MuJoCo viewer (its own side panels; --clean hides them) with the CAD
    model. Mouse push: double-click a body to select it, then Ctrl + right-drag to
    pull it (any direction, harder the further you drag); Ctrl + left-drag twists.
  * Control panel: speed command sliders, pushes (a velocity kick on the base,
    the same kind of push as in training), slow motion, policy on/off.
Panel keys: arrows = forward speed / turning, Space = stop, W A S D = push,
Q = random push, R = reset. Reset from the panel, not from the viewer: the viewer's
own reset does not know about the gait phase.
The policy runs at nominal servo parameters (see phonebot_walk_numpy.py).
"""

import argparse
from pathlib import Path
import sys
import time
import tkinter as tk

import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phonebot_walk_numpy import CTRL_DT, VISUAL_MODEL, WalkPolicy, WalkSim

FONT = ("Microsoft YaHei UI", 10)


class Panel:
    def __init__(self, root, sim, viewer):
        self.root, self.sim, self.viewer = root, sim, viewer
        self.pending_kick = None
        self.pushes = 0
        root.title("PhoneBot 手动测试")
        root.attributes("-topmost", True)
        pad = dict(padx=8, pady=2, sticky="we")

        def slider(row, text, lo, hi, res):
            tk.Label(root, text=text, font=FONT, anchor="w").grid(row=row, column=0, **pad)
            var = tk.DoubleVar(value=0.0)
            tk.Scale(root, variable=var, from_=lo, to=hi, resolution=res, orient="horizontal",
                     length=240, font=FONT).grid(row=row, column=1, columnspan=3, **pad)
            return var

        self.vx = slider(0, "前进 vx (m/s)", -0.5, 0.5, 0.05)
        self.vy = slider(1, "侧移 vy (m/s，左为正)", -0.5, 0.5, 0.05)
        self.wz = slider(2, "转向 ωz (rad/s，左为正)", -1.0, 1.0, 0.1)
        tk.Button(root, text="停（指令清零）  Space", font=FONT, command=self.stop).grid(
            row=3, column=0, columnspan=4, **pad)

        tk.Label(root, text="推力 (m/s)", font=FONT, anchor="w").grid(row=4, column=0, **pad)
        self.push = tk.DoubleVar(value=0.4)
        tk.Scale(root, variable=self.push, from_=0.1, to=1.2, resolution=0.1, orient="horizontal",
                 length=240, font=FONT).grid(row=4, column=1, columnspan=3, **pad)
        tk.Label(root, text="训练范围 0.1–0.4", font=FONT, fg="gray").grid(row=5, column=1, columnspan=3, sticky="w", padx=8)
        for col, (text, dirn) in enumerate((("前推 W", (1, 0)), ("后推 S", (-1, 0)),
                                            ("左推 A", (0, 1)), ("右推 D", (0, -1)))):
            tk.Button(root, text=text, font=FONT, width=7,
                      command=lambda d=dirn: self.kick(*d)).grid(row=6, column=col, padx=4, pady=4)
        tk.Button(root, text="随机推 Q（方向随机，大小 0.1~上限）", font=FONT, command=self.kick_random).grid(
            row=7, column=0, columnspan=2, **pad)
        tk.Button(root, text="复位 R", font=FONT, command=self.reset).grid(row=7, column=2, columnspan=2, **pad)

        tk.Label(root, text="播放速度", font=FONT, anchor="w").grid(row=8, column=0, **pad)
        self.speed = tk.DoubleVar(value=1.0)
        for col, s in enumerate((1.0, 0.5, 0.25)):
            tk.Radiobutton(root, text=f"{s:g}×", variable=self.speed, value=s, font=FONT).grid(row=8, column=col + 1)
        self.use_policy = tk.BooleanVar(value=True)
        tk.Checkbutton(root, text="策略开（关 = 动作恒为 0，只靠舵机 PD 撑着 home 姿态）", font=FONT,
                       variable=self.use_policy).grid(row=9, column=0, columnspan=4, sticky="w", padx=8)
        self.follow = tk.BooleanVar(value=True)
        tk.Checkbutton(root, text="镜头跟随", font=FONT, variable=self.follow,
                       command=self.set_camera).grid(row=10, column=0, columnspan=4, sticky="w", padx=8)

        self.status = tk.Label(root, font=("Consolas", 10), justify="left", anchor="w")
        self.status.grid(row=11, column=0, columnspan=4, padx=8, pady=6, sticky="we")

        root.bind("<Up>", lambda e: self.nudge(self.vx, 0.05, 0.5))
        root.bind("<Down>", lambda e: self.nudge(self.vx, -0.05, 0.5))
        root.bind("<Left>", lambda e: self.nudge(self.wz, 0.1, 1.0))
        root.bind("<Right>", lambda e: self.nudge(self.wz, -0.1, 1.0))
        root.bind("<space>", lambda e: self.stop())
        for key, dirn in (("w", (1, 0)), ("s", (-1, 0)), ("a", (0, 1)), ("d", (0, -1))):
            root.bind(f"<KeyPress-{key}>", lambda e, d=dirn: self.kick(*d))
        root.bind("<KeyPress-r>", lambda e: self.reset())
        root.bind("<KeyPress-q>", lambda e: self.kick_random())
        self.last_push = "—"
        self.peak_mouse = 0.0
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.set_camera()

    # --- controls ---
    def nudge(self, var, delta, limit):
        var.set(float(np.clip(round(var.get() + delta, 2), -limit, limit)))

    def stop(self):
        for v in (self.vx, self.vy, self.wz):
            v.set(0.0)

    def kick(self, forward, left):
        """Push in the robot's own frame: (1, 0) = towards its front, (0, 1) = towards its left."""
        fwd, lft = self.sim.heading()
        self.pending_kick = (forward * fwd + left * lft) * self.push.get()
        name = {(1, 0): "前", (-1, 0): "后", (0, 1): "左", (0, -1): "右"}[(forward, left)]
        self.last_push = f"{self.push.get():.2f} m/s 朝{name}"

    def kick_random(self):
        """Like training: random direction, size uniform in [0.1, slider]."""
        theta = np.random.uniform(-np.pi, np.pi)  # relative to the robot's front, + = left
        size = np.random.uniform(0.1, max(0.1, self.push.get()))
        fwd, lft = self.sim.heading()
        self.pending_kick = (np.cos(theta) * fwd + np.sin(theta) * lft) * size
        self.last_push = f"{size:.2f} m/s 朝 {np.degrees(theta):+.0f}°（0 = 正前，+ = 左）"

    def reset(self):
        with self.viewer.lock():
            self.sim.reset()
        self.pushes = 0

    def set_camera(self):
        with self.viewer.lock():
            cam = self.viewer.cam
            if self.follow.get():
                cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                cam.trackbodyid = self.sim.model.body("root").id
            else:
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.distance, cam.azimuth, cam.elevation = 1.1, 135, -15

    def close(self):
        self.viewer.close()
        self.root.destroy()

    # --- loop ---
    def tick(self):
        if not self.viewer.is_running():
            self.root.destroy()
            return
        started = time.perf_counter()
        sim = self.sim
        with self.viewer.lock():
            sim.command = np.array([self.vx.get(), self.vy.get(), self.wz.get()])
            kick = (0.0, 0.0)
            if self.pending_kick is not None and not sim.fell:
                kick, self.pushes = self.pending_kick, self.pushes + 1
            self.pending_kick = None
            sim.step(None if self.use_policy.get() else np.zeros(13), kick=kick)
        self.viewer.sync()

        (vx, vy), wz = sim.local_velocity()
        mouse = float(np.linalg.norm(sim.data.xfrc_applied[:, :3], axis=1).max())
        self.peak_mouse = mouse if mouse > 0 else self.peak_mouse * 0.98  # decaying peak, readable
        state ="摔倒了，按 R 复位" if sim.fell else ("走" if sim.moving() else "站（指令 < 0.05，步态相位停在 π）")
        self.status.config(text=(
            f"实测  vx {vx:+.2f}  vy {vy:+.2f}  ωz {wz:+.2f}\n"
            f"指令  vx {sim.command[0]:+.2f}  vy {sim.command[1]:+.2f}  ωz {sim.command[2]:+.2f}\n"
            f"时间 {sim.time:6.1f} s   推了 {self.pushes} 次   根高 {sim.data.qpos[2]:.3f} m\n"
            f"上次推  {self.last_push}\n"
            f"鼠标力  {mouse:5.1f} N（刚才峰值 {self.peak_mouse:5.1f} N；机器人重 {9.81 * 1.72:.0f} N）\n"
            f"状态  {state}"),
            fg="red" if sim.fell else "black")
        period = CTRL_DT / self.speed.get()
        wait = period - (time.perf_counter() - started)
        self.root.after(max(1, int(wait * 1000)), self.tick)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", type=Path, help=".npz from export_walk_policy.py")
    parser.add_argument("--clean", action="store_true", help="hide the viewer's own side panels")
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(VISUAL_MODEL))
    sim = WalkSim(model, WalkPolicy(args.policy))
    viewer = mujoco.viewer.launch_passive(model, sim.data, show_left_ui=not args.clean,
                                          show_right_ui=not args.clean)
    root = tk.Tk()
    panel = Panel(root, sim, viewer)
    root.after(200, panel.tick)
    root.mainloop()


if __name__ == "__main__":
    main()
