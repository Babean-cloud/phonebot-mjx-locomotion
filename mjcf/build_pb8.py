"""PB8: a redesigned 8-servo PhoneBot body (XL430), built from primitives.

Not derived from the official CAD: every dimension and mass here is a design estimate,
listed in PARAMS and in docs/pb8_redesign_zh.md. Frame: x forward, y left, z up.

Design choices, each from something the 13-axis training runs showed:
  * Wider hips (roll axes 120 mm apart, was 105 mm) and narrower soles (50 mm, was 60):
    the dominant failure was a sideways push toward the stance foot, and in nearly every
    such fall the legs clashed first. The inward catch step now has ~85 mm of room.
  * Lower, lighter body: battery and boards in the pelvis, the phone stands just above it.
    LIPM capture offset is v * sqrt(z / g), so a lower CoM needs a shorter catch step.
  * Servos moved up the leg (the "drivetrain" change): the knee servo sits on the thigh
    just below the hip pitch axis and drives the knee through a 1:1 parallel rod; the
    ankle servo sits at the top of the shank and drives the foot the same way. Joint
    kinematics are unchanged (1:1), only the mass moves toward the hip, so the swing leg
    is lighter to accelerate. The rods are modelled as part of the link mass; their
    backlash is covered by the existing randomized backlash.
  * Kept the four joints per leg Codex chose (hip roll, hip pitch, knee, ankle pitch):
    no hip yaw, so it cannot turn on the spot. That is the price of 8 servos.

Joint axes follow the mirror rule in training/phonebot_mirror.reduced_mirror (every
mirrored joint angle is the negative of the other side): roll axes are +x on both legs,
pitch axes are +y on the right leg and -y on the left.

Run:  python -B mjcf/build_pb8.py      (writes mjcf/pb8_walk.xml and prints a summary)
"""

from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent

XL430 = dict(mass=0.0572, half=(0.0233, 0.0143, 0.017))  # 46.5 x 28.5 x 34 mm
PARAMS = dict(
    hip_y=0.060,          # hip roll axis lateral offset (13-axis model: 0.0525)
    roll_drop=0.025,      # hip roll axis below the pelvis centre
    pitch_drop=0.025,     # hip pitch axis below the roll axis (U bracket)
    thigh=0.085,          # hip pitch -> knee
    shank=0.085,          # knee -> ankle
    ankle_h=0.022,        # ankle axis above the sole's bottom face
    sole_half=(0.055, 0.025, 0.003),
    sole_x=0.010,         # sole centre ahead of the ankle axis
    # masses (kg): estimates, to be replaced by CAD / scale readings
    pelvis_frame=0.060, battery=0.137, boards=0.050, phone=0.180, phone_mount=0.030,
    hip_bracket=0.015, thigh_frame=0.020, shank_frame=0.018, rod=0.004, foot=0.030,
    knee_bend=0.90,       # home knee angle (rad)
    # ablation (--direct): knee and ankle servos at the lower end of their link, i.e. at the
    # joint they drive, as on the official body. Same masses, only their position changes.
    direct_drive=False,
)
JOINT_DEFAULTS = 'armature="0.0083" damping="0.0013" frictionloss="0.069"'  # XL430, as phonebot_walk.xml
RANGES = {  # right leg; the left leg's are the negated, swapped ranges
    "hip_roll": (-0.6, 0.6), "hip_pitch": (-1.6, 1.0), "knee": (0.0, 1.8), "ankle_pitch": (-1.0, 1.0)}


def f(*v):
    return " ".join(f"{x:.6g}" for x in v)


def box(name, pos, half, mass=None, rgba=".7 .72 .75 1", collide=False):
    """Mass geoms carry inertia and are drawn (group 2); collision geoms are massless (group 1)."""
    if collide:
        return (f'<geom name="{name}" type="box" pos="{f(*pos)}" size="{f(*half)}" mass="0" '
                f'contype="0" conaffinity="0" group="1" rgba="{rgba}"/>')
    return (f'<geom name="{name}" type="box" pos="{f(*pos)}" size="{f(*half)}" mass="{mass:.6g}" '
            f'contype="0" conaffinity="0" group="2" rgba="{rgba}"/>')


def rod(name, a, b, mass, rgba=".85 .85 .85 1"):
    return (f'<geom name="{name}" type="capsule" fromto="{f(*a, *b)}" size="0.0025" mass="{mass:.6g}" '
            f'contype="0" conaffinity="0" group="2" rgba="{rgba}"/>')


def leg(side, p):
    """One leg, as nested bodies under the pelvis. side = 'right' or 'left'."""
    s = -1 if side == "right" else 1           # y sign
    ax = 1 if side == "right" else -1          # pitch axis sign (mirror rule)
    ids = {"right": ("J02", "J03", "J04", "J05"), "left": ("J08", "J09", "J10", "J11")}[side]
    col = ".95 .54 .24 1" if side == "right" else ".27 .63 .94 1"
    servo = ".15 .15 .17 1"

    def rng(key):
        lo, hi = RANGES[key]
        return (lo, hi) if side == "right" else (-hi, -lo)

    sh = XL430["half"]
    th, sk, ah = p["thigh"], p["shank"], p["ankle_h"]
    sole = p["sole_half"]
    out = s * 0.006  # knee/ankle servo bodies sit slightly outboard of the link centre line
    knee_z = -th + 0.016 if p["direct_drive"] else -0.026
    ankle_z = -sk + 0.016 if p["direct_drive"] else -0.024
    return f"""
      <body name="{side}_hip" pos="0 {s * p['hip_y']:.6g} {-p['roll_drop']:.6g}">
        <joint name="{ids[0]}_{side}_hip_roll" axis="1 0 0" range="{f(*rng('hip_roll'))}" {JOINT_DEFAULTS}/>
        {box(f'{side}_hip_bracket', (0, 0, -p['pitch_drop'] / 2), (0.018, 0.02, p['pitch_drop'] / 2), p['hip_bracket'], col)}
        {box(f'{side}_hip_pitch_servo', (-0.012, 0, -p['pitch_drop']), (sh[0], sh[2], sh[1]), XL430['mass'], servo)}
        <body name="{side}_thigh" pos="0 0 {-p['pitch_drop']:.6g}">
          <joint name="{ids[1]}_{side}_hip_pitch" axis="0 {ax} 0" range="{f(*rng('hip_pitch'))}" {JOINT_DEFAULTS}/>
          {box(f'{side}_thigh_frame', (0, 0, -th / 2), (0.012, 0.016, th / 2), p['thigh_frame'], col)}
          {box(f'{side}_knee_servo', (0, out, knee_z), (sh[1], sh[2], sh[0]), XL430['mass'], servo)}
          {rod(f'{side}_knee_rod', (0.016, out, -0.010), (0.016, out, -th + 0.008), p['rod'])}
          {box(f'{side}_thigh_col', (0, out / 2, -th / 2), (0.017, 0.019, th / 2 + 0.008), collide=True, rgba=col)}
          <body name="{side}_shank" pos="0 0 {-th:.6g}">
            <joint name="{ids[2]}_{side}_knee_pitch" axis="0 {ax} 0" range="{f(*rng('knee'))}" {JOINT_DEFAULTS}/>
            {box(f'{side}_shank_frame', (0, 0, -sk / 2), (0.011, 0.015, sk / 2), p['shank_frame'], col)}
            {box(f'{side}_ankle_servo', (0, out, ankle_z), (sh[1], sh[2], sh[0]), XL430['mass'], servo)}
            {rod(f'{side}_ankle_rod', (-0.016, out, -0.010), (-0.016, out, -sk + 0.008), p['rod'])}
            {box(f'{side}_shank_col', (0, out / 2, -sk / 2), (0.017, 0.019, sk / 2 + 0.006), collide=True, rgba=col)}
            <body name="{side}_foot" pos="0 0 {-sk:.6g}">
              <joint name="{ids[3]}_{side}_ankle_pitch" axis="0 {ax} 0" range="{f(*rng('ankle_pitch'))}" {JOINT_DEFAULTS}/>
              {box(f'{side}_foot_plate', (p['sole_x'], 0, -ah + sole[2]), sole, p['foot'], col)}
              {box(f'{side}_sole_col', (p['sole_x'], 0, -ah + sole[2]), sole, collide=True, rgba=col)}
              <site name="{side}_sole" pos="{f(p['sole_x'], 0, -ah + sole[2])}" size="0.005"/>
            </body>
          </body>
        </body>
      </body>"""


def build_xml(p=PARAMS, home=None, z0=0.3):
    sh = XL430["half"]
    hy = p["hip_y"]
    torso = "\n      ".join([
        box("pelvis_frame", (0, 0, 0), (0.035, 0.085, 0.012), p["pelvis_frame"], ".65 .70 .74 1"),
        box("battery", (0, 0, 0.022), (0.034, 0.030, 0.011), p["battery"], ".30 .32 .36 1"),
        box("boards", (0, 0, 0.040), (0.030, 0.035, 0.006), p["boards"], ".25 .55 .30 1"),
        # hip roll servos: horn axis along x, body behind it
        box("right_hip_roll_servo", (-0.010, -hy, -p["roll_drop"] + 0.004), sh, XL430["mass"], ".15 .15 .17 1"),
        box("left_hip_roll_servo", (-0.010, hy, -p["roll_drop"] + 0.004), sh, XL430["mass"], ".15 .15 .17 1"),
        box("phone_mount", (-0.012, 0, 0.075), (0.006, 0.040, 0.030), p["phone_mount"], ".65 .70 .74 1"),
        box("phone", (0.0, 0, 0.128), (0.0045, 0.0375, 0.081), p["phone"], ".10 .10 .12 1"),
        box("pelvis_col", (0, 0, 0.01), (0.035, 0.085, 0.03), collide=True, rgba=".42 .78 .50 1"),
        box("phone_col", (0.0, 0, 0.128), (0.0045, 0.0375, 0.081), collide=True, rgba=".42 .78 .50 1"),
    ])
    legs = leg("right", p) + leg("left", p)
    pairs = []
    for a in ("thigh", "shank", "sole"):
        for b in ("thigh", "shank", "sole"):
            pairs.append(f'<pair geom1="left_{a}_col" geom2="right_{b}_col" condim="1"/>')
    for side in ("left", "right"):
        pairs.append(f'<pair geom1="floor" geom2="{side}_sole_col" condim="3" friction=".8 .8 .005 .0001 .0001"/>')
    names = ["J02_right_hip_roll", "J03_right_hip_pitch", "J04_right_knee_pitch", "J05_right_ankle_pitch",
             "J08_left_hip_roll", "J09_left_hip_pitch", "J10_left_knee_pitch", "J11_left_ankle_pitch"]
    motors = "\n    ".join(f'<motor name="{n}" joint="{n}" ctrllimited="true" ctrlrange="-1.4 1.4" gear="1"/>'
                           for n in names)
    keys = ""
    if home is not None:
        keys = "\n  <keyframe>\n" + "".join(
            f'    <key name="{k}" qpos="{f(*q)}"/>\n' for k, q in home.items()) + "  </keyframe>"
    sensors = "\n    ".join([
        '<gyro name="gyro" site="imu"/>', '<velocimeter name="local_linvel" site="imu"/>',
        '<accelerometer name="accelerometer" site="imu"/>',
        '<framezaxis name="upvector" objtype="site" objname="imu"/>',
        '<framelinvel name="global_linvel" objtype="site" objname="imu"/>',
        '<frameangvel name="global_angvel" objtype="site" objname="imu"/>',
    ] + [x for s in ("left", "right") for x in (
        f'<framelinvel name="{s}_sole_global_linvel" objtype="site" objname="{s}_sole"/>',
        f'<contact name="{s}_sole_floor_found" geom1="{s}_sole_col" geom2="floor" reduce="mindist" num="1" data="found"/>',
    )])
    return f"""<mujoco model="pb8_walk">
  <!-- Generated by build_pb8.py: redesigned 8-servo PhoneBot body, primitives only. -->
  <compiler angle="radian" inertiafromgeom="true"/>
  <option gravity="0 0 -9.81" timestep="0.002" integrator="Euler" iterations="4" ls_iterations="8"/>
  <visual><global offwidth="1920" offheight="1080"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1=".75 .80 .86" rgb2=".95 .96 .98" width="512" height="3072"/>
    <texture name="grid" type="2d" builtin="checker" rgb1=".78 .80 .83" rgb2=".86 .88 .90" width="300" height="300"/>
    <material name="grid" texture="grid" texrepeat="8 8" reflectance="0.05"/>
  </asset>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1" directional="true"/>
    <body name="root" pos="0 0 {z0:.6g}">
      <freejoint name="floating_base"/>
      {torso}
      <site name="imu" pos="0 0 0" size="0.005"/>
      <camera name="track" mode="trackcom" pos="0.6 -0.6 0.15" xyaxes="0.707 0.707 0 -0.15 0.15 0.977"/>{legs}
    </body>
    <geom name="floor" type="plane" size="0 0 0.05" material="grid" contype="0" conaffinity="0"/>
  </worldbody>
  <contact>
    {chr(10).join('    ' + x for x in pairs).strip()}
  </contact>
  <actuator>
    {motors}
  </actuator>
  <sensor>
    {sensors}
  </sensor>{keys}
</mujoco>
"""


def home_pose(p):
    """Knee bent by knee_bend, ankle under the hip, sole flat; root height so soles touch."""
    k = p["knee_bend"]
    model = mujoco.MjModel.from_xml_string(build_xml(p))  # noqa: keep p explicit
    data = mujoco.MjData(model)
    # right leg, axis +y: positive hip pitch swings the foot backward. Thigh forward by k/2
    # (negative), knee folds the shank back by k (positive), ankle levels the foot.
    right = np.array([0.0, -k / 2, k, -k / 2])
    q = np.zeros(model.nq)
    q[3] = 1.0
    q[7:11] = right
    q[11:15] = -right
    # shift the hips back/forward so the whole-body CoM sits over the sole centres
    for _ in range(30):
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        sole_x = np.mean([data.site_xpos[model.site(f"{s}_sole").id][0] for s in ("left", "right")])
        err = data.subtree_com[model.body("root").id][0] - sole_x
        if abs(err) < 1e-4:
            break
        # lean the shank: more ankle dorsiflexion moves the hip (and CoM) forward
        d = 0.5 * err / (p["thigh"] + p["shank"])
        q[7 + 3] += d
        q[11 + 3] -= d
        # keep the sole flat: ankle + knee + hip pitch = 0 for the right leg
        q[7 + 1] = -(q[7 + 2] + q[7 + 3])
        q[11 + 1] = -q[7 + 1]
    sole_z = data.site_xpos[model.site("right_sole").id][2] - p["sole_half"][2]
    q[2] = -sole_z + 0.0005  # FK ran with the root at z = 0
    return q


def build(p=PARAMS):
    q = home_pose(p)
    xml = build_xml(p, home={"home": q}, z0=q[2])
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    assert (model.nu, model.nq) == (8, 15)
    total = model.body_subtreemass[model.body("root").id]
    com = data.subtree_com[model.body("root").id]
    feet = [data.site_xpos[model.site(f"{s}_sole").id] for s in ("right", "left")]
    leg_mass = sum(model.body_mass[model.body(f"right_{b}").id] for b in ("hip", "thigh", "shank", "foot"))
    print(f"total mass {total:.3f} kg, one leg {leg_mass:.3f} kg, CoM height {com[2]:.3f} m, "
          f"root height {q[2]:.3f} m")
    print(f"CoM x {com[0]:+.4f}, sole x {feet[0][0]:+.4f}, sole spacing {feet[1][1] - feet[0][1]:.3f} m")
    print("home joints (right):", np.round(q[7:11], 4), " (left):", np.round(q[11:15], 4))
    # swing-leg inertia about the hip pitch axis, a stand-in for how hard a quick step is
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    M = np.zeros((model.nv, model.nv))
    try:
        mujoco.mj_fullM(model, M, data.qM)   # MuJoCo 3.x
    except (AttributeError, TypeError):
        mujoco.mj_fullM(model, data, M)      # MuJoCo 4.x
    dof = model.jnt_dofadr[model.joint("J03_right_hip_pitch").id]
    print(f"right hip pitch inertia (joint space, incl. armature): {M[dof, dof] * 1e4:.2f} e-4 kg m^2")
    return xml


if __name__ == "__main__":
    import sys
    # ablations: --direct (servos at the joints), --narrow (official 105 mm hip spacing)
    direct, narrow = "--direct" in sys.argv, "--narrow" in sys.argv
    name = "pb8_direct_walk.xml" if direct else "pb8_narrow_walk.xml" if narrow else "pb8_walk.xml"
    params = {**PARAMS, "direct_drive": direct}
    if narrow:
        params["hip_y"] = 0.0525
    out = HERE / name
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(build(params))
    print("wrote", out)
