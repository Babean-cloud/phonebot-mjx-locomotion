"""PhoneBot walking policy outside JAX: NumPy actor + plain MuJoCo (CPU).

A NumPy copy of what phonebot_walk_env.py does each control step, with the
episode randomization switched to nominal values:
  * XL430 model at the Table IV values (no per-episode multipliers),
  * encoder offset 0, backlash at the middle of its training range,
  * no observation noise.
export_walk_policy.py checks this file against the JAX env before an export is kept.
Used by view_phonebot_walk.py (Windows live window).
"""

from pathlib import Path

import mujoco
import numpy as np

MJCF = Path(__file__).resolve().parents[1] / "mjcf"
WALK_MODEL = MJCF / "phonebot_walk.xml"
VISUAL_MODEL = MJCF / "phonebot_walk_visual.xml"  # same physics + CAD meshes

CTRL_DT = 0.02
ACTION_SCALE = 0.5
GAIT_FREQUENCY = 1.5  # Hz, middle of the training range [1.3, 1.7]
BACKLASH = 0.06       # rad, middle of [0.02, 0.1]
BACKLASH_ALPHA = 0.1
DEADZONE = 0.05
MIN_HEIGHT, MIN_UPRIGHT = 0.15, 0.5
XL430 = dict(kp=4.0, kd=0.0, kd_min=0.162, rho=3.0, tau_max=0.93, v_taper=2.0,
             v_max=5.97, tau_residual=0.08, tau_brake=1.4)


class WalkPolicy:
    """Deterministic Brax PPO actor: normalize -> MLP (SiLU) -> tanh(mean)."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as archive:
            self.mean, self.std = archive["mean"], archive["std"]
            self.layers = [(archive[f"kernel_{i}"], archive[f"bias_{i}"])
                           for i in range(int(archive["layer_count"]))]
            self.action_size = int(archive["action_size"])
            # Which keyframe the policy was trained around. Exports from before
            # 11-25 v1 do not say, and they all used the v0 home.
            self.home_key = str(archive["home_key"]) if "home_key" in archive else "home_v0"
            # v4: a 14th action entry c speeds the gait clock by clock_max_rate**c
            self.clock_max_rate = float(archive["clock_max_rate"]) if "clock_max_rate" in archive else 1.0
            # v5: metres cut off the inner edge of each sole (trim_soles); 0 before v5
            self.sole_trim = float(archive["sole_trim"]) if "sole_trim" in archive else 0.0

    def __call__(self, obs):
        # einsum instead of @: the robot-sim env's MKL (2026.1) crashes on
        # vector-matrix products above ~128 wide (0xC06D007F, missing DLL entry).
        # einsum does not call BLAS and takes ~13 us per layer here.
        x = (np.asarray(obs, np.float32) - self.mean) / self.std
        for kernel, bias in self.layers[:-1]:
            x = np.einsum("i,ij->j", x, kernel) + bias
            x = x / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))  # SiLU
        kernel, bias = self.layers[-1]
        return np.tanh((np.einsum("i,ij->j", x, kernel) + bias)[:self.action_size])


def xl430(q, qd, qacc, target, p=XL430):
    """Same equations as PhoneBotWalk._servo_torque (paper Eq. 1-5)."""
    err = target - q
    kp = np.where(qacc * err < 0, p["rho"] * p["kp"], p["kp"])
    tau_m = kp * err - (p["kd_min"] + p["kd"]) * qd
    speed = np.abs(qd)
    slope = (p["tau_residual"] - p["tau_max"]) / (p["v_max"] - p["v_taper"])
    tau_acc = np.where(speed <= p["v_taper"], p["tau_max"], p["tau_max"] + slope * (speed - p["v_taper"]))
    tau_acc = np.clip(tau_acc, 0.0, p["tau_max"])
    brake = p["tau_brake"]
    tau = np.where(qd >= 0, np.clip(tau_m, -brake, tau_acc), np.clip(tau_m, -tau_acc, brake))
    accelerating = tau_m * qd > 0
    return np.where(accelerating & (speed > p["v_max"]), -np.sign(qd) * brake, tau)


def trim_soles(model, trim):
    """v5: cut `trim` metres off the inner long edge (the one facing the other foot) of
    both sole boxes, in place. The outer edge, the length, the thickness and the sole
    sites stay where they are, so only the inner half gets narrower: at home the soles
    were 45 mm apart and stuck out 7.5 mm past the shins. The boxes do the floor contact
    too, so this is a real, printable foot change. Call once per MjModel."""
    if trim <= 0:
        return model
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ids = [model.geom(n).id for n in ("left_sole_col", "right_sole_col")]
    for g, other in (ids, ids[::-1]):
        away = data.geom_xpos[g] - data.geom_xpos[other]
        away /= np.linalg.norm(away)
        x_world = data.geom_xmat[g].reshape(3, 3)[:, 0]
        assert abs(x_world @ away) > 0.9, "sole box +x should be the lateral axis"
        assert model.geom_size[g][0] - trim / 2 > 0.015, "keep at least 3 cm of sole"
        x_body = np.zeros(9)
        mujoco.mju_quat2Mat(x_body, model.geom_quat[g])
        model.geom_pos[g] += np.sign(x_world @ away) * trim / 2 * x_body.reshape(3, 3)[:, 0]
        model.geom_size[g][0] -= trim / 2
        model.geom_rbound[g] = np.linalg.norm(model.geom_size[g])
        model.geom_aabb[g] = np.r_[0.0, 0.0, 0.0, model.geom_size[g]]
    return model


class WalkSim:
    """One robot, one control step at a time. Joint vectors in actuator order J01..J13."""

    def __init__(self, model, policy=None, home_key=None, sole_trim=None):
        """The model is changed in place when the policy (or sole_trim) asks for trimmed soles."""
        if sole_trim is None:
            sole_trim = policy.sole_trim if policy is not None else 0.0
        m = self.model = trim_soles(model, sole_trim)
        self.policy = policy
        self.data = mujoco.MjData(m)
        joints = m.actuator_trnid[:, 0]
        self.qadr, self.dadr = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
        self.home_key = home_key or (policy.home_key if policy is not None else "home")
        self.key = m.key(self.home_key).id
        self.home = m.key_qpos[self.key][self.qadr].copy()
        self.lowers, self.uppers = m.jnt_range[joints].T
        self.n_substeps = round(CTRL_DT / m.opt.timestep)
        self.imu = m.site("imu").id
        self.clock_max = policy.clock_max_rate if policy is not None else 1.0  # v4 clock action
        self.xl430 = dict(XL430)  # per-sim copy so tests can randomize it (eval_push_phase.py)
        # sole-floor contact sensors, right then left (same as the JAX env)
        self.contact_adr = [m.sensor_adr[m.sensor(f"{s}_sole_floor_found").id] for s in ("right", "left")]

        def adr(name, size=1):
            a = m.sensor_adr[m.sensor(name).id]
            return slice(a, a + size)

        self.gyro, self.linvel, self.up = adr("gyro", 3), adr("local_linvel", 3), adr("upvector", 3)
        self.command = np.zeros(3)
        self.reset()

    def reset(self):
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.key)
        mujoco.mj_forward(self.model, self.data)
        self.tau = np.zeros(len(self.qadr))
        self.last_act = np.zeros(len(self.qadr))
        self.phase = np.array([0.0, np.pi])  # right, left
        self.phase_dt = 2 * np.pi * CTRL_DT * GAIT_FREQUENCY
        self.fell = False
        self.time = 0.0

    def moving(self):
        return np.linalg.norm(self.command) > DEADZONE

    def observation(self):
        d = self.data
        gravity = d.site_xmat[self.imu].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
        q, qd = d.qpos[self.qadr], d.qvel[self.dadr]
        q_seen = q + 0.5 * BACKLASH * np.tanh(self.tau / BACKLASH_ALPHA)
        phase = self.phase if self.moving() else np.full(2, np.pi)
        return np.hstack([d.sensordata[self.gyro], gravity, self.command, q_seen - self.home, qd,
                          self.last_act, np.cos(phase), np.sin(phase)]).astype(np.float32)

    def step(self, action=None, kick=(0.0, 0.0)):
        """kick: world-frame xy velocity added to the base this step (the training push)."""
        if self.fell:
            return
        if action is None:
            action = self.policy(self.observation())
        d = self.data
        d.qvel[:2] += kick
        action = np.asarray(action, float)
        n = len(self.qadr)
        rate = self.clock_max ** action[n] if len(action) > n else 1.0  # v4 clock entry
        action = action[:n]
        target = np.clip(self.home + action * ACTION_SCALE, self.lowers, self.uppers)
        for _ in range(self.n_substeps):
            self.tau = xl430(d.qpos[self.qadr], d.qvel[self.dadr], d.qacc[self.dadr], target, self.xl430)
            d.ctrl[:] = self.tau
            mujoco.mj_step(self.model, d)
        self.phase = np.fmod(self.phase + self.phase_dt * rate + np.pi, 2 * np.pi) - np.pi
        self.last_act = action
        self.time += CTRL_DT
        self.fell = bool(d.sensordata[self.up][2] < MIN_UPRIGHT or d.qpos[2] < MIN_HEIGHT
                         or not np.isfinite(d.qpos).all())

    # read-outs for the window
    def contact(self):
        """Sole on the floor, (right, left)."""
        return self.data.sensordata[self.contact_adr] > 0

    def local_velocity(self):
        return self.data.sensordata[self.linvel][:2], self.data.sensordata[self.gyro][2]

    def heading(self):
        """World-frame unit vectors of the robot's forward (+x of the IMU) and left (+y)."""
        R = self.data.site_xmat[self.imu].reshape(3, 3)
        fwd, left = R[:2, 0], R[:2, 1]
        return fwd / np.linalg.norm(fwd), left / np.linalg.norm(left)


def rollout(policy, command, seconds=10.0, model_path=WALK_MODEL):
    """Closed-loop check: returns (fell, fall time or None, mean local vx, vy, wz after 1 s)."""
    sim = WalkSim(mujoco.MjModel.from_xml_path(str(model_path)), policy)
    sim.command = np.asarray(command, float)
    v = []
    for t in range(int(round(seconds / CTRL_DT))):
        sim.step()
        if sim.fell:
            return True, sim.time, None
        if sim.time > 1.0:
            (vx, vy), wz = sim.local_velocity()
            v.append((vx, vy, wz))
    return False, None, np.mean(v, axis=0)
