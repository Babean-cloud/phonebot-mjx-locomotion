"""PhoneBot joystick walking environment, v0 (11-25).

Template: MuJoCo Playground's Berkeley Humanoid joystick task.
PhoneBot-specific parts follow the paper (arXiv 2610.08737):
  * Sec. IV-A / Table IV: torque-aware XL430 model (PD -> speed-dependent torque clamp,
    back-drive stiffening rho, per-episode offset and backlash, randomized parameters).
  * Table V: actor obs 52 dims, critic obs 120 dims.
  * Table VI: reward terms and weights (feet-corner terms left out). Foot collision and
    self-collision added 11-27, see the leg-collision note below.
  * Commands vx, vy in [-0.5, 0.5] m/s, wz in [-1, 1] rad/s, 10% zero.
Not in v0: sagittal mirroring (needs a modified PPO loss), mass/friction randomization.
v1 (11-25): pushes up to 1.0 m/s (v0: 0.4) and the COM-centred "home" keyframe
(v0: "home_v0"). Training writes env_config.json next to the checkpoints;
config_for_checkpoint() reads it back (no file = a v0 run).
Leg collision (11-27): v0-v1 and the mirror runs had no leg-leg contact, and the old
feet_distance (sole centres closer than 5 cm, soles 6 cm wide) never fired, so the
policies sidestepped by crossing the legs through each other. Now phonebot_walk.xml has
16 left-vs-right lower-leg contact pairs, feet_distance penalizes the left-right foot
spacing in the robot frame dropping below min_feet_lateral, and self_collision counts
penetrating leg-leg contact points. Check runs with measure_leg_clearance.py.
v3 rewards (11-27): v2 fell on sideways pushes toward the stance foot (eval_push_phase.py:
100% at 0.6 m/s, 0% toward the swing foot). To let it learn a quick inward step:
  * feet_phase 1.2 -> 0.5 (the clock stays in the obs, it just rules less),
  * min_feet_lateral 0.08 -> 0.065 (the 6-8 cm band is legal now that legs collide),
  * push grace window: for push_config.grace_seconds after a push, the terms in
    reward_config.grace_terms (gait shape and posture) are switched off.
Older checkpoints' env_config.json lack the grace keys and get no window.
v4 policy-controlled clock (11-27): v3 still fell on pushes toward the stance foot. With
clock_control.enable the action gets a 14th entry c in [-1, 1] and both gait phases
advance at phase_dt * max_rate**c per step (0.5x-2x for max_rate 2), so the policy can
hurry or hold the next step. clock_rate penalizes c**2 so it stays near the nominal
frequency unless it pays. The clock entry is not a joint: last_act and action_rate use the
13 joint entries only, the actor obs stays 52 dims, and the mirror keeps c as is
(phonebot_mirror.mirror_action). Deployment has to integrate the phase the same way.

Joint vectors are in actuator order J01..J13:
  J01-J06 right hip yaw, hip roll, hip pitch, knee, ankle pitch, ankle roll
  J07-J12 left  (same order), J13 torso yaw.

v5 narrower soles (11-27): v4 still fell on pushes toward the stance foot, and in every
such fall the two soles touched (the sole boxes stuck out 7.5 mm past the shins).
sole_trim cuts that much off the inner edge of each sole box (trim_soles in
phonebot_walk_numpy.py); the boxes are also the floor contact, so this is a real foot
change. min_feet_lateral follows: 0.065 - 2 * sole_trim. Runs before v5: no key, 0.
"""

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jp
from ml_collections import config_dict
import mujoco
from mujoco import mjx
from mujoco.mjx._src import math
import numpy as np

from mujoco_playground._src import mjx_env

from phonebot_walk_numpy import trim_soles

WALK_MODEL = Path(__file__).resolve().parents[1] / "mjcf" / "phonebot_walk.xml"
REDUCED_WALK_MODEL = WALK_MODEL.with_name("phonebot_walk_8.xml")
PB8_MODEL = WALK_MODEL.with_name("pb8_walk.xml")  # redesigned body, mjcf/build_pb8.py (12-10)
PB8_DIRECT_MODEL = WALK_MODEL.with_name("pb8_direct_walk.xml")  # ablation: servos at the joints
PB8_NARROW_MODEL = WALK_MODEL.with_name("pb8_narrow_walk.xml")  # ablation: official hip spacing
VARIANTS = ("xl430-13", "xl430-8", "sts3215-8", "xl430-8-push", "pb8-xl430", "pb8-direct", "pb8-narrow")
SOLE_SITES = ("right_sole", "left_sole")  # right first, same as J01-J06 before J07-J12


def default_config() -> config_dict.ConfigDict:
    return config_dict.create(
        ctrl_dt=0.02,
        sim_dt=0.002,
        episode_length=1000,
        action_repeat=1,
        action_scale=0.5,
        soft_joint_pos_limit_factor=0.95,
        xl430=config_dict.create(  # paper Table IV, simulator units
            kp=4.0, kd=0.0, kd_min=0.162, rho=3.0,
            tau_max=0.93, v_taper=2.0, v_max=5.97, tau_residual=0.08, tau_brake=1.4,
            offset=0.05, backlash=[0.02, 0.1], backlash_alpha=0.1,
        ),
        randomize=config_dict.create(  # per-episode, per-joint multipliers (Table IV)
            enable=True, kp=[0.7, 1.3], tau=[0.75, 1.1], breakpoints=[0.9, 1.1], rho=[0.5, 1.5],
        ),
        noise_config=config_dict.create(
            level=1.0,
            scales=config_dict.create(joint_pos=0.03, joint_vel=1.5, gravity=0.05, gyro=0.2, linvel=0.1),
        ),
        reward_config=config_dict.create(
            scales=config_dict.create(
                tracking_lin_vel=4.0, tracking_ang_vel=4.0, alive=0.5,
                lin_vel_z=-0.2, ang_vel_xy=-0.1, orientation=-10.0,
                torque_l1=-0.1, torque_l2=-1.0, torque_utilization=-2.0,
                action_rate=-0.2, joint_acc=-2e-6, joint_vel=-0.002, dof_pos_limits=-1.0,
                pose=-1.5, hip_roll_deviation=-1.0, knee_deviation=-0.005, stand_still=-0.1,
                feet_air_time=10.0, feet_phase=0.5, feet_clearance=-5.0, feet_height=-5.0,
                feet_parallel=-5.0, feet_slip=-10.0, feet_distance=-10.0, self_collision=-1.0,
                clock_rate=-0.2,
            ),
            tracking_sigma=0.1,
            swing_height=0.03,
            phase_sigma=0.001,
            # left-right sole-centre spacing in the robot frame below which feet_distance
            # fires; home is ~0.105 m, the full soles (6 cm wide) touch at ~0.06 m.
            # v5: 0.065 - 2 * sole_trim, the same 5 mm margin to sole contact
            min_feet_lateral=0.05,
            # off for push_config.grace_seconds after each push (v3)
            grace_terms=["feet_phase", "feet_height", "feet_clearance", "pose",
                         "hip_roll_deviation", "stand_still", "feet_distance"],
        ),
        gait_frequency=[1.3, 1.7],  # Hz; paper evaluates at 1.5
        command_deadzone=0.05,
        lin_vel_x=[-0.5, 0.5],
        lin_vel_y=[-0.5, 0.5],
        ang_vel_yaw=[-1.0, 1.0],
        # v0 pushed 0.1-0.4 m/s and never had to step (capture point <= 5.8 cm, inside
        # the feet). v1: up to 1.0 m/s (capture point 14.5 cm, has to step).
        push_config=config_dict.create(enable=True, interval_range=[5.0, 10.0], magnitude_range=[0.1, 1.0],
                                       grace_seconds=0.7),
        # v4: 14th action entry scales the gait clock speed by max_rate**c, c in [-1, 1]
        clock_control=config_dict.create(enable=True, max_rate=2.0),
        # v5: metres cut off the inner edge of each sole box (phonebot_walk_numpy.trim_soles);
        # 7.5 mm makes the inner edge flush with the shin. train_phonebot_walk.py --sole-trim
        sole_trim=0.0075,
        home_key="home",  # keyframe in phonebot_walk.xml; "home_v0" for the v0 run
        min_height=0.15,
        min_upright=0.5,  # cos 60 deg
    )


def config_for_variant(variant: str) -> config_dict.ConfigDict:
    if variant not in VARIANTS:
        raise ValueError(f"unknown PhoneBot variant: {variant}")
    c = default_config()
    c.variant = variant
    if variant == "xl430-13":
        return c

    if variant in ("xl430-8-push", "pb8-xl430", "pb8-direct", "pb8-narrow"):
        # 12-10 body comparison: same XL430 model, task and rewards; only the body differs.
        # xl430-8-push = official body with 5 joints locked (as xl430-8), pb8-xl430 = the
        # redesign. No hip yaw, so no turning; sideways commands are possible via hip roll.
        c.lin_vel_x = [-0.2, 0.4]
        c.lin_vel_y = [-0.2, 0.2]
        c.ang_vel_yaw = [0.0, 0.0]
        c.push_config.magnitude_range = [0.1, 1.0]  # as v1-v5c
        c.sole_trim = 0.0
        if variant == "xl430-8-push":
            c.reward_config.min_feet_lateral = 0.08  # v5c: full 6 cm soles touch at 0.06
        else:
            c.reward_config.min_feet_lateral = 0.07  # 5 cm soles touch at 0.05, same margin
            c.min_height = 0.12  # root stands at 0.225 m (official body: 0.2825, limit 0.15)
        return c

    # First milestone: stop and walk forwards on flat ground without hip yaw.
    c.lin_vel_x = [0.15, 0.35]
    c.lin_vel_y = [0.0, 0.0]
    c.ang_vel_yaw = [0.0, 0.0]
    c.reward_config.min_feet_lateral = 0.08
    c.push_config.magnitude_range = [0.0, 0.20]
    if variant == "sts3215-8":
        # C018's published 45 RPM at 12 V sets the nominal no-load speed.
        # Other coefficients are conservative priors for training, pending bench data.
        c.servo = config_dict.create(
            kp=4.0, kd=0.0, kd_min=0.16, rho=1.0,
            tau_max=0.80, v_taper=1.6, v_max=4.71, tau_residual=0.04, tau_brake=1.15,
            offset=0.03, backlash=[0.005, 0.035], backlash_alpha=0.1, max_delay_steps=1,
        )
        c.randomize.kp = [0.7, 1.3]
        c.randomize.tau = [0.70, 1.20]
        c.randomize.breakpoints = [0.85, 1.10]
        c.randomize.rho = [1.0, 1.5]
    return c


def config_for_checkpoint(checkpoint) -> config_dict.ConfigDict:
    """Env config a run was trained with: <run dir>/env_config.json, written by
    train_phonebot_walk.py. Runs without it are v0 (pushes 0.1-0.4, home_v0)."""
    import json
    saved = Path(checkpoint).resolve().parent / "env_config.json"
    if saved.exists():
        return config_dict.ConfigDict(json.loads(saved.read_text()))
    c = default_config()
    c.home_key = "home_v0"
    c.push_config.magnitude_range = [0.1, 0.4]
    c.clock_control.enable = False
    return c


class PhoneBotWalk(mjx_env.MjxEnv):
    def __init__(self, config: config_dict.ConfigDict = default_config(), config_overrides=None):
        super().__init__(config, config_overrides)
        self._variant = self._config.get("variant", "xl430-13")
        if self._variant not in VARIANTS:
            raise ValueError(f"unknown PhoneBot variant: {self._variant}")
        self._reduced = self._variant != "xl430-13"
        self._servo = self._config.get("servo", self._config.xl430)
        self._max_delay_steps = int(self._servo.get("max_delay_steps", 0))
        if self._max_delay_steps not in (0, 1):
            raise ValueError("max_delay_steps must be 0 or 1")
        self._mj_model = mujoco.MjModel.from_xml_path(self.xml_path)
        if self._variant in ("xl430-8", "xl430-8-push"):
            # Restore the actuator and joint limits from the full XL430 model.
            self._mj_model.actuator_ctrllimited[:] = True
            self._mj_model.jnt_actfrclimited[1:] = True
            self._mj_model.jnt_actfrcrange[1:] = [-1.4, 1.4]
        # v5: narrower soles (inner edge only); runs before v5 have no key -> 0
        trim_soles(self._mj_model, float(self._config.get("sole_trim", 0.0)))
        self._mj_model.opt.timestep = self.sim_dt
        self._mj_model.vis.global_.offwidth = 1920
        self._mj_model.vis.global_.offheight = 1080
        self._mjx_model = mjx.put_model(self._mj_model, impl="jax")
        m = self._mj_model

        joints = m.actuator_trnid[:, 0]
        self._nj = m.nu
        cc = self._config.get("clock_control")
        self._clock = bool(cc is not None and cc.enable)
        self._clock_max = float(cc.max_rate) if self._clock else 1.0
        self._qadr = jp.asarray(m.jnt_qposadr[joints])
        self._dadr = jp.asarray(m.jnt_dofadr[joints])
        names = [m.joint(j).name for j in joints]
        expected = ("J02", "J03", "J04", "J05", "J08", "J09", "J10", "J11") if self._reduced else (
            "J01", "J02", "J03", "J04", "J05", "J06", "J07", "J08", "J09", "J10", "J11", "J12", "J13"
        )
        assert tuple(name.split("_")[0] for name in names) == expected, names
        self._init_q = jp.asarray(m.keyframe(self._config.home_key).qpos)
        self._home = self._init_q[self._qadr]
        lowers, uppers = m.jnt_range[joints].T
        self._lowers, self._uppers = jp.asarray(lowers), jp.asarray(uppers)
        c, r = (lowers + uppers) / 2, uppers - lowers
        f = self._config.soft_joint_pos_limit_factor
        self._soft_lowers, self._soft_uppers = jp.asarray(c - r * f / 2), jp.asarray(c + r * f / 2)

        def idx(*keys):
            return jp.asarray([i for i, n in enumerate(names) if any(k in n for k in keys)])

        self._hip_roll = idx("hip_roll")
        self._knee = idx("knee")
        weights = np.ones(self._nj)
        weights[np.asarray(idx("hip_pitch", "knee", "ankle_pitch"))] = 0.5
        self._pose_weights = jp.asarray(weights)
        self._root = m.body("root").id
        self._imu = m.site("imu").id
        self._feet = np.array([m.site(s).id for s in SOLE_SITES])
        self._sole_half_thickness = float(m.geom_size[m.geom("left_sole_col").id][2])
        self._foot_vel_adr = jp.asarray([
            np.arange(m.sensor_adr[m.sensor(f"{s}_global_linvel").id], m.sensor_adr[m.sensor(f"{s}_global_linvel").id] + 3)
            for s in SOLE_SITES])
        self._floor = m.geom("floor").id
        self._contact_adr = jp.asarray([m.sensor_adr[m.sensor(f"{s}_floor_found").id] for s in SOLE_SITES])

    # --- accessors -------------------------------------------------------------
    @property
    def xml_path(self) -> str:
        if self._variant == "pb8-xl430":
            return str(PB8_MODEL)
        if self._variant == "pb8-direct":
            return str(PB8_DIRECT_MODEL)
        if self._variant == "pb8-narrow":
            return str(PB8_NARROW_MODEL)
        return str(REDUCED_WALK_MODEL if self._reduced else WALK_MODEL)

    @property
    def action_size(self) -> int:
        return self._nj + int(self._clock)

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        return self._mjx_model

    def _sensor(self, data, name):
        return mjx_env.get_sensor_data(self._mj_model, data, name)

    def get_gyro(self, data):
        return self._sensor(data, "gyro")

    def get_local_linvel(self, data):
        return self._sensor(data, "local_linvel")

    def get_upvector(self, data):
        return self._sensor(data, "upvector")

    # --- Speed-dependent position-servo model (PhoneBot paper Eq. 1-5) -----------
    def _servo_torque(self, q, qd, qacc, target, p):
        err = target - q
        kp = jp.where(qacc * err < 0, p["rho"] * p["kp"], p["kp"])  # back-driven: stiffer
        tau_m = kp * err - (p["kd_min"] + p["kd"]) * qd
        speed = jp.abs(qd)
        slope = (p["tau_residual"] - p["tau_max"]) / (p["v_max"] - p["v_taper"])
        tau_acc = jp.where(speed <= p["v_taper"], p["tau_max"], p["tau_max"] + slope * (speed - p["v_taper"]))
        tau_acc = jp.clip(tau_acc, 0.0, p["tau_max"])
        brake = p["tau_brake"]
        tau = jp.where(qd >= 0, jp.clip(tau_m, -brake, tau_acc), jp.clip(tau_m, -tau_acc, brake))
        accelerating = tau_m * qd > 0
        tau = jp.where(accelerating & (speed > p["v_max"]), -jp.sign(qd) * brake, tau)
        limit = jp.where(accelerating, tau_acc, brake)  # directional limit, for the utilization cost
        return tau, limit

    def _physics(self, data, target, p):
        def substep(carry, _):
            data, _, _ = carry
            q, qd, qacc = data.qpos[self._qadr], data.qvel[self._dadr], data.qacc[self._dadr]
            tau, limit = self._servo_torque(q, qd, qacc, target, p)
            data = mjx.step(self._mjx_model, data.replace(ctrl=tau))
            return (data, tau, limit), None

        zeros = jp.zeros(self._nj)
        (data, tau, limit), _ = jax.lax.scan(substep, (data, zeros, zeros), None, length=self.n_substeps)
        return data, tau, limit

    # --- episode sampling --------------------------------------------------------
    def _sample_command(self, rng):
        k1, k2, k3, k4 = jax.random.split(rng, 4)
        c = self._config
        cmd = jp.hstack([
            jax.random.uniform(k1, minval=c.lin_vel_x[0], maxval=c.lin_vel_x[1]),
            jax.random.uniform(k2, minval=c.lin_vel_y[0], maxval=c.lin_vel_y[1]),
            jax.random.uniform(k3, minval=c.ang_vel_yaw[0], maxval=c.ang_vel_yaw[1]),
        ])
        return jp.where(jax.random.bernoulli(k4, 0.1), jp.zeros(3), cmd)

    def _sample_episode(self, rng):
        """Everything that changes per episode (reset() and the in-step auto-reset)."""
        c, x, r = self._config, self._servo, self._config.randomize
        keys = jax.random.split(rng, 10)
        n = self._nj

        def factor(key, rng_range):
            u = jax.random.uniform(key, (n,), minval=rng_range[0], maxval=rng_range[1])
            return jp.where(r.enable, u, 1.0)

        kp, tau, brk, rho = (factor(keys[i], rr) for i, rr in enumerate((r.kp, r.tau, r.breakpoints, r.rho)))
        actuator = {
            "kp": x.kp * kp, "kd": x.kd * kp, "kd_min": x.kd_min * brk, "rho": x.rho * rho,
            "tau_max": x.tau_max * tau, "tau_residual": x.tau_residual * tau,
            "tau_brake": x.tau_brake * (tau if self._variant == "sts3215-8" else jp.ones(n)),
            "v_taper": x.v_taper * brk, "v_max": x.v_max * brk,
        }
        gait_freq = jax.random.uniform(keys[4], minval=c.gait_frequency[0], maxval=c.gait_frequency[1])
        push_interval = jax.random.uniform(keys[5], minval=c.push_config.interval_range[0],
                                           maxval=c.push_config.interval_range[1])
        info = {
            "command": self._sample_command(keys[6]),
            "actuator": actuator,
            "offset": jax.random.uniform(keys[7], (n,), minval=-x.offset, maxval=x.offset),
            "backlash": jax.random.uniform(keys[8], (n,), minval=x.backlash[0], maxval=x.backlash[1]),
            "phase_dt": 2 * jp.pi * self.dt * gait_freq,
            "phase": jp.array([0.0, jp.pi]),  # right, left
            "push_interval_steps": jp.round(push_interval / self.dt).astype(jp.int32),
            "push_step": jp.int32(0),
            "since_push": jp.int32(100_000),  # control steps since the last push
            "step": jp.int32(0),
            "last_act": jp.zeros(n),
            "tau": jp.zeros(n),
            "feet_air_time": jp.zeros(2),
            "last_contact": jp.zeros(2, dtype=bool),
            "swing_peak": jp.zeros(2),
        }
        if self._max_delay_steps:
            delayed = jax.random.bernoulli(keys[9], 0.5) & r.enable
            info.update(delayed=delayed, last_target=self._home)
        return info

    # --- reset / step --------------------------------------------------------------
    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, k_xy, k_yaw, k_q, k_v, k_ep = jax.random.split(rng, 6)
        qpos = self._init_q
        qpos = qpos.at[0:2].add(jax.random.uniform(k_xy, (2,), minval=-0.5, maxval=0.5))
        yaw = jax.random.uniform(k_yaw, (1,), minval=-jp.pi, maxval=jp.pi)
        qpos = qpos.at[3:7].set(math.quat_mul(qpos[3:7], math.axis_angle_to_quat(jp.array([0.0, 0, 1]), yaw)))
        qpos = qpos.at[self._qadr].add(jax.random.uniform(k_q, (self._nj,), minval=-0.05, maxval=0.05))
        qvel = jp.zeros(self._mjx_model.nv).at[0:6].set(
            jax.random.uniform(k_v, (6,), minval=-0.2, maxval=0.2))
        data = mjx_env.make_data(self._mj_model, qpos=qpos, qvel=qvel, impl="jax")
        data = mjx.forward(self._mjx_model, data)

        info = {"rng": rng, **self._sample_episode(k_ep)}
        metrics = {f"reward/{k}": jp.zeros(()) for k in self._config.reward_config.scales.keys()}
        metrics["swing_peak"] = jp.zeros(())
        contact = data.sensordata[self._contact_adr] > 0
        obs = self._get_obs(data, info, contact)
        return mjx_env.State(data, obs, jp.zeros(()), jp.zeros(()), metrics, info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        info = dict(state.info)
        info["rng"], k_theta, k_mag, k_cmd, k_ep = jax.random.split(info["rng"], 5)

        # Push: a velocity kick on the base every push_interval_steps.
        pc = self._config.push_config
        theta = jax.random.uniform(k_theta, maxval=2 * jp.pi)
        magnitude = jax.random.uniform(k_mag, minval=pc.magnitude_range[0], maxval=pc.magnitude_range[1])
        magnitude = magnitude * info.get("push_scale", 1.0)  # eval_push_sweep.py only; training has no key
        kick = jp.array([jp.cos(theta), jp.sin(theta)]) * magnitude
        pushed = (jp.mod(info["push_step"] + 1, info["push_interval_steps"]) == 0) & pc.enable
        kick *= pushed
        info["since_push"] = jp.where(pushed, 0, jp.minimum(info["since_push"] + 1, 100_000))
        data = state.data.replace(qvel=state.data.qvel.at[:2].add(kick))

        joint_act = action[:self._nj]
        clock = action[self._nj] if self._clock else jp.zeros(())
        target = self._home + joint_act * self._config.action_scale + info["offset"]
        target = jp.clip(target, self._lowers, self._uppers)
        applied = target
        if self._max_delay_steps:
            applied = jp.where(info["delayed"], info["last_target"], target)
            info["last_target"] = target
        data, tau, limit = self._physics(data, applied, info["actuator"])
        info["tau"] = tau

        contact = data.sensordata[self._contact_adr] > 0
        contact_filt = contact | info["last_contact"]
        first_contact = (info["feet_air_time"] > 0.0) * contact_filt
        info["feet_air_time"] = info["feet_air_time"] + self.dt
        foot_z = data.site_xpos[self._feet][:, 2] - self._sole_half_thickness
        info["swing_peak"] = jp.maximum(info["swing_peak"], foot_z)

        done = self._get_termination(data)
        rewards = self._get_reward(data, joint_act, info, done, first_contact, contact, tau, limit, foot_z)
        rewards["clock_rate"] = clock ** 2
        scales = self._config.reward_config.scales
        # .get: configs saved by older runs lack the newer terms (eval only)
        rewards = {k: v * scales.get(k, 0.0) for k, v in rewards.items()}
        # Push grace window (v3): let the recovery step break gait shape and posture.
        grace = info["since_push"] * self.dt < pc.get("grace_seconds", 0.0)
        for k in self._config.reward_config.get("grace_terms", ()):
            rewards[k] = jp.where(grace, 0.0, rewards[k])
        reward = jp.clip(sum(rewards.values()) * self.dt, 0.0, 10000.0)

        # Advance per-step bookkeeping.
        info["push_step"] = info["push_step"] + 1
        info["step"] = info["step"] + 1
        phase = info["phase"] + info["phase_dt"] * self._clock_max ** clock
        info["phase"] = jp.fmod(phase + jp.pi, 2 * jp.pi) - jp.pi
        info["last_act"] = joint_act
        info["command"] = jp.where(info["step"] > 500, self._sample_command(k_cmd), info["command"])
        info["step"] = jp.where(info["step"] > 500, 0, info["step"])
        info["feet_air_time"] = info["feet_air_time"] * ~contact
        info["last_contact"] = contact
        info["swing_peak"] = info["swing_peak"] * ~contact

        # The Brax wrapper restores cached first-step data on done but keeps info,
        # so start a fresh episode's commands/actuator sample here.
        fresh = self._sample_episode(k_ep)
        for k, v in fresh.items():
            info[k] = jax.tree.map(lambda a, b: jp.where(done, a, b), v, info[k])

        obs = self._get_obs(data, info, contact)
        metrics = dict(state.metrics)
        for k, v in rewards.items():
            if f"reward/{k}" in metrics:  # older configs lack newer terms; keep the pytree fixed
                metrics[f"reward/{k}"] = v
        metrics["swing_peak"] = jp.mean(info["swing_peak"])
        return state.replace(data=data, obs=obs, reward=reward, done=done.astype(reward.dtype),
                             metrics=metrics, info=info)

    def _get_termination(self, data):
        upright = self.get_upvector(data)[2]
        bad = jp.isnan(data.qpos).any() | jp.isnan(data.qvel).any()
        return (upright < self._config.min_upright) | (data.qpos[2] < self._config.min_height) | bad

    # --- observations (paper Table V) -------------------------------------------
    def _moving(self, command):
        return jp.linalg.norm(command) > self._config.command_deadzone

    def _get_obs(self, data, info, contact):
        nc = self._config.noise_config
        info["rng"], *keys = jax.random.split(info["rng"], 6)

        def noisy(x, key, scale):
            return x + (2 * jax.random.uniform(key, x.shape) - 1) * nc.level * scale

        gyro = self.get_gyro(data)
        gravity = data.site_xmat[self._imu].T @ jp.array([0.0, 0, -1])
        linvel = self.get_local_linvel(data)
        q = data.qpos[self._qadr]
        qd = data.qvel[self._dadr]
        # Encoder backlash (Eq. 6): load-dependent shift of the measured angle.
        q_seen = q + 0.5 * info["backlash"] * jp.tanh(info["tau"] / self._servo.backlash_alpha)
        phase = jp.where(self._moving(info["command"]), info["phase"], jp.pi)
        state = jp.hstack([
            noisy(gyro, keys[0], nc.scales.gyro),                 # 3
            noisy(gravity, keys[1], nc.scales.gravity),           # 3
            info["command"],                                      # 3
            noisy(q_seen, keys[2], nc.scales.joint_pos) - self._home,  # 13
            noisy(qd, keys[3], nc.scales.joint_vel),              # 13
            info["last_act"],                                     # 13
            jp.cos(phase), jp.sin(phase),                         # 4
        ])
        privileged = jp.hstack([
            state,
            noisy(linvel, keys[4], nc.scales.linvel),             # 3
            gyro,                                                 # 3
            self._sensor(data, "accelerometer"),                  # 3
            gravity,                                              # 3
            linvel,                                               # 3
            self._sensor(data, "global_angvel"),                  # 3
            q - self._home,                                       # 13
            qd,                                                   # 13
            data.qpos[2],                                         # 1
            info["tau"],                                          # 13
            contact,                                              # 2
            data.sensordata[self._foot_vel_adr][:, :2].ravel(),   # 4 (xy)
            data.sensordata[self._foot_vel_adr][:, 2],            # 2 (z) -> foot velocity total 6
            info["feet_air_time"],                                # 2
        ])
        return {"state": state, "privileged_state": privileged}

    # --- rewards (paper Table VI) -----------------------------------------------
    def _get_reward(self, data, action, info, done, first_contact, contact, tau, limit, foot_z):
        rc = self._config.reward_config
        cmd = info["command"]
        moving = self._moving(cmd)
        linvel = self.get_local_linvel(data)
        gyro = self.get_gyro(data)
        global_linvel = self._sensor(data, "global_linvel")
        global_angvel = self._sensor(data, "global_angvel")
        up = self.get_upvector(data)
        q = data.qpos[self._qadr]
        qd = data.qvel[self._dadr]
        qacc = data.qacc[self._dadr]
        dev = q - self._home
        feet_vel = data.sensordata[self._foot_vel_adr]
        feet_vxy2 = jp.sum(feet_vel[:, :2] ** 2, axis=-1)
        h = rc.swing_height
        # Swing half of each cycle: z* rises and falls once; stance half: z* = 0.
        z_star = h * jp.maximum(0.0, -jp.sin(info["phase"]))
        foot_zaxis = data.site_xmat[self._feet][:, :, 2]
        left_axis = data.site_xmat[self._imu].reshape(3, 3)[:, 1]  # IMU +y = robot left
        feet_pos = data.site_xpos[self._feet]  # right, left
        lateral = jp.dot(feet_pos[1] - feet_pos[0], left_axis)  # < 0 = legs crossed
        con = data.contact
        legs = (con.geom[:, 0] != self._floor) & (con.geom[:, 1] != self._floor)
        utilization = jp.abs(tau) / jp.maximum(limit, 1e-3)

        return {
            "tracking_lin_vel": jp.exp(-jp.sum((cmd[:2] - linvel[:2]) ** 2) / rc.tracking_sigma),
            "tracking_ang_vel": jp.exp(-((cmd[2] - gyro[2]) ** 2) / rc.tracking_sigma),
            "alive": jp.array(1.0),
            "lin_vel_z": global_linvel[2] ** 2,
            "ang_vel_xy": jp.sum(global_angvel[:2] ** 2),
            "orientation": jp.sum(up[:2] ** 2),
            "torque_l1": jp.sum(jp.abs(tau)),
            "torque_l2": jp.mean(tau ** 2),
            "torque_utilization": jp.mean(jp.clip((utilization - 0.8) / 0.2, 0.0, 1.0) ** 2),
            "action_rate": jp.sum((action - info["last_act"]) ** 2),
            "joint_acc": jp.sum(qacc ** 2),
            "joint_vel": jp.sum(qd ** 2),
            "dof_pos_limits": jp.sum(jp.clip(self._soft_lowers - q, 0.0) + jp.clip(q - self._soft_uppers, 0.0)),
            "pose": jp.sum(self._pose_weights * dev ** 2),
            "hip_roll_deviation": jp.sum(jp.abs(dev[self._hip_roll])) * (jp.abs(cmd[1]) < 0.1),
            "knee_deviation": jp.sum(jp.abs(dev[self._knee])),
            "stand_still": jp.sum(jp.abs(dev)) * ~moving,
            "feet_air_time": jp.sum(jp.clip(info["feet_air_time"] - 0.2, 0.0, 0.3) * first_contact) * moving,
            "feet_phase": jp.exp(-jp.sum((foot_z - z_star) ** 2) / rc.phase_sigma) * moving,
            "feet_clearance": jp.sum(jp.abs(foot_z - h) * jp.sqrt(jp.sqrt(feet_vxy2))) * moving,
            "feet_height": jp.sum((info["swing_peak"] / h - 1.0) ** 2 * first_contact) * moving,
            "feet_parallel": jp.sum(foot_zaxis[:, :2] ** 2),
            "feet_slip": jp.sum(feet_vxy2 * contact),
            "feet_distance": jp.clip(rc.get("min_feet_lateral", 0.08) - lateral, 0.0),
            "self_collision": jp.sum(legs & (con.dist < 0)).astype(float),
        }
