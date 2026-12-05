"""Compare torque limits, rotor inertia and dry friction on the PhoneBot right knee."""

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


MASS_MODEL = Path(__file__).resolve().with_name("phonebot_mass_estimate.xml")
JOINT = "J04_right_knee_pitch"
KP = 12.0  # N m / rad
KD = 0.7  # N m s / rad
DT = 0.001  # s
# PhoneBot arXiv:2610.08737v1, equations (4)-(5) and Table IV.
XL430_ACCEL_TORQUE = 0.93  # N m
XL430_TAPER_SPEED = 2.0  # rad/s
XL430_NO_LOAD_SPEED = 5.97  # rad/s
XL430_RESIDUAL_TORQUE = 0.08  # N m
XL430_BRAKE_TORQUE = 1.4  # N m
XL430_ARMATURE = 0.0083  # kg m^2, reflected to the joint
XL430_FRICTIONLOSS = 0.069  # N m, dry friction at the joint


def make_fixture(armature=0.0, frictionloss=0.0):
    source = mujoco.MjModel.from_xml_path(str(MASS_MODEL))
    state = mujoco.MjData(source)
    mujoco.mj_forward(source, state)
    child_id = source.joint(JOINT).bodyid.item()
    child_name = mujoco.mj_id2name(source, mujoco.mjtObj.mjOBJ_BODY, child_id)
    source_xml = ET.parse(MASS_MODEL).getroot()
    leg = source_xml.find(f".//body[@name='{child_name}']")

    # Hold the thigh and downstream joint angles fixed, while retaining every
    # downstream body's mass and inertia. Remove the floor and turn off gravity.
    for body in leg.iter("body"):
        for geom in body.findall("geom"):
            body.remove(geom)
        for joint in body.findall("joint"):
            if joint.get("name") == JOINT:
                joint.attrib.pop("actuatorfrcrange", None)
                joint.set("armature", str(armature))
                joint.set("frictionloss", str(frictionloss))
            else:
                body.remove(joint)
    leg.set("pos", " ".join(map(str, state.xpos[child_id])))
    leg.set("quat", " ".join(map(str, state.xquat[child_id])))
    fixture = ET.Element("mujoco", model="phonebot_knee_fixture")
    ET.SubElement(fixture, "compiler", angle="radian")
    ET.SubElement(fixture, "option", gravity="0 0 0", timestep=str(DT))
    ET.SubElement(fixture, "worldbody").append(leg)
    model = mujoco.MjModel.from_xml_string(ET.tostring(fixture, encoding="unicode"))
    assert model.nq == model.nv == model.njnt == 1
    return model


def joint_inertia(model):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    mass_matrix = np.zeros((1, 1))
    mujoco.mj_fullM(model, data, mass_matrix)
    return mass_matrix.item()


def xl430_envelope(requested, velocity):
    speed = abs(velocity)
    if speed > XL430_NO_LOAD_SPEED and requested * velocity > 0:
        return -np.copysign(XL430_BRAKE_TORQUE, velocity)

    acceleration_limit = np.interp(
        speed,
        (XL430_TAPER_SPEED, XL430_NO_LOAD_SPEED),
        (XL430_ACCEL_TORQUE, XL430_RESIDUAL_TORQUE),
    )
    if velocity >= 0:
        return np.clip(requested, -XL430_BRAKE_TORQUE, acceleration_limit)
    return np.clip(requested, -acceleration_limit, XL430_BRAKE_TORQUE)


def step_response(model, target, apply_torque):
    data = mujoco.MjData(model)
    samples = []
    for _ in range(round(1.5 / DT)):
        time = data.time
        angle = data.qpos[0]
        velocity = data.qvel[0]
        requested = KP * (target - angle) - KD * velocity
        applied = apply_torque(requested, velocity)
        data.qfrc_applied[0] = applied
        mujoco.mj_step(model, data)
        samples.append((time, angle, requested, applied, velocity, data.qacc[0], data.qfrc_constraint[0]))
    return np.asarray(samples)


def report(label, samples, target):
    time, angle, requested, applied, velocity, acceleration, _ = samples.T
    reached = np.flatnonzero(angle >= .9 * target)
    clipped_ms = np.count_nonzero(abs(requested - applied) > 1e-9) * DT * 1000
    t90 = f"{time[reached[0]] * 1000:.0f} ms" if reached.size else "not reached"
    print(
        f"{label:20} first requested/applied: {requested[0]:.2f}/{applied[0]:.2f} N m"
        f" | first accel: {acceleration[0]:.1f} rad/s^2"
        f" | time to 90%: {t90}"
        f" | clipping: {clipped_ms:.0f} ms"
        f" | peak speed: {abs(velocity).max():.3f} rad/s"
        f" | angle at {time[-1]:.3f} s: {np.rad2deg(angle[-1]):.3f} deg"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step-deg", type=float, default=45, help="Positive target step in degrees")
    parser.add_argument("--limit-nm", type=float, default=.9, help="Test torque cap in N m")
    parser.add_argument("--armature", type=float, default=XL430_ARMATURE, help="Reflected rotor inertia in kg m^2")
    parser.add_argument("--frictionloss", type=float, default=XL430_FRICTIONLOSS, help="Joint dry friction in N m")
    parser.add_argument("--trace-ms", type=int, nargs="+", default=[], help="Print samples at these milliseconds")
    args = parser.parse_args()
    if not 0 < args.step_deg <= 80 or not np.isfinite(args.limit_nm) or args.limit_nm <= 0:
        parser.error("use 0 < --step-deg <= 80 and a positive finite --limit-nm")
    if not np.isfinite(args.armature) or args.armature < 0:
        parser.error("--armature must be finite and non-negative")
    if not np.isfinite(args.frictionloss) or args.frictionloss < 0:
        parser.error("--frictionloss must be finite and non-negative")
    if any(not 0 <= ms < 1500 for ms in args.trace_ms):
        parser.error("each --trace-ms sample must be between 0 and 1499")

    model = make_fixture()
    rotor_model = make_fixture(args.armature)
    dry_model = make_fixture(args.armature, args.frictionloss)
    target = np.deg2rad(args.step_deg)
    cases = (
        ("Ideal PD", model, lambda requested, velocity: requested),
        ("Torque cap", model, lambda requested, velocity: np.clip(requested, -args.limit_nm, args.limit_nm)),
        ("XL430 envelope", model, xl430_envelope),
        ("Envelope + armature", rotor_model, xl430_envelope),
        ("Armature + friction", dry_model, xl430_envelope),
    )
    print(f"Same knee and load. Gravity off. Target 0 -> {args.step_deg:g} deg.")
    print(f"Joint inertia: {joint_inertia(model):.6f} -> {joint_inertia(rotor_model):.6f} kg m^2")
    print(f"Dry friction in last case: {args.frictionloss:g} N m.")
    for label, case_model, law in cases:
        samples = step_response(case_model, target, law)
        report(label, samples, target)
        for ms in args.trace_ms:
            _, angle, requested, applied, velocity, _, constraint = samples[ms]
            print(
                f"  {ms:4d} ms | angle {np.rad2deg(angle):7.3f} deg | "
                f"speed {velocity:6.3f} rad/s | requested/applied {requested:.3f}/{applied:.3f} N m"
                f" | constraint torque {constraint:.3f} N m"
            )


if __name__ == "__main__":
    main()
