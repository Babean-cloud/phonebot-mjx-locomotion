"""Build and verify a free-standing PhoneBot baseline with temporary joint PD control."""

import argparse
import copy
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


HERE = Path(__file__).resolve().parent
MASS_MODEL = HERE / "phonebot_mass_estimate.xml"
CAD_MODEL = HERE / "phonebot_collision_visual.xml"


def build_scene(visual):
    xml = ET.parse(MASS_MODEL).getroot()
    xml.set("model", "phonebot_stand_visual" if visual else "phonebot_stand")
    xml.insert(0, ET.Comment(
        " Virtual standing baseline. Estimated masses, unmeasured sole friction and "
        " tuned PD gains. Torque cap is a test assumption, not the identified XL430 model. "
    ))
    xml.find("option").attrib.update(
        gravity="0 0 -9.81", timestep=".002", integrator="implicitfast", cone="pyramidal",
    )
    world = xml.find("worldbody")
    floor = world.find("geom[@name='floor']")
    base = world.find("body[@name='root']")
    base.set("pos", f"0 0 {-float(floor.get('pos').split()[2]):.16g}")
    floor.set("pos", "0 0 0")
    base.insert(0, ET.Element("freejoint", name="floating_base"))
    for pair in xml.findall("./contact/pair[@geom1='floor']"):
        pair.set("friction", ".8 .8 .005 .0001 .0001")
    actuators = ET.SubElement(xml, "actuator")
    for joint in sorted(xml.findall(".//body/joint"), key=lambda element: element.get("name")):
        name = joint.get("name")
        ET.SubElement(
            actuators, "position", name=name, joint=name, ctrlrange=joint.get("range"),
            kp="12", kv=".7", forcerange="-.9 .9",
        )
    if visual:
        cad = ET.parse(CAD_MODEL).getroot()
        xml.find("compiler").set("meshdir", "../meshes")
        xml.insert(2, copy.deepcopy(cad.find("asset")))
        by_name = {b.get("name"): b for b in world.findall(".//body")}
        for source in cad.findall(".//body"):
            target = by_name[source.get("name")]
            for geom in source.findall("geom[@group='2']"):
                target.append(copy.deepcopy(geom))
        for geom in world.findall(".//geom[@group='1']"):
            geom.set("rgba", geom.get("rgba").rsplit(" ", maxsplit=1)[0] + " .38")
    ET.indent(xml, space="  ")
    return ET.tostring(xml, encoding="unicode") + "\n"


def entity_id(model, kind, label):
    index = mujoco.mj_name2id(model, kind, label)
    if index < 0:
        raise ValueError(f"Missing {label}")
    return index


def test_standing(model):
    assert (model.nq, model.nv, model.nu, model.neq) == (20, 19, 13, 0)
    assert model.npair == 186
    base = entity_id(model, mujoco.mjtObj.mjOBJ_BODY, "root")
    floor = entity_id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    soles = {
        entity_id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_sole_col")
        for side in ("left", "right")
    }
    data = mujoco.MjData(model)
    dt = model.opt.timestep
    warmup = round(4 / dt)
    end = round(10 / dt)
    for kick in ((0.0, 0.0), (.05, -.04)):
        mujoco.mj_resetData(model, data)
        measurements = []
        peak_torque = 0.0
        force = np.zeros(6)
        for step in range(end):
            if step == warmup:
                # Give the free base a one-time horizontal velocity change.
                data.qvel[:2] += kick
            mujoco.mj_step(model, data)
            assert np.all(np.isfinite(data.qpos))
            tilt = np.degrees(np.arccos(np.clip(data.xmat[base, 8], -1, 1)))
            peak_torque = max(peak_torque, np.max(np.abs(data.actuator_force)))
            normal_load, supporting_feet, self_contacts = 0.0, set(), 0
            for i in range(data.ncon):
                contact = data.contact[i]
                pair = {contact.geom1, contact.geom2}
                if floor in pair:
                    supporting_feet.update(pair & soles)
                    mujoco.mj_contactForce(model, data, i, force)
                    normal_load += force[0]
                else:
                    self_contacts += 1
            measurements.append((*data.qpos[:3], tilt, normal_load, len(supporting_feet), self_contacts))
        result = np.asarray(measurements)
        last = result[-round(1 / dt):]
        horizontal_drift_mm = np.sqrt(np.sum((result[-1, :2] - result[warmup - 1, :2])**2)) * 1000
        weight = model.body_mass.sum() * -model.opt.gravity[2]
        assert result[:, 2].min() > .285 and result[:, 3].max() < 3.0
        assert np.all(last[:, 5] == 2) and not np.any(result[:, 6])
        assert abs(last[:, 4].mean() - weight) / weight < .03
        assert horizontal_drift_mm < 10 and peak_torque < .9
        print(
            f"kick={kick} m/s, minimum base height={result[:, 2].min():.4f} m, "
            f"peak tilt={result[:, 3].max():.2f} deg, settled tilt={last[-1, 3]:.2f} deg, "
            f"horizontal drift={horizontal_drift_mm:.2f} mm, "
            f"last-second vertical reaction={last[:, 4].mean():.2f} N (weight={weight:.2f} N), "
            f"peak actuator torque={peak_torque:.3f} N m",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visual", action="store_true", help="Overlay the robot's full CAD appearance")
    args = parser.parse_args()
    scene = build_scene(args.visual)
    if args.visual:
        # Load referenced STL assets with an absolute mesh path for the in-memory validation.
        validation = ET.fromstring(scene)
        validation.find("compiler").set("meshdir", (HERE.parent / "meshes").as_posix())
        model = mujoco.MjModel.from_xml_string(ET.tostring(validation, encoding="unicode"))
    else:
        model = mujoco.MjModel.from_xml_string(scene)
    assert model.nmesh == (509 if args.visual else 0)
    test_standing(model)
    path = HERE / ("phonebot_stand_visual.xml" if args.visual else "phonebot_stand.xml")
    path.write_text(scene, encoding="utf-8")
    mujoco.MjModel.from_xml_path(str(path))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
