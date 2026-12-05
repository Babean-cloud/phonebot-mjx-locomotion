"""Build two PhoneBot collision-check scenes from the corrected URDF."""

from itertools import combinations, product
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


HERE = Path(__file__).resolve().parent
URDF = HERE.parent / "urdf" / "phonebot.urdf"
LEFT = ("hipbracket_1", "none_285", "upperleglink", "lowerleglink", "none_258", "foot")
RIGHT = ("hipbracket", "none_183", "upperleglink_1", "lowerleglink_1", "none_156", "foot_1")
LEG_PARTS = ("hip_bracket", "hip_servo", "thigh", "shin", "ankle_servo", "sole")
PART_MESHES = (
    ("HipBracket",),
    ("NONE*", "MotorConnection", "IdlerServoBracket"),
    ("UpperLegLink",),
    ("LowerLegLink",),
    ("NONE*", "MotorConnection", "IdlerServoBracket"),
    ("Foot",),
)
TORSO_PARTS = {
    "torso_base": ("TorsoBase",),
    "phone_mount": ("PhoneMount",),
    "phone": ("Phone",),
    "electronics": ("ElectronicsFrame",),
}


def vec(values):
    return " ".join(f"{float(value):.16g}" for value in values)


def name(model, kind, index):
    return mujoco.mj_id2name(model, kind, int(index))


def zero_pose(model):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return data


def visual_points(model):
    """Index the CAD vertices in world coordinates at the URDF zero pose."""
    data = zero_pose(model)
    by_link_and_mesh = {}
    for geom_id, mesh_id in enumerate(model.geom_dataid):
        if mesh_id < 0 or model.geom_contype[geom_id]:
            continue
        link = name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[geom_id])
        mesh = name(model, mujoco.mjtObj.mjOBJ_MESH, mesh_id)
        start = model.mesh_vertadr[mesh_id]
        vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh_id]]
        rotation = data.geom_xmat[geom_id].reshape(3, 3)
        world = np.einsum("ij,nj->ni", rotation, vertices) + data.geom_xpos[geom_id]
        by_link_and_mesh.setdefault((link, mesh), []).append(world)
    return by_link_and_mesh


def part_vertices(points, link, mesh_names):
    matching = [
        vertices for (owner, mesh), instances in points.items() if owner == link
        and (mesh in mesh_names or ("NONE*" in mesh_names and mesh.startswith("NONE")))
        for vertices in instances
    ]
    if not matching:
        raise ValueError(f"No CAD mesh matched {link}: {mesh_names}")
    return np.concatenate(matching)


def bounds(vertices, sole=False):
    if sole:
        # Fit only the bottom footprint, excluding the ankle bracket above it.
        vertices = vertices[vertices[:, 2] < vertices[:, 2].min() + 0.003]
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    if sole:
        high[2] = low[2] + 0.006
    return low, high


def leg_boxes(vertices, part):
    if part != "hip_bracket":
        return [(part, *bounds(vertices, sole=part == "sole"))]
    # The bracket is forked in Y. A single box filled the opening and
    # reported false hits against the thigh at the squat and step poses.
    low, high = bounds(vertices)
    mid = (low[1] + high[1]) / 2
    edges = (low[1], mid - .028, mid + .028, high[1])
    boxes = []
    for region, start, stop in zip(("rear", "middle", "front"), edges, edges[1:]):
        section = vertices[(vertices[:, 1] >= start - .001) & (vertices[:, 1] <= stop + .001)]
        section_low, section_high = bounds(section)
        section_low[1], section_high[1] = start, stop
        boxes.append((f"{part}_{region}", section_low, section_high))
    return boxes


def preserve_precision(xml, model):
    """Restore parameters rounded by MjSpec.to_xml's human-readable writer."""
    for body in xml.findall(".//body"):
        index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body.get("name"))
        body.set("pos", vec(model.body_pos[index]))
        body.set("quat", vec(model.body_quat[index]))
        inertia = body.find("inertial")
        if inertia is not None:
            inertia.set("pos", vec(model.body_ipos[index]))
            inertia.set("quat", vec(model.body_iquat[index]))
            inertia.set("mass", f"{model.body_mass[index]:.16g}")
            inertia.set("diaginertia", vec(model.body_inertia[index]))
    for joint in xml.findall(".//joint"):
        index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint.get("name"))
        joint.set("pos", vec(model.jnt_pos[index]))
        joint.set("axis", vec(model.jnt_axis[index]))
        joint.set("range", vec(model.jnt_range[index]))


def add_box(xml, model, data, link, geom_name, low, high, color):
    body = xml.find(f".//body[@name='{link}']")
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, link)
    center = (low + high) / 2
    rotation = data.xmat[body_id].reshape(3, 3)
    local = np.einsum("ji,j->i", rotation, center - data.xpos[body_id])
    local_quat = data.xquat[body_id] * np.array([1, -1, -1, -1])
    ET.SubElement(
        body, "geom", name=geom_name, type="box", pos=vec(local), quat=vec(local_quat),
        size=vec((high - low) / 2), rgba=color, group="1",
        mass="0", contype="0", conaffinity="0",
    )


def add_contacts(xml, legs, torso, pelvis):
    contacts = ET.SubElement(xml, "contact")
    sides = list(legs.values())
    left, right = ([geom for segment in side for geom in segment] for side in sides)
    self_pairs = list(product(left, right))
    for side in sides:
        # Adjacent boxes may overlap at actual joint interfaces.
        for i, j in combinations(range(len(side)), 2):
            if j - i >= 2:
                self_pairs.extend(product(side[i], side[j]))
        self_pairs.extend(product(pelvis, [geom for segment in side[1:] for geom in segment]))
        self_pairs.extend(product(torso, [geom for segment in side for geom in segment]))
    for first, second in self_pairs:
        ET.SubElement(contacts, "pair", geom1=first, geom2=second, condim="1")
    for side in sides:
        ET.SubElement(contacts, "pair", geom1="floor", geom2=side[-1][0], condim="3")


def build():
    fused = mujoco.MjModel.from_xml_path(str(URDF))
    points = visual_points(fused)
    spec = mujoco.MjSpec.from_file(str(URDF))
    spec.compiler.fusestatic = False
    model = spec.compile()
    data = zero_pose(model)
    xml = ET.fromstring(spec.to_xml())
    preserve_precision(xml, model)
    xml.insert(0, ET.Comment(
        " Fixed-base, zero-gravity collision check. CAD inertials are uncalibrated. "
        " Primitive envelopes and contact pairs require CAD validation before training. "
    ))
    world = xml.find("worldbody")
    for parent in world.iter():
        for old in parent.findall("geom"):
            if old.get("name") in {"foot_contact", "foot_1_contact"}:
                parent.remove(old)
            else:
                old.set("group", "2")
                old.set("contype", "0")
                old.set("conaffinity", "0")

    legs = {}
    sole_heights = []
    for side, chain, color in (("left", LEFT, ".27 .63 .94 1"), ("right", RIGHT, ".95 .54 .24 1")):
        legs[side] = []
        for link, part, meshes in zip(chain, LEG_PARTS, PART_MESHES):
            segment = []
            for label, low, high in leg_boxes(part_vertices(points, link, meshes), part):
                geom_name = f"{side}_{label}_col"
                segment.append(geom_name)
                add_box(xml, model, data, link, geom_name, low, high, color)
                if part == "sole":
                    sole_heights.append(low[2])
            legs[side].append(segment)

    pelvis = []
    for mesh in ("PelvisTop", "PelvisBottom"):
        low, high = bounds(part_vertices(points, "world", (mesh,)))
        geom_name = f"{mesh.lower()}_col"
        pelvis.append(geom_name)
        add_box(xml, model, data, "root", geom_name, low, high, ".65 .70 .74 1")
    torso = []
    for part, meshes in TORSO_PARTS.items():
        low, high = bounds(part_vertices(points, "torsobase", meshes))
        geom_name = f"{part}_col"
        torso.append(geom_name)
        add_box(xml, model, data, "torsobase", geom_name, low, high, ".42 .78 .50 1")
    ET.SubElement(
        world, "geom", name="floor", type="plane", size=".51 .51 .02",
        pos=vec((0, 0, min(sole_heights) - 0.0005)), rgba=".20 .24 .30 1",
        contype="0", conaffinity="0",
    )
    add_contacts(xml, legs, torso, pelvis)
    return xml, model


def write_scene(xml, path):
    ET.indent(xml, space="  ")
    path.write_text(ET.tostring(xml, encoding="unicode") + "\n", encoding="utf-8")


def main():
    xml, original = build()
    xml.set("model", "phonebot_collision_visual")
    for geom in xml.findall(".//geom[@group='1']"):
        geom.set("rgba", geom.get("rgba").rsplit(" ", 1)[0] + " .38")
    visual_path = HERE / "phonebot_collision_visual.xml"
    write_scene(xml, visual_path)

    xml.set("model", "phonebot_collision")
    compiler = xml.find("compiler")
    compiler.attrib.pop("meshdir", None)
    xml.remove(xml.find("asset"))
    for parent in xml.find("worldbody").iter():
        for geom in parent.findall("geom[@group='2']"):
            parent.remove(geom)
        for geom in parent.findall("geom[@group='1']"):
            geom.set("rgba", geom.get("rgba").rsplit(" ", 1)[0] + " 1")
    collision_path = HERE / "phonebot_collision.xml"
    write_scene(xml, collision_path)

    for path in (collision_path, visual_path):
        model = mujoco.MjModel.from_xml_path(str(path))
        assert model.njnt == 13 and model.nq == 13 and model.nu == 0
        for field in ("jnt_range", "jnt_axis", "body_pos", "body_quat", "body_mass", "body_inertia"):
            np.testing.assert_allclose(getattr(model, field), getattr(original, field), atol=1e-12, rtol=0)
        print(f"{path.name}: {model.njnt} joints, {model.ngeom} geoms, "
              f"{model.nmesh} meshes, {model.npair} explicit pairs")


if __name__ == "__main__":
    main()
