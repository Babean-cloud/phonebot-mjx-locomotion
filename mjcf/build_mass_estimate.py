"""Estimate PhoneBot link masses and inertia without changing the URDF."""

from collections import defaultdict
from pathlib import Path
import re
import struct
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from build_collision_models import HERE, URDF, vec


PLA_PARTS = {
    "PelvisTop", "PelvisBottom", "HipBracket", "UpperLegLink", "LowerLegLink",
    "MotorConnection", "IdlerServoBracket", "Foot", "TorsoBase", "ElectronicsFrame", "PhoneMount",
}
PLA_DENSITY = 1240  # kg/m^3, nominal solid PLA used for the estimate
PLA_EFFECTIVE_FRACTION = 0.70  # assumed mass fraction of solid CAD, not slicer infill
KNOWN_MASSES = {"XL430": .0572, "Phone": .180, "Battery": .137, "U2D2": .009}
BOARD_MASS_ESTIMATES = {"Power hub": .017, "DC converter": .015, "SBC": .012}
FASTENER_DENSITY = {
    "M2_5_HeatInsert": 8500, "M2_5x12_FlatHead": 7850,
    "M2_5x5_ThreadForming": 7850, "M2x6_SocketHead": 7850, "M3x6_ButtonHead": 7850,
    "_5909K76_Washer": 7850, "_92000A012_M2x5_PanHead": 7850,
    "_92095A456_M2_5x4_ButtonHead": 7850, "_94180A331_M3_HeatInsert": 8500,
    "_98952A108_M3x10_HexStandoff": 8500, "_98952A114_M3x16_HexStandoff": 8500,
}
STL_TRIANGLE = np.dtype([("normal", "<f4", 3), ("points", "<f4", (3, 3)), ("attr", "<u2")])


def read_mesh(name):
    data = (URDF.parent.parent / "meshes" / f"{name}.stl").read_bytes()
    count = struct.unpack_from("<I", data, 80)[0]
    if len(data) != 84 + count * STL_TRIANGLE.itemsize:
        raise ValueError(f"Unexpected binary STL size for {name}")
    return np.frombuffer(data, dtype=STL_TRIANGLE, offset=84)["points"].astype(float)


def pose(origin):
    xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
    angles = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
    quat, mat = np.zeros(4), np.zeros(9)
    mujoco.mju_euler2Quat(quat, angles, "xyz")  # URDF fixed-axis roll, pitch, yaw
    mujoco.mju_quat2Mat(mat, quat)
    return xyz, mat.reshape(3, 3)


def inertia_from_covariance(covariance):
    return np.trace(covariance) * np.eye(3) - covariance


def solid_properties(triangles):
    """Integrate oriented tetrahedra to get volume, centroid and unit-mass inertia."""
    origin = triangles.reshape((-1, 3)).mean(axis=0)
    v = triangles - origin
    weights = np.einsum("ni,ni->n", v[:, 0], np.cross(v[:, 1], v[:, 2])) / 6
    volume = weights.sum()
    if abs(volume) < 1e-15:
        raise ValueError("Expected a nonzero solid volume")
    weights = weights / volume
    sums = v.sum(axis=1)
    mean = np.einsum("n,ni->i", weights, sums) / 4
    second = (
        np.einsum("n,ni,nj->ij", weights, sums, sums)
        + np.einsum("n,nki,nkj->ij", weights, v, v)
    ) / 20
    return abs(volume), origin + mean, inertia_from_covariance(second - np.outer(mean, mean))


def box_properties(points, mass):
    low, high = points.min(axis=0), points.max(axis=0)
    size = high - low
    return mass, (low + high) / 2, mass * inertia_from_covariance(np.diag(size**2 / 12))


def transform(properties, xyz, rotation):
    mass, com, inertia = properties
    return mass, xyz + np.einsum("ij,j->i", rotation, com), np.einsum("ik,kl,jl->ij", rotation, inertia, rotation)


def combine(parts):
    mass = sum(part[0] for part in parts)
    com = sum(m * c for m, c, _ in parts) / mass
    inertia = sum(i + m * inertia_from_covariance(np.outer(c - com, c - com)) for m, c, i in parts)
    return mass, com, inertia


def board_group(mesh):
    if mesh.startswith("ROBOTIS_U2D2_Power_Hub_Board"):
        return "Power hub"
    if mesh.startswith("ROBOTIS_U2D2_1_"):
        return "U2D2"
    if "LM2596" in mesh:
        return "DC converter"
    # This assembly contains a board placeholder. Use its footprint and nominal Radxa mass.
    return "SBC"


def link_components(urdf):
    geometries = {}
    solids = {}
    link_parts = defaultdict(list)
    groups = defaultdict(list)
    totals = defaultdict(float)
    servo_counts = defaultdict(int)

    def add(link, category, properties):
        link_parts[link].append(properties)
        totals[category] += properties[0]

    for link in urdf.findall("link"):
        owner = link.get("name")
        for visual in link.findall("visual"):
            mesh = Path(visual.find("geometry/mesh").get("filename")).stem
            if mesh not in geometries:
                geometries[mesh] = read_mesh(mesh)
            triangles = geometries[mesh]
            xyz, rotation = pose(visual.find("origin"))

            if re.fullmatch(r"NONE(?:_\d+)?", mesh):
                groups[(owner, "XL430", tuple(xyz), tuple(rotation.flat))].append(triangles.reshape((-1, 3)))
                continue
            if mesh in ("Phone", "Zeee_3S_Shorty_Battery"):
                category = "Phone" if mesh == "Phone" else "Battery"
                add(owner, category, transform(box_properties(triangles.reshape((-1, 3)), KNOWN_MASSES[category]), xyz, rotation))
                continue
            if mesh in PLA_PARTS:
                category, density = "PLA", PLA_DENSITY * PLA_EFFECTIVE_FRACTION
            elif mesh in FASTENER_DENSITY:
                category, density = "Fasteners", FASTENER_DENSITY[mesh]
            elif owner == "part_13":
                category, density = "Thrust bearing", 7850
            elif mesh.startswith("DC11_A01"):
                category = "Idler hardware"
                density = 1200 if "CAP" in mesh else 7850
            elif owner == "torsobase":
                world = np.einsum("ij,nj->ni", rotation, triangles.reshape((-1, 3))) + xyz
                groups[(owner, board_group(mesh), (), ())].append(world)
                continue
            else:
                raise ValueError(f"Unclassified mesh {mesh} on link {owner}")
            if mesh not in solids:
                solids[mesh] = solid_properties(triangles)
            volume, local_com, unit_inertia = solids[mesh]
            mass = density * volume
            add(owner, category, transform((mass, local_com, mass * unit_inertia), xyz, rotation))

    for (owner, category, xyz, rotation), points in groups.items():
        vertices = np.concatenate(points)
        # Keep the vendor-sized servo body envelope; mesh fragments share each CAD origin.
        mass = KNOWN_MASSES.get(category, BOARD_MASS_ESTIMATES.get(category))
        properties = box_properties(vertices, mass)
        if category == "XL430":
            assert len(points) in (24, 27), (owner, len(points))
            servo_counts[owner] += 1
            properties = transform(properties, np.array(xyz), np.array(rotation).reshape(3, 3))
        add(owner, category, properties)
    assert sum(servo_counts.values()) == 13
    assert set(totals) == {
        "PLA", "Fasteners", "Idler hardware", "Thrust bearing",
        *KNOWN_MASSES, *BOARD_MASS_ESTIMATES,
    }
    return {link: combine(parts) for link, parts in link_parts.items()}, totals, servo_counts


def write_model(properties):
    base = HERE / "phonebot_collision.xml"
    xml = ET.parse(base).getroot()
    xml.set("model", "phonebot_mass_estimate")
    xml.insert(0, ET.Comment(
        " Unmeasured inertial estimate from the BOM and mesh geometry. "
        " Fixed-base collision scene. See phonebot_mass_budget.md for assumptions. "
    ))
    bodies = xml.findall(".//body")
    assert {b.get("name") for b in bodies} == set(properties)
    for body in bodies:
        mass, center, inertia = properties[body.get("name")]
        body.remove(body.find("inertial"))
        body.insert(0, ET.Element(
            "inertial", mass=f"{mass:.16g}", pos=vec(center),
            fullinertia=vec(inertia[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]),
        ))
    ET.indent(xml, space="  ")
    content = ET.tostring(xml, encoding="unicode") + "\n"
    model = mujoco.MjModel.from_xml_string(content)
    original = mujoco.MjModel.from_xml_path(str(base))
    assert (model.njnt, model.ngeom, model.npair, model.nmesh) == (13, 23, 186, 0)
    for field in ("jnt_range", "jnt_axis", "geom_pos", "geom_size", "pair_geom1", "pair_geom2"):
        np.testing.assert_array_equal(getattr(model, field), getattr(original, field))
    assert np.all(model.body_mass[1:] > 0)
    assert np.all(model.body_inertia[1:] > 0)
    np.testing.assert_allclose(model.body_mass.sum(), sum(m for m, _, _ in properties.values()), atol=1e-10)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.ncon == 0
    output = HERE / "phonebot_mass_estimate.xml"
    output.write_text(content, encoding="utf-8")
    return model, data


def write_budget(urdf, model, data, totals, servo_counts):
    fixed = {
        j.find("child").get("link"): j.find("parent").get("link")
        for j in urdf.findall("joint") if j.get("type") == "fixed"
    }
    def rigid_owner(link):
        while link in fixed:
            link = fixed[link]
        return link

    rigid = defaultdict(list)
    for i in range(1, model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
        rigid[rigid_owner(name)].append(i)
    total = model.body_mass.sum()
    solid_pla = totals["PLA"] / PLA_EFFECTIVE_FRACTION
    com = np.einsum("n,ni->i", model.body_mass, data.xipos) / total
    com_mm = ", ".join(f"{value:.1f}" for value in com * 1000)
    fixed_mass = total - totals["PLA"]
    lines = [
        "# PhoneBot 质量与惯量初估", "",
        f"零位模型总质量 **{total:.3f} kg**，CAD 世界坐标重心为 **({com_mm}) mm**。",
        "这些数值尚未实测。论文的 1.8 kg 用作对照，未用于补齐差额。",
        f"只把 PLA 实体质量系数从 50% 改到 90%，整体估算从 "
        f"{fixed_mass + .5 * solid_pla:.3f} kg 到 {fixed_mass + .9 * solid_pla:.3f} kg。"
        "这只反映这一项假设的敏感性。", "",
        "| 部件 | 质量 (g) | 来源或假设 |", "|---|---:|---|",
    ]
    notes = {
        "XL430": "13 × 57.2 g，ROBOTIS；按 13 个 CAD 壳体包络估算重心和惯量",
        "Phone": "nova 7 标称 180 g，按 CAD 位置建均匀盒",
        "Battery": "Zeee 3S 2200 mAh Shorty 标称 137 g，按 CAD 位置建均匀盒",
        "U2D2": "ROBOTIS 标称 9 g，惯量用 CAD 包络估算",
        "Power hub": "暂估 17 g，采用 CAD 包络",
        "DC converter": "暂估 15 g，采用 CAD 包络",
        "SBC": "暂估 12 g，采用 CAD 板件占位几何",
        "PLA": "STL 实体体积 × 1.24 g/cm³ × 70% 实体质量系数；不是 70% 填充设置",
        "Fasteners": "按 CAD 螺丝、垫圈、铜嵌件和隔柱几何，用钢或黄铜的近似密度",
        "Thrust bearing": "按轴承内部 CAD 零件几何和钢的近似密度",
        "Idler hardware": "从 CAD 估计随动轴承件，盖子按塑料、其余近似钢",
    }
    for category, note in notes.items():
        lines.append(f"| {category} | {totals[category] * 1000:.1f} | {note} |")
    lines.extend([
        "", "目前未计没有明确几何或质量数据的线缆、扎带和手机壳。打印件按 CAD 的 4 个 "
        "IdlerServoBracket 计算，BOM 的采购行写了 2 个。重心和惯量用均匀体积分布近似，"
        "各零件通过安装变换和平行轴定理合成。待打印设置明确后以切片单件克数替换 PLA 估算。",
        "", "| 固连后的刚体 | 质量 (g) | 舵机壳体数 | 零位重心 XYZ (mm) |",
        "|---|---:|---:|---|",
    ])
    for label, indices in rigid.items():
        weights = model.body_mass[indices]
        group_com = np.einsum("n,ni->i", weights, data.xipos[indices]) / weights.sum()
        count = sum(n for link, n in servo_counts.items() if rigid_owner(link) == label)
        lines.append(f"| {label} | {weights.sum() * 1000:.1f} | {count} | "
                     f"{', '.join(f'{v:.1f}' for v in group_com * 1000)} |")
    lines.extend([
        "", "来源：",
        "- [PhoneBot 论文 §III](https://arxiv.org/html/2610.08737v1#S3) 和项目 BOM。",
        "- [ROBOTIS XL430](https://emanual.robotis.com/docs/en/dxl/x/xl430-w250/#specifications)、"
        "[ROBOTIS U2D2](https://emanual.robotis.com/docs/en/parts/interface/u2d2/#specifications)。",
        "- [Zeee 电池](https://zeeebattery.com/collections/zeee-lipo-limited-time-offer-20/products/zeee-3s-lipo-battery-2200mah-11-1v-50c)、"
        "[华为 nova 7](https://consumer.huawei.com/th/offer/lazada/nova7/specs/)。",
        "", "生成命令：`python build_mass_estimate.py`。输入为修正后的 URDF、STL 和碰撞检查版 MJCF。", "",
    ])
    (HERE / "phonebot_mass_budget.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Total {total:.4f} kg, 13 servo shells, {len(rigid)} rigid groups, zero-pose CoM {com * 1000} mm")
    for category, mass in totals.items():
        print(f"{category}: {1000 * mass:.2f} g")


def main():
    urdf = ET.parse(URDF).getroot()
    link_properties, totals, servo_counts = link_components(urdf)
    model, data = write_model(link_properties)
    write_budget(urdf, model, data, totals, servo_counts)


if __name__ == "__main__":
    main()
