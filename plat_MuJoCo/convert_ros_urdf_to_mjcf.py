from __future__ import annotations

import argparse
import math
import re
import shutil
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np


MIN_BODY_MASS = 1e-4
MIN_BODY_INERTIA = 1e-8


def rpy_to_matrix(rpy_text: str) -> np.ndarray:
    roll, pitch, yaw = (float(v) for v in rpy_text.split())
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=float)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=float)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=float)
    return rz @ ry @ rx


def make_transform(xyz_text: str, rpy_text: str) -> np.ndarray:
    transform = np.eye(4)
    transform[:3, :3] = rpy_to_matrix(rpy_text)
    transform[:3, 3] = np.array([float(v) for v in xyz_text.split()], dtype=float)
    return transform


def matrix_to_rpy(matrix: np.ndarray) -> tuple[float, float, float]:
    sy = float(np.clip(-matrix[2, 0], -1.0, 1.0))
    pitch = math.asin(sy)
    cp = math.cos(pitch)
    if abs(cp) > 1e-9:
        roll = math.atan2(matrix[2, 1], matrix[2, 2])
        yaw = math.atan2(matrix[1, 0], matrix[0, 0])
    else:
        roll = 0.0
        yaw = math.atan2(-matrix[0, 1], matrix[1, 1])
    return roll, pitch, yaw


def matrix_to_quat(matrix: np.ndarray) -> np.ndarray:
    trace = float(np.trace(matrix))
    if trace > 0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quat = np.array(
            [
                0.25 * scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            ]
        )
    else:
        axis = int(np.argmax(np.diag(matrix)))
        if axis == 0:
            scale = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
            quat = np.array(
                [
                    (matrix[2, 1] - matrix[1, 2]) / scale,
                    0.25 * scale,
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                ]
            )
        elif axis == 1:
            scale = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
            quat = np.array(
                [
                    (matrix[0, 2] - matrix[2, 0]) / scale,
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    0.25 * scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                ]
            )
        else:
            scale = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
            quat = np.array(
                [
                    (matrix[1, 0] - matrix[0, 1]) / scale,
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                    0.25 * scale,
                ]
            )
    return quat / np.linalg.norm(quat)


def transform_point(transform: np.ndarray, point: np.ndarray) -> np.ndarray:
    homogeneous = np.ones(4)
    homogeneous[:3] = point
    return (transform @ homogeneous)[:3]


def read_binary_stl_vertices(path: Path) -> np.ndarray:
    data = path.read_bytes()
    if len(data) < 84:
        raise ValueError(f"Not a binary STL file: {path}")
    tri_count = struct.unpack("<I", data[80:84])[0]
    if 84 + tri_count * 50 != len(data):
        raise ValueError(f"Unexpected STL size: {path}")

    vertices = []
    offset = 84
    for _ in range(tri_count):
        offset += 12
        for _ in range(3):
            vertices.append(struct.unpack("<fff", data[offset : offset + 12]))
            offset += 12
        offset += 2
    return np.asarray(vertices, dtype=float)


def endpoint_by_axis(mesh_path: Path, axis: int, positive: bool, band: float = 0.003) -> np.ndarray:
    vertices = read_binary_stl_vertices(mesh_path)
    values = vertices[:, axis]
    threshold = values.max() - band if positive else values.min() + band
    mask = values >= threshold if positive else values <= threshold
    return vertices[mask].mean(axis=0)


def rotor_tip_from_mesh(mesh_dir: Path, rotor_name: str) -> np.ndarray:
    if rotor_name == "rotor_link1":
        return endpoint_by_axis(mesh_dir / "rotor_link1.STL", axis=0, positive=True)
    if rotor_name == "rotor_link2":
        return endpoint_by_axis(mesh_dir / "rotor_link2.STL", axis=2, positive=False)
    if rotor_name == "rotor_link3":
        return endpoint_by_axis(mesh_dir / "rotor_link3.STL", axis=2, positive=True)
    raise KeyError(rotor_name)


def up_tip_from_mesh(mesh_dir: Path, up_name: str) -> np.ndarray:
    return endpoint_by_axis(mesh_dir / f"{up_name}.STL", axis=2, positive=True)


def invert_transform(transform: np.ndarray) -> np.ndarray:
    inverse = np.eye(4)
    inverse[:3, :3] = transform[:3, :3].T
    inverse[:3, 3] = -(transform[:3, :3].T @ transform[:3, 3])
    return inverse


def parse_urdf_tree(urdf_path: Path) -> tuple[ET.Element, dict[str, dict[str, str]]]:
    root = ET.parse(urdf_path).getroot()
    joints: dict[str, dict[str, str]] = {}
    for joint in root.findall("joint"):
        parent = joint.find("parent")
        child = joint.find("child")
        origin = joint.find("origin")
        if parent is None or child is None:
            continue
        joints[child.get("link", "")] = {
            "name": joint.get("name", ""),
            "parent": parent.get("link", ""),
            "xyz": origin.get("xyz", "0 0 0") if origin is not None else "0 0 0",
            "rpy": origin.get("rpy", "0 0 0") if origin is not None else "0 0 0",
        }
    return root, joints


def link_world_transforms(joints_by_child: dict[str, dict[str, str]]) -> dict[str, np.ndarray]:
    transforms = {"base_link": np.eye(4)}

    def resolve(link: str) -> np.ndarray:
        if link in transforms:
            return transforms[link]
        joint = joints_by_child[link]
        parent_transform = resolve(joint["parent"])
        transforms[link] = parent_transform @ make_transform(joint["xyz"], joint["rpy"])
        return transforms[link]

    for link in list(joints_by_child):
        resolve(link)
    return transforms


def vector_to_text(vector: np.ndarray) -> str:
    return " ".join(f"{value:.9g}" for value in vector)


def adjust_joint_origins_to_mesh_tips(
    joints_by_child: dict[str, dict[str, str]], mesh_dir: Path
) -> dict[str, dict[str, str]]:
    return {link: dict(joint) for link, joint in joints_by_child.items()}


def swapped_up_world_transforms(joints_by_child: dict[str, dict[str, str]]) -> dict[str, np.ndarray]:
    return link_world_transforms(joints_by_child)


def sanitize_urdf_for_mujoco(urdf_path: Path, package_dir: Path) -> Path:
    text = urdf_path.read_text(encoding="utf-8")
    text = re.sub(
        r'filename="package://[^/]+/meshes/([^"]+)"',
        r'filename="meshes/\1"',
        text,
    )
    if "<mujoco>" not in text:
        text = re.sub(
            r"(<robot\b[^>]*>)",
            r'\1\n  <mujoco>\n    <compiler discardvisual="false" strippath="false"/>\n  </mujoco>',
            text,
            count=1,
        )
    build_dir = Path(__file__).resolve().parent / "_mjcf_build"
    build_dir.mkdir(exist_ok=True)
    build_mesh_dir = build_dir / "meshes"
    build_mesh_dir.mkdir(exist_ok=True)
    for mesh in (package_dir / "meshes").glob("*"):
        if mesh.is_file():
            shutil.copy2(mesh, build_mesh_dir / mesh.name)
    sanitized = build_dir / "plat_mujoco_input.urdf"
    sanitized.write_text(text, encoding="utf-8")
    repair_small_inertials(sanitized)
    return sanitized


def repair_small_inertials(urdf_path: Path) -> None:
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    changed = False
    for link in root.findall("link"):
        inertial = link.find("inertial")
        if inertial is None:
            inertial = ET.SubElement(link, "inertial")
            ET.SubElement(inertial, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
            changed = True

        mass = inertial.find("mass")
        if mass is None:
            mass = ET.SubElement(inertial, "mass")
            mass.set("value", str(MIN_BODY_MASS))
            changed = True
        elif float(mass.get("value", "0") or "0") <= 0:
            mass.set("value", str(MIN_BODY_MASS))
            changed = True

        inertia = inertial.find("inertia")
        if inertia is None:
            inertia = ET.SubElement(inertial, "inertia")
            changed = True

        for attr in ("ixx", "iyy", "izz"):
            value = float(inertia.get(attr, "0") or "0")
            if value <= 0:
                inertia.set(attr, str(MIN_BODY_INERTIA))
                changed = True
        for attr in ("ixy", "ixz", "iyz"):
            if attr not in inertia.attrib:
                inertia.set(attr, "0")
                changed = True

    if changed:
        tree.write(urdf_path, encoding="utf-8", xml_declaration=True)


def find_body(root: ET.Element, name: str) -> ET.Element:
    for body in root.findall(".//body"):
        if body.get("name") == name:
            return body
    raise KeyError(f"Body not found in generated MJCF: {name}")


def has_body(root: ET.Element, name: str) -> bool:
    return any(body.get("name") == name for body in root.findall(".//body"))


def remove_existing_named(parent: ET.Element, tag: str, names: set[str]) -> None:
    for child in list(parent):
        if child.tag == tag and child.get("name") in names:
            parent.remove(child)


def ensure_site(body: ET.Element, name: str, pos: np.ndarray, rgba: str) -> None:
    remove_existing_named(body, "site", {name})
    ET.SubElement(
        body,
        "site",
        {
            "name": name,
            "pos": " ".join(f"{v:.9g}" for v in pos),
            "size": "0.004",
            "rgba": rgba,
        },
    )


def ensure_actuators(root: ET.Element) -> None:
    for actuator in root.findall("actuator"):
        root.remove(actuator)
    actuator = ET.SubElement(root, "actuator")
    for index in range(1, 4):
        ET.SubElement(
            actuator,
            "position",
            {
                "name": f"rotor{index}_position",
                "joint": f"rotor_joint{index}",
                "kp": "35",
                "ctrlrange": f"-{ROTOR_LIMIT_RAD} {ROTOR_LIMIT_RAD}",
                "ctrllimited": "true",
            },
        )


ROTOR_LIMIT_RAD = 0.5236


def ensure_joint_types_and_limited_rotors(root: ET.Element) -> None:
    for joint in root.findall(".//joint"):
        joint.set("type", "hinge")
        if joint.get("name") in {"rotor_joint1", "rotor_joint2", "rotor_joint3"}:
            joint.set("range", f"-{ROTOR_LIMIT_RAD} {ROTOR_LIMIT_RAD}")
            joint.set("limited", "true")


def ensure_equality(root: ET.Element) -> None:
    for equality in root.findall("equality"):
        root.remove(equality)
    equality = ET.SubElement(root, "equality")
    for name, site1, site2 in (
        ("plat_up2_closed_loop", "plat_up2_joint", "up2_end"),
        ("plat_up3_closed_loop", "plat_up3_joint", "up3_end"),
    ):
        ET.SubElement(
            equality,
            "weld",
            {
                "name": name,
                "site1": site1,
                "site2": site2,
                "solimp": "0.8 0.9 0.01",
                "solref": "0.05 1",
            },
        )


def orient_model_z_up(root: ET.Element) -> None:
    worldbody = root.find("worldbody")
    if worldbody is None:
        return
    if len(worldbody) == 1 and worldbody[0].tag == "body" and worldbody[0].get("name") == "base_z_up":
        return

    children = list(worldbody)
    for child in children:
        worldbody.remove(child)

    # The exported ROS assembly uses +Y as the visual up direction. Rotate the
    # whole fixed assembly so that visual/base up aligns with MuJoCo world +Z.
    wrapper = ET.SubElement(
        worldbody,
        "body",
        {
            "name": "base_z_up",
            "pos": "0 0 0",
            "euler": "1.57079632679 0 0",
        },
    )
    for child in children:
        wrapper.append(child)


def add_closed_loop_sites(mjcf_path: Path, urdf_path: Path, mesh_dir: Path) -> None:
    _, joints_by_child = parse_urdf_tree(urdf_path)
    joints_by_child = adjust_joint_origins_to_mesh_tips(joints_by_child, mesh_dir)
    transforms = swapped_up_world_transforms(joints_by_child)

    tree = ET.parse(mjcf_path)
    root = tree.getroot()

    if "plat_link" not in transforms or not has_body(root, "plat_link"):
        orient_model_z_up(root)
        ensure_joint_types_and_limited_rotors(root)
        ensure_actuators(root)
        ET.indent(tree, space="  ")
        tree.write(mjcf_path, encoding="utf-8", xml_declaration=False)
        return

    up2_end_local = up_tip_from_mesh(mesh_dir, "up_link2")
    up3_end_local = up_tip_from_mesh(mesh_dir, "up_link3")
    plat_inverse = invert_transform(transforms["plat_link"])

    up2_world = transform_point(transforms["up_link2"], up2_end_local)
    up3_world = transform_point(transforms["up_link3"], up3_end_local)
    plat_up2_local = transform_point(plat_inverse, up2_world)
    plat_up3_local = transform_point(plat_inverse, up3_world)

    ensure_site(find_body(root, "up_link2"), "up2_end", up2_end_local, "0.1 0.35 1 1")
    ensure_site(find_body(root, "up_link3"), "up3_end", up3_end_local, "0.1 0.35 1 1")
    ensure_site(find_body(root, "plat_link"), "plat_up2_joint", plat_up2_local, "0 0.9 0.45 1")
    ensure_site(find_body(root, "plat_link"), "plat_up3_joint", plat_up3_local, "0 0.9 0.45 1")

    orient_model_z_up(root)
    ensure_joint_types_and_limited_rotors(root)
    ensure_equality(root)
    ensure_actuators(root)
    ET.indent(tree, space="  ")
    tree.write(mjcf_path, encoding="utf-8", xml_declaration=False)


def convert(package_dir: Path, output_xml: Path) -> Path:
    urdf_files = sorted((package_dir / "urdf").glob("*.urdf"))
    if not urdf_files:
        raise FileNotFoundError(f"No URDF found under {package_dir / 'urdf'}")
    urdf_path = urdf_files[0]

    sanitized_urdf = sanitize_urdf_for_mujoco(urdf_path, package_dir)
    model = mujoco.MjModel.from_xml_path(str(sanitized_urdf))
    mujoco.mj_saveLastXML(str(output_xml), model)
    add_closed_loop_sites(output_xml, urdf_path, package_dir / "meshes")

    output_mesh_dir = output_xml.parent / "meshes"
    output_mesh_dir.mkdir(exist_ok=True)
    for mesh in (package_dir / "meshes").glob("*"):
        if mesh.is_file():
            shutil.copy2(mesh, output_mesh_dir / mesh.name)

    # Final load check catches XML schema issues immediately.
    mujoco.MjModel.from_xml_path(str(output_xml))
    return output_xml


def default_package_dir() -> Path:
    script_dir = Path(__file__).resolve().parent
    candidates = sorted(
        path
        for path in script_dir.iterdir()
        if path.is_dir() and (path / "urdf").is_dir() and (path / "meshes").is_dir()
    )
    if candidates:
        return candidates[0]
    return script_dir / "总装配3仿真.SLDASM"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert the ROS URDF platform package to MuJoCo 3.9 XML.")
    parser.add_argument(
        "--package-dir",
        type=Path,
        default=default_package_dir(),
        help="ROS package directory containing urdf/ and meshes/.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output MJCF path. Default: plat_MuJoCo/plat_mujoco.xml",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    package_dir = args.package_dir.resolve()
    output = (args.output or Path(__file__).resolve().parent / "plat_mujoco.xml").resolve()
    result = convert(package_dir, output)
    print(f"Saved MuJoCo XML: {result}")


if __name__ == "__main__":
    main()
