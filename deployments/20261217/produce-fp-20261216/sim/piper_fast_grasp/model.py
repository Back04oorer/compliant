"""Build the grasp scene from the released NERO arm and AGX gripper URDF."""
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco

DESCRIPTION = Path(__file__).resolve().parents[1] / "assets/agx_arm_description"
URDF = DESCRIPTION / "nero_with_gripper.urdf"
SCENE = Path(__file__).with_name("tabletop.xml")
D435_RIGHT = Path(__file__).with_name("d435_right.xml")
D435_CUBE = Path(__file__).with_name("d435_right_cube.xml")
D435_20261214 = Path(__file__).with_name("d435_right_20261214.xml")
D435_SCENES = {"d435-right": D435_RIGHT, "d435-right-cube": D435_CUBE,
               "d435-right-20261214": D435_20261214}
SCENES = {"original": SCENE, **D435_SCENES}
ARM_KP = (105, 125, 95, 90, 35, 27, 20)
ARM_KD = (9, 10, 8, 7, 3, 2.5, 2)


def _arm_parameters(root):
    """Read an optional complete seven-axis fit. Legacy scenes keep their original PD."""
    fields = ("arm_kp", "arm_kv", "arm_armature", "arm_frictionloss")
    nodes = [root.find(f"custom/numeric[@name='{field}']") for field in fields]
    if all(node is None for node in nodes):
        return ARM_KP, ARM_KD, (0.015,)*7, (0.,)*7
    if any(node is None or len(node.get("data", "").split()) != 7 for node in nodes):
        raise ValueError("Expected a complete seven-axis fit in the scene")
    values = tuple(tuple(map(float, node.get("data").split())) for node in nodes)
    if any(not math.isfinite(x) or x < 0 for row in values for x in row) or min(values[0]) <= 0:
        raise ValueError("Invalid seven-axis dynamics")
    return values


def assemble_scene(scene=SCENE, *, gravity_compensated=False):
    """Assemble MJCF with absolute asset paths for compilation or portable export."""
    root = ET.parse(scene).getroot()
    for mesh in root.findall("asset/mesh[@file]"):
        mesh.set("file", str((Path(scene).parent / mesh.get("file")).resolve()))
    kp, kv, armature, friction = _arm_parameters(root)
    robot = ET.parse(URDF).getroot()
    links = {link.get("name"): link for link in robot.findall("link")}
    bodies = {"world": root.find("worldbody")}
    for joint in robot.findall("joint"):
        name = joint.get("name")
        # The URDF's massless gripper command link drives two physical sliders via mimic.
        if name == "gripper":
            continue
        child = joint.find("child").get("link")
        parent = bodies[joint.find("parent").get("link")]
        origin = joint.find("origin")
        body = ET.SubElement(parent, "body", name=child, pos=origin.get("xyz"), euler=origin.get("rpy"))
        if gravity_compensated:
            # MIT feedforward cancels robot gravity only. The payload still weighs 55 g.
            body.set("gravcomp", "1")
        bodies[child] = body
        link = links[child]
        tensor = link.find("inertial/inertia")
        ET.SubElement(body, "inertial", pos=link.find("inertial/origin").get("xyz"),
                      mass=link.find("inertial/mass").get("value"),
                      fullinertia=" ".join(tensor.get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")))
        collision = link.find("collision")
        mesh = collision.find("geometry/mesh").get("filename").removeprefix("package://agx_arm_description/")
        ET.SubElement(root.find("asset"), "mesh", name=child, file=str(DESCRIPTION / mesh))
        geom_origin = collision.find("origin")
        ET.SubElement(body, "geom", name=child, type="mesh", mesh=child, pos=geom_origin.get("xyz"),
                      euler=geom_origin.get("rpy"), contype="8", conaffinity="5" if child != "base_link" else "4")
        if joint.get("type") == "fixed":
            continue
        slider = joint.get("type") == "prismatic"
        limit = joint.find("limit")
        span = f"{limit.get('lower')} {limit.get('upper')}"
        index = int(name[-1]) - 1
        ET.SubElement(body, "joint", name=name, type="slide" if slider else "hinge", range=span,
                      axis=joint.find("axis").get("xyz"), armature=".005" if slider else str(armature[index]),
                      frictionloss="0" if slider else str(friction[index]), damping=".1")
        effort = limit.get("effort")
        ET.SubElement(root.find("actuator"), "position", name=name, joint=name,
                      kp=str(1800 if slider else kp[index]), kv=str(8 if slider else kv[index]),
                      forcerange=f"-{effort} {effort}")
    ET.SubElement(bodies["gripper_base"], "site", name="jaw_center", pos="0 0 .129", size=".001", group="5")
    for i in (1, 2):
        ET.SubElement(bodies[f"gripper_link{i}"], "site", name=f"inner_pad{i-1}",
                      pos="0 -.009 0", size=".001", group="5")
    # Keep fixed scenery after the URDF so the batched contact indices stay stable.
    world = bodies["world"]
    fixtures = world.find("body[@name='fixtures']")
    if fixtures is not None:
        world.remove(fixtures)
        world.append(fixtures)
    return root


def build_model(scene=SCENE, *, gravity_compensated=False):
    root = assemble_scene(scene, gravity_compensated=gravity_compensated)
    table = root.find(".//geom[@name='grasp_table']")
    surface = float(table.get("pos").split()[2]) + float(table.get("size").split()[2])
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode")), surface
