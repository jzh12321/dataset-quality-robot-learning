"""Build a simple, explicitly uncalibrated coffee-task proxy scene."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path


def build_coffee_proxy_scene(base_model_path, output_dir="results/scenes") -> Path:
    """Add a tabletop, coffee-machine block, cup, and goal marker to a Panda MJCF.

    The HYDRA data has no object poses or camera calibration, so these are
    generic visual/physics proxies. They are for pipeline inspection only.
    """
    base_path = Path(base_model_path).resolve()
    tree = ET.parse(base_path)
    root = tree.getroot()
    compiler = root.find("compiler")
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError(f"MJCF has no <worldbody>: {base_path}")
    if compiler is None:
        compiler = ET.Element("compiler")
        root.insert(0, compiler)
    asset_dir = (base_path.parent / "assets").resolve()
    compiler.set("meshdir", asset_dir.as_posix())
    hand = root.find(".//body[@name='hand']")
    if hand is None:
        raise ValueError(f"MJCF has no Panda hand body: {base_path}")
    ET.SubElement(
        hand, "camera", name="proxy_wrist_camera", pos="0 0 0.07",
        quat="0 1 0 0", fovy="75",
    )

    table = ET.SubElement(worldbody, "body", name="proxy_table", pos="0.55 0 0.20")
    ET.SubElement(
        table, "geom", name="proxy_tabletop", type="box",
        size="0.45 0.60 0.04", rgba="0.48 0.34 0.22 1",
        contype="1", conaffinity="1",
    )

    # Geometry is constrained by the Panda's reach, not by realism. A button on
    # a tall machine's front face sat 0.85 m from the base -- past the measured
    # reach limit of x~0.50 -- so no pose could satisfy the 0.05 m press
    # threshold and task_success could never fire for any policy. Moving the
    # machine nearer instead put its collision box in the arm's path. A short
    # machine with the button on top is reachable from above: all three task
    # poses solve at 0.0 mm IK error.
    machine = ET.SubElement(worldbody, "body", name="proxy_coffee_machine",
                            pos="0.50 0 0.34")
    ET.SubElement(
        machine, "geom", name="proxy_machine_body", type="box",
        size="0.09 0.12 0.10", rgba="0.12 0.13 0.15 1",
        contype="1", conaffinity="1",
    )
    ET.SubElement(
        machine, "geom", name="proxy_machine_button", type="cylinder",
        pos="0 0 0.105", size="0.025 0.006", rgba="0.1 0.7 0.25 1",
        contype="0", conaffinity="0",
    )

    cup = ET.SubElement(worldbody, "body", name="proxy_cup", pos="0.42 0.25 0.30")
    ET.SubElement(cup, "freejoint", name="proxy_cup_free")
    ET.SubElement(
        # The Panda gripper is commanded open/closed with nothing in between,
        # and GRIPPER_MAX_WIDTH is 0.08. A 0.08-diameter cup therefore has no
        # graspable finger separation: closing squeezes it out (measured final
        # gap 0.6 mm, cup never leaves the table). At 0.06 diameter the fingers
        # settle on the cup and it lifts.
        cup, "geom", name="proxy_cup_body", type="cylinder",
        size="0.03 0.055", rgba="0.85 0.85 0.82 1",
        density="300", friction="1.2 0.005 0.0001",
        contype="1", conaffinity="1",
    )
    # Beside the machine, so a placed cup clears its footprint.
    target = ET.SubElement(worldbody, "body", name="proxy_cup_goal",
                           pos="0.45 -0.22 0.242")
    ET.SubElement(
        target, "geom", name="proxy_goal_marker", type="cylinder",
        size="0.075 0.002", rgba="0.1 0.35 0.95 0.8",
        contype="0", conaffinity="0",
    )

    # The Panda home keyframe predates the free cup joint; append its initial
    # world pose so every environment reset returns the cup to its start pose.
    initial_cup_qpos = ("0.42", "0.25", "0.30", "1", "0", "0", "0")
    keyframe = root.find("keyframe")
    if keyframe is not None:
        for key in keyframe.findall("key"):
            qpos = key.get("qpos")
            if qpos:
                key.set("qpos", " ".join(qpos.split() + list(initial_cup_qpos)))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "panda_coffee_proxy.xml"
    tree.write(output_path, encoding="utf-8", xml_declaration=True)
    return output_path.resolve()
