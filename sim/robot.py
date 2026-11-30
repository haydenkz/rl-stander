"""The simulated robot.

    uv run python -m sim.robot      # prints its weight and balance, to compare with yours

The robot itself is described in robot.xml, next to this file: open that to see
or change what it is made of. This file loads it and puts it places.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

XML = Path(__file__).parent / "robot.xml"

# Where things are in the simulator's arrays (one robot, so these never change).
QPOS_SERVOS = slice(7, 9)  # after the base's position (3) and orientation (4)
ACCEL, GYRO = slice(0, 3), slice(3, 6)  # in data.sensordata


def load(drawn: bool = True) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """drawn=False leaves out the pictures of the printed parts. The physics is
    identical, and training, which keeps many copies of the robot, is lighter without them."""
    if drawn:
        model = mujoco.MjModel.from_xml_path(str(XML))
    else:
        lines = [line for line in XML.read_text().splitlines() if 'type="mesh"' not in line and "<mesh " not in line]
        model = mujoco.MjModel.from_xml_string("\n".join(lines))
    return model, mujoco.MjData(model)


def travel(model: mujoco.MjModel) -> float:
    """How far a servo may be sent each side of centre, in radians."""
    return float(model.actuator_ctrlrange[0, 1])


def up_in_base(data: mujoco.MjData) -> np.ndarray:
    """Which way is up, as the base sees it. (0, 0, 1) means it is standing level."""
    w, x, y, z = data.qpos[3:7]
    return np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


def place(model: mujoco.MjModel, data: mujoco.MjData, quat=(1, 0, 0, 0), servos=(0.0, 0.0),
          gap: float = 0.002) -> None:
    """Put the robot at rest in this orientation with its lowest point just above the table."""
    mujoco.mj_resetData(model, data)
    quat = np.asarray(quat, float)
    data.qpos[:3] = (0, 0, 0.5)
    data.qpos[3:7] = quat / np.linalg.norm(quat)
    data.qpos[QPOS_SERVOS] = servos
    data.ctrl[:2] = servos
    mujoco.mj_kinematics(model, data)
    # Every colliding shape is a box, or a cylinder that fits in one.
    solid = (model.geom_bodyid != 0) & (model.geom_contype != 0)
    size = model.geom_size[solid].copy()
    cyl = model.geom_type[solid] == mujoco.mjtGeom.mjGEOM_CYLINDER
    size[cyl] = size[cyl][:, [0, 0, 1]]
    reach = (np.abs(data.geom_xmat[solid].reshape(-1, 3, 3)[:, 2, :]) * size).sum(axis=1)
    data.qpos[2] -= (data.geom_xpos[solid, 2] - reach).min() - gap
    mujoco.mj_forward(model, data)


def main() -> None:
    model, data = load()
    place(model, data, gap=0)
    base, tip = model.body("base").id, model.geom("arm_tip").id
    print(f"total weight    {model.body_subtreemass[base] * 1000:.0f} g")
    print(f"height standing {(data.geom_xpos[tip][2] + model.geom_size[tip][0]) * 1000:.0f} mm")
    print(f"centre of mass  {data.subtree_com[base][2] * 1000:.0f} mm above the table")
    for name in ("base", "battery", "yoke", "arm"):
        print(f"  {name:8s} {model.body_mass[model.body(name).id] * 1000:.0f} g")


if __name__ == "__main__":
    main()
