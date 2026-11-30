"""Watch the robot, or test it.

    uv run python -m sim.play               # the trained policy: shove it over and watch
    uv run python -m sim.play --sliders     # no policy: move the two servos yourself, under "Control"
    uv run python -m sim.play --test        # no window: score it on 2000 robots it has never met
    uv run python -m sim.play --gif         # no window: redraw media/standup.gif (needs ffmpeg)

Add --policy out/other.pt to use a different policy.

In the window: double-click a part, then hold Ctrl and right-drag to shove it.
Backspace stands it back up, Space pauses.
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # lets --gif draw without a window

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from firmware.brain import CONTROL_HZ, Brain  # noqa: E402

from .env import ACT_DIM, EXACT, Imu, Randomization  # noqa: E402
from .robot import load, place, travel  # noqa: E402
from .train import Agent, as_lists, evaluate  # noqa: E402
from .train import load as load_policy  # noqa: E402


class Pilot:
    """Runs a policy on one simulated robot the way the real one runs it: 50
    times a second, through firmware/brain.py."""

    def __init__(self, agent: Agent, travel: float, imu: Imu | None = None) -> None:
        self.brain = Brain(as_lists(agent), travel)
        self.imu = imu or Imu()
        self.next_t = self.last_t = -1.0

    def start(self, data: mujoco.MjData) -> None:
        """Switch on: asleep, the servos where they were last sent, and "up" roughly known."""
        self.imu.reset(data)
        self.brain.up, self.brain.cmd = self.imu.up, list(data.ctrl[:ACT_DIM])
        self.brain.awake, self.brain.count = False, 0
        self.next_t = self.last_t = data.time

    def tick(self, data: mujoco.MjData) -> None:
        """One decision: the sensor readings go in, the servo command comes out."""
        data.ctrl[:ACT_DIM] = self.brain.step(*self.imu.sense(data))

    def __call__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Called before every physics step (1 ms); decides every twentieth."""
        if data.time < self.last_t or self.next_t < 0:  # the robot was just put somewhere new
            self.start(data)
        self.last_t = data.time
        if data.time >= self.next_t:
            self.next_t += 1 / CONTROL_HZ
            self.tick(data)
        data.ctrl[:ACT_DIM] = self.brain.cmd  # the policy has the servos, not the sliders


def tipped(heading_deg: float, tilt: float = 100.0) -> tuple[float, float, float, float]:
    """Orientation with the base tipped over toward `heading_deg` on the table."""
    phi, half = math.radians(heading_deg), math.radians(tilt / 2)
    return (math.cos(half), -math.sin(phi) * math.sin(half), math.cos(phi) * math.sin(half), 0.0)


def watch(pilot: Pilot | None) -> None:
    import mujoco.viewer

    model, data = load()
    if pilot:
        place(model, data, quat=tipped(90))  # start on its side, so there is something to see
        mujoco.set_mjcb_control(pilot)
    else:
        place(model, data)
    try:
        mujoco.viewer.launch(model, data)
    finally:
        mujoco.set_mjcb_control(None)
    # The viewer's window library segfaults during interpreter shutdown under
    # Wayland (seen on Hyprland), after everything is already closed. Leave
    # without running that shutdown.
    sys.stdout.flush()
    os._exit(0)


def test(agent: Agent, robots: int = 2000) -> None:
    """The sim-to-real question, asked in the simulator: does the policy still
    work on robots that are not the one in robot.py?"""
    for label, r in (("the exact robot", EXACT), ("randomized robots", Randomization())):
        print(f"{robots} episodes on {label:17s}: {evaluate(agent, r, robots):.1%} end standing")


def gif(pilot: Pilot, path: Path) -> None:
    """The picture at the top of the README: the robot lying four different ways,
    each time from a second before it wakes until it is standing again."""
    model, data = load()
    width, height, fps = 520, 366, 12
    renderer = mujoco.Renderer(model, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 0.42, 140, -18
    path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
         "-vf", "split[a][b];[a]palettegen[p];[b][p]paletteuse", str(path)], stdin=subprocess.PIPE)

    every = round(1 / (fps * model.opt.timestep))
    for quat, servos in [(tipped(90), (0.0, 0.0)), (tipped(180), (0.0, 0.0)), (tipped(300), (0.0, 0.0)),
                         ((0, 1, 0, 0), (0.0, 1.5))]:  # the last one is upside down
        place(model, data, quat=quat, servos=servos)
        pilot.start(data)
        cam.lookat[:] = (data.qpos[0], data.qpos[1], 0.07)
        for step in range(round(5.0 / model.opt.timestep)):
            pilot(model, data)
            mujoco.mj_step(model, data)
            if step >= 1000 and step % every == 0:
                cam.lookat[:] += 0.1 * (np.array([data.qpos[0], data.qpos[1], 0.07]) - cam.lookat)
                renderer.update_scene(data, camera=cam)
                ffmpeg.stdin.write(renderer.render().tobytes())
    ffmpeg.stdin.close()
    ffmpeg.wait()
    renderer.close()
    print(f"wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--policy", type=Path, default=Path("out/policy.pt"))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--sliders", action="store_true", help="no policy: move the servos yourself")
    mode.add_argument("--test", action="store_true", help="score the policy on 2000 randomized robots")
    mode.add_argument("--gif", action="store_true", help="redraw media/standup.gif")
    args = ap.parse_args()

    if args.sliders:
        watch(None)
        return
    agent = load_policy(args.policy)
    if args.test:
        test(agent)
        return
    pilot = Pilot(agent, travel(load(drawn=False)[0]))
    if args.gif:
        gif(pilot, Path("media/standup.gif"))
    else:
        watch(pilot)


if __name__ == "__main__":
    main()
