"""The stand-up task: what the policy senses, what it is rewarded for, and how
far each training robot differs from the next.

This is the file to read, together with firmware/brain.py. A policy trained in
a simulator only works on a real robot if, as far as the policy can tell, the
two are the same place. That is arranged in two ways.

1. Same senses, same code. The policy never sees the simulator's perfect
   knowledge. It sees what the robot's own electronics would produce:

       up[3]    which way is up, estimated from the gyro and accelerometer
       gyro[3]  how fast the base is turning
       cmd[2]   the servo angles it last asked for (a hobby servo reports
                nothing back, so that is all it knows)

   and it acts by easing the servo command toward the angle it asks for.
   The code that does both is firmware/brain.py, the very file that runs on
   the robot. The simulator imports it, so the two cannot disagree.

2. Never the same robot twice. Your servos are not exactly as strong as the
   numbers in robot.xml, your battery is not exactly that heavy, your sensor is
   noisy and not mounted perfectly square. So every episode gets a robot that
   is a little different (see Randomization). A policy that stands all of
   those up has not memorised one simulated robot, and has a fair chance with
   yours.

Reward per step: how level the base is, plus a bonus for pointing the arm
straight up once the base is level, minus penalties for moving the command
(heavier once level, so it holds still when standing) and for jerky actions.
The reward is worked out from the simulator's true state. That is fine: the
reward is only used during training, never on the robot.
"""

from __future__ import annotations

import copy
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import mujoco
import numpy as np

from firmware.brain import CONTROL_HZ, SLEW, advance_command, make_obs, update_up

from .robot import ACCEL, GYRO, QPOS_SERVOS, load, place, travel, up_in_base

OBS_DIM, ACT_DIM = 8, 2


def command_motion(new: np.ndarray, old: np.ndarray) -> float:
    """How fast the command just moved: 0 still, 1 one servo at top speed, 2 both."""
    return float(np.sum(((new - old) * CONTROL_HZ / SLEW) ** 2))


@dataclass(frozen=True)
class Randomization:
    """How far each episode's robot may differ from the one described in robot.xml.

    Pairs are (lowest, highest). Single numbers are "up to this much either
    way" for offsets, and the typical size for noise.
    """
    servo_strength: tuple[float, float] = (0.6, 1.8)  # x stall torque: a tired cell to USB's 5 V
    servo_speed: tuple[float, float] = (0.7, 1.4)  # x no-load speed
    servo_offset: float = 0.10  # rad: a horn can only go on in 17-degree steps, then you trim
    command_delay: tuple[float, float] = (0.0, 1.0)  # control periods before a command takes hold
    battery_mass: tuple[float, float] = (0.25, 2.0)  # x what is in the battery bay: a bare clip to a heavy holder
    part_mass: tuple[float, float] = (0.9, 1.1)  # x each of base, yoke and arm
    friction: tuple[float, float] = (0.35, 1.0)  # glass to a rubber mat
    imu_tilt: float = 0.05  # rad: the sensor board is never mounted perfectly square
    gyro_bias: float = 0.03  # rad/s left over after the start-up calibration
    gyro_noise: float = 0.02  # rad/s
    accel_bias: float = 0.3  # m/s2
    accel_noise: float = 0.3  # m/s2
    start_error: float = 0.1  # how wrong "up" may be when the episode starts


# The robot exactly as described in robot.xml, with perfect sensors.
EXACT = Randomization(servo_strength=(1, 1), servo_speed=(1, 1), servo_offset=0, command_delay=(0, 0),
                      battery_mass=(1, 1), part_mass=(1, 1), friction=(0.6, 0.6), imu_tilt=0,
                      gyro_bias=0, gyro_noise=0, accel_bias=0, accel_noise=0, start_error=0)


def _small_turn(v: np.ndarray) -> np.ndarray:
    """Rotation matrix for a turn of |v| radians about the direction of v."""
    angle = float(np.linalg.norm(v))
    if angle < 1e-9:
        return np.eye(3)
    x, y, z = v / angle
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


class Imu:
    """The gyro and accelerometer as the firmware reads them, flaws included,
    feeding the same update_up() the firmware runs."""

    def __init__(self, rng: np.random.Generator | None = None, r: Randomization = EXACT) -> None:
        self.rng = rng or np.random.default_rng()
        self.r = r
        self.noisy = r.gyro_noise > 0 or r.accel_noise > 0
        self.tilt = np.eye(3)
        self.gyro_bias = self.accel_bias = np.zeros(3)
        self.up = (0.0, 0.0, 1.0)

    def reset(self, data: mujoco.MjData) -> None:
        """A new sensor with its own flaws, starting with a roughly right idea of "up"."""
        rng, r = self.rng, self.r
        self.tilt = _small_turn(rng.uniform(-r.imu_tilt, r.imu_tilt, 3))
        self.gyro_bias = rng.uniform(-r.gyro_bias, r.gyro_bias, 3)
        self.accel_bias = rng.uniform(-r.accel_bias, r.accel_bias, 3)
        up = up_in_base(data) + rng.uniform(-r.start_error, r.start_error, 3)
        self.up = tuple(up / np.linalg.norm(up))

    def sense(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        """The raw readings, flaws included: gyro (rad/s) and accelerometer (m/s2)."""
        accel = self.tilt @ data.sensordata[ACCEL] + self.accel_bias
        gyro = self.tilt @ data.sensordata[GYRO] + self.gyro_bias
        if self.noisy:
            accel += self.rng.normal(0, self.r.accel_noise, 3)
            gyro += self.rng.normal(0, self.r.gyro_noise, 3)
        return gyro, accel

    def read(self, data: mujoco.MjData) -> tuple[tuple, np.ndarray]:
        """Returns (up, gyro) as the policy should see them."""
        gyro, accel = self.sense(data)
        self.up = update_up(self.up, gyro, accel)
        return self.up, gyro


class StandUpEnv:
    """N robots stepped in parallel threads, each with its own imperfections.
    Episodes restart by themselves: a new random robot, dropped in a new random pose."""

    obs_dim = OBS_DIM
    episode_steps = 200  # 4 seconds

    def __init__(self, num_envs: int, seed: int = 0, randomization: Randomization = Randomization(),
                 threads: int | None = None) -> None:
        self.nominal = load(drawn=False)[0]
        self.r, self.n = randomization, num_envs
        self.substeps = round(1 / (CONTROL_HZ * self.nominal.opt.timestep))
        self.travel = travel(self.nominal)
        m = self.nominal
        self.parts = [m.body(name).id for name in ("base", "yoke", "arm")]
        self.battery = m.body("battery").id
        self.servo_dofs = [m.joint(name).dofadr[0] for name in ("servo1", "servo2")]

        # One model per robot, so each can be given its own weights, servos and friction.
        self.models = [copy.copy(m) for _ in range(num_envs)]
        self.datas = [mujoco.MjData(m) for _ in range(num_envs)]
        self.rngs = [np.random.default_rng([seed, i]) for i in range(num_envs)]
        self.imus = [Imu(rng, randomization) for rng in self.rngs]
        self.offset = np.zeros((num_envs, ACT_DIM))  # servo zero error, rad
        self.delay = np.zeros(num_envs, int)  # physics steps before a new command takes hold

        self.cmd = np.zeros((num_envs, ACT_DIM))
        self.prev_action = np.zeros((num_envs, ACT_DIM))
        self.t = np.zeros(num_envs, int)
        self.ep_return = np.zeros(num_envs)
        self.obs = np.zeros((num_envs, OBS_DIM), np.float32)
        self.reward = np.zeros(num_envs, np.float32)
        self.truncated = np.zeros(num_envs, bool)
        # Filled in for a robot on the step its episode ends:
        self.final_obs = np.zeros((num_envs, OBS_DIM), np.float32)
        self.final_return = np.zeros(num_envs)
        self.final_level = np.zeros(num_envs)  # 1 if the base ended the episode level
        self.final_standing = np.zeros(num_envs)  # 1 if it ended standing: level, arm up, holding still

        threads = threads or min(os.cpu_count() or 1, 16, num_envs)
        self.chunks = [range(i, num_envs, threads) for i in range(threads)]
        self.pool = ThreadPoolExecutor(threads)

    def reset(self) -> np.ndarray:
        for i in range(self.n):
            self._reset_one(i)
        return self.obs

    def step(self, actions: np.ndarray):
        """Returns views that are overwritten by the next call: copy what you keep."""
        list(self.pool.map(lambda idx: self._step_chunk(idx, actions), self.chunks))
        return self.obs, self.reward, self.truncated

    def _randomize(self, i: int) -> None:
        """Give robot i its own servos, weights and table."""
        m, nom, rng, r = self.models[i], self.nominal, self.rngs[i], self.r
        strength = rng.uniform(*r.servo_strength)
        speed = rng.uniform(*r.servo_speed)
        m.actuator_forcerange[:] = nom.actuator_forcerange * strength
        m.dof_damping[self.servo_dofs] = nom.dof_damping[self.servo_dofs] * strength / speed
        for body, scale in [(b, rng.uniform(*r.part_mass)) for b in self.parts] + \
                           [(self.battery, rng.uniform(*r.battery_mass))]:
            m.body_mass[body] = nom.body_mass[body] * scale
            m.body_inertia[body] = nom.body_inertia[body] * scale
        m.geom_friction[:, 0] = rng.uniform(*r.friction)
        mujoco.mj_setConst(m, self.datas[i])  # refresh what MuJoCo precomputes from the weights
        self.offset[i] = rng.uniform(-r.servo_offset, r.servo_offset, ACT_DIM)
        self.delay[i] = round(rng.uniform(*r.command_delay) * self.substeps)

    def _reset_one(self, i: int) -> None:
        rng = self.rngs[i]
        self._randomize(i)
        servos = rng.uniform(-self.travel, self.travel, ACT_DIM)
        place(self.models[i], self.datas[i], quat=rng.normal(size=4), servos=servos)
        self.imus[i].reset(self.datas[i])
        self.cmd[i] = servos
        self.prev_action[i] = servos / self.travel
        self.t[i] = 0
        self.ep_return[i] = 0
        self.obs[i] = make_obs(self.imus[i].up, np.zeros(3), servos, self.travel)

    def _step_chunk(self, idxs: range, actions: np.ndarray) -> None:
        for i in idxs:
            m, d = self.models[i], self.datas[i]
            a = np.clip(actions[i], -1, 1)
            cmd = np.array(advance_command(self.cmd[i], a, self.travel))
            motion = command_motion(cmd, self.cmd[i])
            self.cmd[i] = cmd
            # The servos keep following the previous command for a moment, then the new one.
            if self.delay[i]:
                mujoco.mj_step(m, d, nstep=self.delay[i])
            d.ctrl[:] = np.clip(cmd + self.offset[i], -self.travel, self.travel)
            mujoco.mj_step(m, d, nstep=self.substeps - self.delay[i])

            # Reward, from the true state.
            up = 1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2)  # 1 level, -1 upside down
            q1, q2 = d.qpos[QPOS_SERVOS]
            arm_up = math.cos(q1) * math.cos(q2)  # 1 when the arm is straight
            level = up > 0.95
            jerk = float(np.sum((a - self.prev_action[i]) ** 2))
            r = 0.5 * (1 + up) + (0.5 * arm_up if level else 0.0)
            r -= 0.05 * jerk + (0.15 if level else 0.02) * motion
            self.reward[i] = 0.1 * r
            self.ep_return[i] += self.reward[i]
            self.prev_action[i] = a
            self.t[i] += 1

            # Observation, from the sensors.
            obs = make_obs(*self.imus[i].read(d), cmd, self.travel)
            self.truncated[i] = self.t[i] >= self.episode_steps
            if self.truncated[i]:
                self.final_obs[i] = obs
                self.final_return[i] = self.ep_return[i]
                # Standing: base level, arm within about 20 degrees of straight up (a horn
                # that sits a few degrees off cannot do better), command all but still.
                self.final_level[i] = up > 0.99
                self.final_standing[i] = up > 0.99 and arm_up > 0.94 and motion < 0.05
                self._reset_one(i)
            else:
                self.obs[i] = obs
