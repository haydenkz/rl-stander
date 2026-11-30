"""The robot's brain. This one file runs in two places: on the robot, under
MicroPython, and in the simulator on your computer (sim/env.py and
sim/play.py import it).

That is the point of it. A policy trained in a simulator only works on a real
robot if, as far as the policy can tell, the two are the same place, and the
surest way to arrange that is for what feeds the policy and what carries out
its answers to be the same code on both.

Plain Python, so that MicroPython can run it: nothing but the math module.
Vectors are lists or tuples of floats.
"""

import math

CONTROL_HZ = 50  # steps per second, the rate hobby servos take commands at
DT = 1 / CONTROL_HZ
SLEW = 1.8  # rad/s, top speed of the commanded angle (about 100 deg/s: unhurried)
SMOOTH = 0.3  # fraction of the remaining distance the command covers per step
GYRO_SCALE = 10.0  # rad/s that reads as 1.0 to the policy
ACCEL_TRUST = 0.04  # how far each accelerometer reading pulls the "up" estimate
GRAVITY = 9.81
WAKE_LEVEL = 0.85  # "up" z below this (leaning more than about 30 degrees) is knocked over
WAKE_AFTER = 2.0  # s it stays knocked over before it gets up
REST_LEVEL = 0.98  # "up" z above this (within about 11 degrees of level) ...
REST_GYRO = 0.5  # ... and turning slower than this, rad/s ...
REST_AFTER = 1.0  # ... for this many seconds, and it is standing: the policy rests


def update_up(up, gyro, accel):
    """One step of the robot's sense of which way is up.

    The gyro says how the base turned since last time, so the old answer is
    turned to match. That is quick and smooth but drifts. The accelerometer
    feels gravity directly, which does not drift but is swamped whenever the
    robot is shoved, dropped or swinging its arm. So the gyro does the work
    and the accelerometer nudges the result, and only when what it feels is
    about the size of gravity.
    """
    ux, uy, uz = up
    gx, gy, gz = gyro
    # A fixed direction, seen from a body turning one way, appears to turn the other way.
    ux, uy, uz = (ux + DT * (uy * gz - uz * gy),
                  uy + DT * (uz * gx - ux * gz),
                  uz + DT * (ux * gy - uy * gx))
    ax, ay, az = accel
    size = math.sqrt(ax * ax + ay * ay + az * az)
    if 0.85 * GRAVITY < size < 1.15 * GRAVITY:
        ux += ACCEL_TRUST * (ax / size - ux)
        uy += ACCEL_TRUST * (ay / size - uy)
        uz += ACCEL_TRUST * (az / size - uz)
    n = math.sqrt(ux * ux + uy * uy + uz * uz)
    return ux / n, uy / n, uz / n


def make_obs(up, gyro, cmd, travel):
    """The eight numbers the policy sees, all roughly between -1 and 1: which
    way is up, how fast the base is turning, and the two servo angles it last
    asked for (a hobby servo reports nothing back, so that is all it knows)."""
    return [up[0], up[1], up[2],
            _clamp(gyro[0] / GYRO_SCALE, -3, 3), _clamp(gyro[1] / GYRO_SCALE, -3, 3),
            _clamp(gyro[2] / GYRO_SCALE, -3, 3),
            cmd[0] / travel, cmd[1] / travel]


def run_network(layers, x):
    """The trained network: eight numbers in, two out.

    This is all "inference" is for a network this size. Each layer multiplies
    its inputs by the numbers training produced and adds them up, and every
    layer but the last squashes the result with tanh. layers is a list of
    (weights, biases), one pair per layer.
    """
    last = len(layers) - 1
    for k in range(last + 1):
        weights, biases = layers[k]
        y = []
        for i in range(len(biases)):
            row = weights[i]
            total = biases[i]
            for j in range(len(x)):
                total += row[j] * x[j]
            y.append(total if k == last else math.tanh(total))
        x = y
    return x


def advance_command(cmd, action, travel):
    """Ease the servo command toward the angle the policy asks for (each action
    is from -1 to 1, a fraction of travel): speed-limited when far, gentle
    when close.

    The gentle part matters. Without it a policy can flip the command back and
    forth at full speed every step, which shows up as the arm buzzing.
    """
    step = SLEW / CONTROL_HZ
    out = []
    for k in range(len(cmd)):
        target = _clamp(action[k], -1, 1) * travel
        out.append(cmd[k] + _clamp(SMOOTH * (target - cmd[k]), -step, step))
    return out


def rest_or_wake(awake, count, up, gyro):
    """Whether the policy has the servos this step. Returns (awake, count).

    The policy knows how to get up, not when. Left running all the time it
    fights back the instant the robot is touched and keeps trimming the arm
    while standing, which on real servos is a restless robot. So it sleeps
    until the robot has lain knocked over for WAKE_AFTER seconds, and goes
    back to sleep once the base has been level and still for REST_AFTER.
    count is how many steps in a row the reason to change has held.
    """
    if awake:
        fastest = max(abs(gyro[0]), abs(gyro[1]), abs(gyro[2]))
        met = up[2] > REST_LEVEL and fastest < REST_GYRO
        steps = REST_AFTER * CONTROL_HZ
    else:
        met = up[2] < WAKE_LEVEL
        steps = WAKE_AFTER * CONTROL_HZ
    count = count + 1 if met else 0
    if count >= steps:
        return not awake, 0
    return awake, count


class Brain:
    """What the robot remembers from one step to the next."""

    def __init__(self, layers, travel):
        self.layers = layers  # the trained network
        self.travel = travel  # how far a servo may be sent each side of centre, rad
        self.up = (0.0, 0.0, 1.0)  # which way is up, as the base sees it
        self.cmd = [0.0, 0.0]  # the servo angles it last asked for, rad
        self.awake = False  # the policy has the servos; asleep, the arm is held straight
        self.count = 0

    def step(self, gyro, accel):
        """One 20 ms tick: gyro (rad/s) and accelerometer (m/s2) in, servo angles (rad) out."""
        self.up = update_up(self.up, gyro, accel)
        self.awake, self.count = rest_or_wake(self.awake, self.count, self.up, gyro)
        action = (0.0, 0.0)  # asleep: arm straight
        if self.awake:
            action = run_network(self.layers, make_obs(self.up, gyro, self.cmd, self.travel))
        self.cmd = advance_command(self.cmd, action, self.travel)
        return self.cmd


def _clamp(x, lo, hi):
    return min(max(x, lo), hi)
