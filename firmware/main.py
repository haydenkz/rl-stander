"""Stander's firmware: MicroPython on an ESP32-C6.

This file is the hardware half: read the sensor, move the servos. Everything
the robot decides is in brain.py, which is the same file the simulator ran,
and the trained network is in policy.py.

Copy the three files to the board and it runs when switched on:

    uv run mpremote cp firmware/main.py firmware/brain.py firmware/policy.py : + reset

The settings you may need to change come first, then the sensor and the
servos, then the loop that runs fifty times a second.
"""

import gc
import math
import struct
import time

from machine import I2C, PWM, Pin

import policy
from brain import CONTROL_HZ, GRAVITY, WAKE_LEVEL, Brain, advance_command, update_up

# ---- wiring ---------------------------------------------------------------

SERVO_PINS = (18, 19)  # servo 1 (on the lid), servo 2 (on the yoke)
SDA_PIN, SCL_PIN = 0, 14

# ---- what it does when switched on ----------------------------------------
#   "stand"    the finished robot: gets up when it has been knocked over
#   "centre"   holds both servos at centre, for fitting the horns
#   "pattern"  policy off, slow test pattern, for the checks in the README

MODE = "stand"

# ---- your robot's quirks (README, "Calibrate") ----------------------------

# Robot axes: x runs along the base away from the USB end, y is to the left
# when you look along x, z is up through the lid. For each of them, which
# sensor axis lies along it (0 = X, 1 = Y, 2 = Z) and which way it points.
IMU_AXIS = (0, 1, 2)
IMU_SIGN = (+1, +1, +1)

# The pulse length that centres each servo, and how much longer it gets per
# radian. Flip the sign of the second number if that servo turns the wrong way.
CENTRE_US = (1435, 1500)
US_PER_RAD = (680, -680)  # about 2100 microseconds across 180 degrees

# ---- sensor: an MPU-6050 on a GY-521 board --------------------------------

MPU = 0x68
ACCEL_PER_COUNT = GRAVITY / 8192  # m/s2, at the 4 g range set below
GYRO_PER_COUNT = math.pi / 180 / 32.8  # rad/s, at the 1000 deg/s range
NO_SENSOR = "MPU-6050 not answering, or sending only zeros: check SDA, SCL, 3V3 and GND"

i2c = I2C(0, sda=Pin(SDA_PIN), scl=Pin(SCL_PIN), freq=400_000)
data = bytearray(14)  # accelerometer x y z, temperature, gyro x y z: two bytes each


def wake_sensor():
    """Wake the sensor and set its ranges. It powers up asleep and takes a
    moment before it listens at all, so this is sent again whenever a reading
    shows it is needed, not once."""
    try:
        i2c.writeto_mem(MPU, 0x6B, b"\x01")  # wake up, clock from the gyro
        i2c.writeto_mem(MPU, 0x1A, b"\x04")  # built-in low-pass filter, about 20 Hz
        i2c.writeto_mem(MPU, 0x1B, b"\x10")  # gyro range 1000 deg/s
        i2c.writeto_mem(MPU, 0x1C, b"\x08")  # accelerometer range 4 g
    except OSError:
        pass


def read_sensor():
    """The gyro (rad/s) and accelerometer (m/s2) in robot axes, or None when
    the sensor does not answer or answers with nothing but zeros: that is a
    sensor still asleep, after power-up or a dip in its supply."""
    try:
        i2c.readfrom_mem_into(MPU, 0x3B, data)
    except OSError:
        wake_sensor()
        return None
    if not any(data):
        wake_sensor()
        return None
    counts = struct.unpack(">7h", data)
    accel = [IMU_SIGN[k] * counts[IMU_AXIS[k]] * ACCEL_PER_COUNT for k in range(3)]
    gyro = [IMU_SIGN[k] * counts[4 + IMU_AXIS[k]] * GYRO_PER_COUNT for k in range(3)]
    return gyro, accel


# ---- servos ---------------------------------------------------------------

# The chip sends each servo fifty pulses a second by itself. The length of the
# pulse is the angle, and a length of zero is no pulse at all.
servos = [PWM(Pin(pin), freq=50) for pin in SERVO_PINS]


def move(angles):
    for k in range(2):
        us = min(max(CENTRE_US[k] + US_PER_RAD[k] * angles[k], 500), 2500)
        servos[k].duty_ns(int(us * 1000))


move((0, 0))  # at once: a new output starts half on, half off, which no servo understands


def relax():
    """Stop the pulses. A hobby servo that gets none stays where it is and goes quiet."""
    for servo in servos:
        servo.duty_ns(0)


def test_pattern(step):
    """What the arm does in "pattern" mode, as an action for advance_command:
    straight up for two seconds, lean with servo 1, straight up, lean with
    servo 2, and round again."""
    lean = 0.5 / policy.TRAVEL  # 0.5 rad, about 30 degrees
    return ((0, 0), (lean, 0), (0, 0), (0, lean))[step // (2 * CONTROL_HZ) % 4]


# ---- the loop -------------------------------------------------------------

PERIOD_US = 1_000_000 // CONTROL_HZ
STILL_BAND = 0.05  # rad/s: left alone, the gyro wanders less than this over a second


def wait(due):
    """Sleep until the next step is due and return when the one after that is.
    If this step overran, start the rhythm again from now instead of rushing
    to catch up."""
    due = time.ticks_add(due, PERIOD_US)
    left = time.ticks_diff(due, time.ticks_us())
    if left > 0:
        time.sleep_us(left)
        return due
    return time.ticks_us()


def settle():
    """The start-up. Hold the arm straight, because a hobby servo cannot say
    where it is, so the only known position is one it has been sent to. Return
    once the robot has been left alone for a second, with the gyro's average
    over that second, which is its resting error, and the accelerometer's,
    which is which way is up."""
    due = time.ticks_us()
    while True:
        gyros, accels = [], []
        for _ in range(CONTROL_HZ):
            reading = read_sensor()
            if reading:
                gyros.append(reading[0])
                accels.append(reading[1])
            move((0, 0))
            due = wait(due)
        if not gyros:
            print(NO_SENSOR)
            continue
        wander = max(max(g[k] for g in gyros) - min(g[k] for g in gyros) for k in range(3))
        if len(gyros) > CONTROL_HZ // 2 and wander < STILL_BAND:
            gyro_rest = [sum(g[k] for g in gyros) / len(gyros) for k in range(3)]
            ax, ay, az = [sum(a[k] for a in accels) for k in range(3)]
            size = math.sqrt(ax * ax + ay * ay + az * az)
            return gyro_rest, (ax / size, ay / size, az / size)


def main():
    wake_sensor()
    brain = Brain(policy.LAYERS, policy.TRAVEL)
    gyro_rest, brain.up = settle()

    asleep_for = 0  # steps spent standing asleep
    step = 0
    due = time.ticks_us()
    while True:
        began = time.ticks_us()
        reading = read_sensor()
        if reading:
            gyro, accel = reading
            gyro = [gyro[k] - gyro_rest[k] for k in range(3)]
            if MODE == "stand":
                brain.step(gyro, accel)
            else:
                brain.up = update_up(brain.up, gyro, accel)
                if MODE == "pattern":
                    brain.cmd = advance_command(brain.cmd, test_pattern(step), brain.travel)
        took = time.ticks_diff(time.ticks_us(), began)

        # Standing asleep, the servos are sent nothing after the first second.
        # Any other time they get the command, which with no sensor reading is
        # the last one.
        if MODE == "stand" and not brain.awake and brain.up[2] > WAKE_LEVEL:
            asleep_for += 1
        else:
            asleep_for = 0
        if asleep_for <= CONTROL_HZ:
            move(brain.cmd)
        else:
            relax()

        if step % (CONTROL_HZ // 2) == 0:  # twice a second, over USB
            if reading:
                # "up" in hundredths: 0 0 100 means the base is level. Servos in degrees.
                print("up", round(brain.up[0] * 100), round(brain.up[1] * 100), round(brain.up[2] * 100),
                      "  servos", round(math.degrees(brain.cmd[0])), round(math.degrees(brain.cmd[1])),
                      "  awake" if brain.awake else "  asleep", "  step", took, "us")
            else:
                print(NO_SENSOR)
        gc.collect()  # tidy memory now, every step, rather than in one long pause later
        step += 1
        due = wait(due)


main()
