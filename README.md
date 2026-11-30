# Stander

A two-servo robot that stands itself back up, however you put it down. Its
brain is a small neural network that learned the trick in a simulator and
was then copied onto a microcontroller.

![Stander getting up in the simulator](media/standup.gif)

That copy step is called **sim-to-real**, and it is where robot learning
projects usually go wrong: the policy works in the simulator and falls over
on the desk. Stander is about the smallest robot that makes you do it
properly, in four steps:

| Step | What happens | Where |
|---|---|---|
| 1. Print | four parts and two small horns, no supports, no extra hardware | `print/` |
| 2. Simulate | the same robot in MuJoCo | `sim/robot.xml` |
| 3. Train | a few minutes on a laptop, no graphics card | `sim/env.py`, `sim/train.py` |
| 4. Transfer | copy the network onto an ESP32 running MicroPython | `sim/export.py`, `firmware/` |

**Try it now, no robot needed.** With [uv](https://docs.astral.sh/uv/)
installed, this one line downloads everything and opens the simulated robot
with a trained policy at the controls:

```
uv run python -m sim.play
```

Double-click a part, then hold Ctrl and right-drag to knock it over. Two
seconds later it gets up.

> **Status.** One robot has been built, and it works. Running the firmware in
> this repo, it was knocked over six times, and each time it lay for two
> seconds and was standing again within one. The policy has been trained once
> more since then, for the same robot, and loaded onto it, but not knocked
> over yet. Only that one robot exists, so treat the calibration notes as a
> first draft.

## What you need

- About 60 g of PLA and a printer with a 0.4 mm nozzle
- 2 x SG90 9 g micro servos, with the screws from their bags. Their horns are
  not needed: the robot prints its own
- An ESP32-C6 board. The tray is sized for one of 46.5 x 23 mm; for another
  size see "Change the parts"
- A GY-521 board (MPU-6050 gyro and accelerometer)
- Two M3 x 6 mm screws, thin wire and a soldering iron
- A USB cable to the board, which is also its power
- [uv](https://docs.astral.sh/uv/). Everything here is Python, and uv fetches
  the rest

Every command below is run from this folder. The first `uv run` downloads
what it needs.

## 1. Print it

Open `print/stander_plate.3mf` in Bambu Studio, or put the files in
`print/stl/` into any slicer. They already lie the way they should print:
0.2 mm layers, no supports, about 1 h 40 min. Assembly is in
[print/README.md](print/README.md).

## 2. Meet the simulated robot

```
uv run python -m sim.play --sliders     # move the two servos yourself, under "Control"
uv run python -m sim.play               # the trained policy: knock it over and watch
```

To knock it over, double-click a part, then hold Ctrl and right-drag.

**The simulated robot is one file, `sim/robot.xml`.** Open it: it is a
handful of boxes with the sizes and weights of the real parts, two joints,
and two servos. The printed parts you see in the window are drawn on top and
take no part in the physics.

The sizes come from the design. What a drawing cannot tell you is what each
part weighs, how strong and fast the servos are and how grippy the table is,
so those numbers in the file are estimates. Weigh your robot and compare with
`uv run python -m sim.robot`. The closer the file is to your robot, the
smaller the gap the policy has to cross.

## 3. Train it

```
uv run python -m sim.train              # about 4 minutes -> out/policy.pt
uv run python -m sim.play               # watch what it learned
uv run python -m sim.play --test        # score it on 2000 robots it has never met
```

A trained `out/policy.pt` is included, so you can skip the first line.

Fifty times a second the policy gets eight numbers: which way is up as the
base sees it (3), how fast the base is turning (3), and the two servo angles
it last asked for. It answers with two: where each servo should head. It is
rewarded for a level base, then for a straight arm, and loses a little for
moving when it does not need to. `sim/env.py` is the task and
`firmware/brain.py` is what the policy senses and acts through. Those are the
two files to read.

### The two things that make it transfer

**Same senses, same code.** The simulator knows exactly which way is up. The
robot does not: it has a gyro that drifts and an accelerometer that is thrown
off every time the arm swings. So the simulated policy is never shown the
truth. It is shown what the robot's own sensor code would produce, by running
that code (`update_up`) on a simulated gyro and accelerometer. The same goes
for the output: `advance_command` turns the policy's answer into a servo
command. Both are in `firmware/brain.py`, and that one file is what the robot
runs and what the simulator imports. If the policy cannot tell the simulator
from the robot, it behaves the same on both.

**Never the same robot twice.** Your servos are not exactly as strong as the
model says, and your sensor is not mounted perfectly square. So every
training episode gets a slightly different robot. This is called domain
randomization, and the ranges are in `Randomization`:

| What varies | Range |
|---|---|
| servo strength | 60 % to 180 % |
| servo speed | 70 % to 140 % |
| servo centre | up to 6 degrees off |
| delay before a command takes hold | 0 to 20 ms |
| what is in the battery bay | 2 to 16 g: nothing much to a heavy empty holder |
| each printed part's weight | 90 % to 110 % |
| table friction | 0.35 to 1.0 |
| sensor mounting | up to 3 degrees off square |
| sensor noise and bias | see the file |

A policy that stands all of those up has not memorised one robot.

### Does it matter? Measure it.

Train a second policy on the one perfect robot only, then test both on
robots neither has met:

```
uv run python -m sim.train --exact --out out/policy_exact.pt
uv run python -m sim.play --test --policy out/policy_exact.pt
uv run python -m sim.play --test
```

| Trained on | Ends standing: the one perfect robot | Ends standing: randomized robots |
|---|---|---|
| one perfect robot | 100.0 % | 98.2 % |
| randomized robots | 100.0 % | 98.0 % |

That is 2000 test episodes each, from one training run each. For this robot,
in the simulator, the two come out the same: the task is forgiving enough
that a policy trained on one robot copes with the others. It was not always
so. With an earlier, larger network the one-robot policy scored 60 %, and
what it scores changes from run to run. The habit to take away is the
comparison itself: test on robots the policy was not trained on, before you
blame the hardware.

## 4. Put it on the robot

The robot runs MicroPython, so its firmware is three small Python files:

| File | What it is |
|---|---|
| `firmware/brain.py` | the brain: the same file the simulator imported while training |
| `firmware/policy.py` | the trained network's numbers, written by `sim.export` |
| `firmware/main.py` | the hardware: sensor in, servo pulses out, and your robot's settings |

### The network is just arithmetic

Running a neural network on a microcontroller sounds like a job for a
library. For one this small it is a loop. This is all of it, from
`firmware/brain.py`:

```python
for i in range(len(biases)):
    row = weights[i]
    total = biases[i]
    for j in range(len(x)):
        total += row[j] * x[j]
    y.append(total if k == last else math.tanh(total))
```

Multiply, add, squash. `weights` and `biases` are the numbers training
produced: 866 of them.

### When it gets up

The policy knows how to get up, not when. Left running all the time it fights
back the instant you touch the robot, and it keeps trimming the arm while
standing, which on real servos is a restless robot. So two plain rules sit
round it (`rest_or_wake` in `firmware/brain.py`):

- asleep, it wakes once it has lain knocked over for two seconds
- awake, it goes back to sleep once the base has been level and still for one

Asleep, the arm is held straight, and after a second the firmware stops
sending servo pulses altogether: a hobby servo with no pulses stays where it
is and goes quiet.

### Export

```
uv run python -m sim.export             # out/policy.pt -> firmware/policy.py
```

This also checks that `firmware/brain.py`, doing the arithmetic with plain
loops, gives the same answers as PyTorch did in training. After that, what is
left to go wrong is what a simulator cannot check: wiring, which way things
face, and physics the model missed.

### Wire

![Top view of the open tray with every wire drawn in](print/wiring.png)

| From | To |
|---|---|
| both servo red wires | the board's `5V` pad |
| both servo brown wires | a board `GND` pad |
| servo 1 (on the lid) orange wire | `GPIO18` |
| servo 2 (on the yoke) orange wire | `GPIO19` |
| GY-521 `VCC` / `GND` | board `3V3` / `GND` |
| GY-521 `SDA` / `SCL` | `GPIO0` / `GPIO14` |

The pins are named at the top of `firmware/main.py`; if your board does not
bring those four out, use any free ones and change the numbers there.

Plugged into USB, the `5V` pad carries the cable's 5 V and that runs
everything.

The tray also has room for one 18650 cell in a holder, to run it untethered.
That is a project for after it works on the cable. 47 g low in the base makes
it a different robot, so put the weight in `sim/robot.xml`, score the policy
again with `--test`, and train again if the score has dropped. Read the
cautions in [print/README.md](print/README.md) before wiring a cell.

### Flash

Once only, put MicroPython on the board. Download the `.bin` for the
ESP32-C6 from [micropython.org](https://micropython.org/download/ESP32_GENERIC_C6/),
plug into the board's USB socket (if it has two, the one marked `USB`, not
`UART`), then:

```
uv run esptool erase-flash
uv run esptool write-flash 0 ESP32_GENERIC_C6-*.bin
```

Then copy the three files across. Do this again whenever you change one:

```
uv run mpremote cp firmware/main.py firmware/brain.py firmware/policy.py : + reset
uv run mpremote           # watch what it prints; Ctrl-] to leave
```

If either stops with a timeout or "port busy", something else has the board's
serial port open: close it and try again.

What the robot does when switched on is set by `MODE`, near the top of
`firmware/main.py`:

| `MODE` | What it does | For |
|---|---|---|
| `"centre"` | holds both servos at their centre | fitting the horns |
| `"pattern"` | policy off, a slow test pattern | the checks under "Calibrate" |
| `"stand"` | runs the policy | the finished robot |

After power-on the arm goes straight, and the robot waits until it has been
left alone for a second: that is when it measures the gyro's resting error
and which way is up. Twice a second it then prints a line like

```
up 0 0 100   servos 0 0   asleep   step 1600 us
```

`up` is in hundredths, so `0 0 100` means the base is level. `servos` is
the two commanded angles in degrees. The number at the end is how long one
decision takes: under 2000 asleep and about 13000 while the network is
running, and it has to stay under the 20000 there are between servo pulses.

### Calibrate

Set `MODE = "pattern"` and copy `main.py` across again. The policy is now off
and the arm repeats a slow pattern: straight up, lean with servo 1, straight
up, lean with servo 2.

1. **Sensor axes.** Standing on its base it should print `up 0 0 100`. Held
   with its USB end down: `100 0 0`. Held with the side wall next to the
   board down: `0 100 0`. If not, change `IMU_AXIS` and `IMU_SIGN` until all
   three are right.
2. **Servo centres.** While the pattern is at "straight up", the arm should
   be. If a joint leans, take its horn off and refit it one tooth over, then
   adjust `CENTRE_US` for what is left.
3. **Servo directions.** The first lean should be toward the end of servo 1
   that its cable comes out of, the second toward the side servo 1's horn is
   on. If either goes the other way, flip the sign of that servo's
   `US_PER_RAD`.

Set `MODE = "stand"`, copy it across, and tip it over.

## When it works in the simulator and not on your desk

Each line is a way the real robot differs from the simulated one, and where
to fix it.

| What you see | Likely cause | Fix |
|---|---|---|
| leans the arm the wrong way | a sensor axis or servo direction is flipped | calibration steps 1 and 3 |
| tries, but cannot lift itself | servos weaker than the model | lower the servo's `forcerange` in `sim/robot.xml`, retrain |
| overshoots and rocks | servos slower than the model, or more delay | raise the servo's `damping`, widen `command_delay`, retrain |
| twitches while getting up | sensor noisier than the model | raise `gyro_noise` and `accel_noise`, retrain |
| gets up, then tips again | heavier or taller than the model | weigh the parts, correct the masses in `sim/robot.xml`, retrain |
| restarts when the arm pushes | the supply sagging under load | a shorter USB cable or a stronger port, and a capacitor across the servo power |

## Change the parts

`print/step/` has every part as a STEP file, which is the format CAD programs
can properly edit (an STL is only a skin of triangles). Open one, change it,
export an STL and print it.

If you change something that affects how the robot moves, such as the size of
the base or the length of the arm, change the matching box in `sim/robot.xml`
as well, and train again: a different robot needs a different policy.

## Files

```
sim/robot.xml                 the simulated robot, and the numbers you have to measure
sim/robot.py                  loads it
sim/env.py                    the task: senses, actions, reward, randomization
sim/train.py                  the network, and PPO to train it
sim/play.py                   watch it, test it, redraw the picture above
sim/export.py                 policy -> firmware/policy.py

firmware/brain.py             the brain: runs on the robot and in the simulator
firmware/policy.py            the trained network (written by sim.export)
firmware/main.py              hardware: sensor in, servo pulses out

print/                        STL, 3MF and STEP files, and the assembly guide
```
