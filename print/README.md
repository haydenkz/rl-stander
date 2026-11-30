# Stander: printing and assembly

<img src="preview.png" alt="Stander assembled, standing" width="360">

Four printed parts and two small printed horns. The only hardware is the
screws in the two servo bags (two mounting screws and one horn screw per
servo; the horns in the bags are not used), seven short pieces of 1.75 mm
filament used as pins, and two M3 x 6 mm screws for the IMU.

| File | What it is | Prints |
|---|---|---|
| `stl/tray.stl` | floor and walls of the base | as it stands |
| `stl/lid.stl` | sliding lid with the servo-1 pedestal | flat side down |
| `stl/yoke.stl` | turned by servo 1, carries servo 2 | upside down, servo box on the bed |
| `stl/arm.stl` | turned by servo 2 | on its side |
| `stl/horns.stl` | six horns, two in each of three hole sizes | outer face down, 7 minutes |
| `stl/fit_test.stl` | a cut-down copy of the pedestal | 13 minutes, see below |
| `stander_plate.3mf` | everything but the fit test, on one plate | open in Bambu Studio |
| `step/` | every part, and the whole robot, as STEP files | for editing in a CAD program |

Every STL already lies the way it should print. Standard 0.20 mm profile,
no supports, PLA. Everything on one plate: about 1 h 40 min and 57 g.

<img src="preview_plate.png" alt="The parts as they lie on the print bed" width="480">

To look at it and move the joints: `uv run python -m sim.play --sliders` (from the project folder).

## Print these three first

`fit_test.stl`, `arm.stl` and `horns.stl` (about half an hour together). With
one servo they check every fit that matters:

- the servo pushes into the opening and its two screws bite
- a horn pushes onto the servo's shaft and stays there (see below)
- that horn drops into the pocket in the arm's thick leg
- the arm's thin leg springs over the cone

The horns take the place of the ones in the servo bag, which come in too many
shapes to design a pocket for. Each is pressed onto the toothed shaft, and the
teeth bite into the plastic. How tight that is depends on your printer and
your servo to within a tenth of a millimetre, so there are three hole sizes,
marked with dots on the outer face: one dot is the tightest, three the
loosest. Start with two dots. The right one needs a firm push, goes all the
way down, and cannot be turned on the shaft by hand. You need two of the same
size, and the other four are spares.

If something is tight or sloppy, open that part from `step/` in a CAD
program and adjust the opening.

## Assembly

1. Servo 1: feed its lead through the opening in the pedestal, push the servo
   in bottom first, and put in its two screws without tightening them.
2. Yoke: put the leg with the large hole over the servo shaft, then spring
   the thin leg over the cone on the back of the pedestal. Push a piece of
   filament through the thin leg into the cone until it stops, and cut it
   flush. Now tighten the two servo screws. The yoke swings freely for now:
   its horn goes in last.
3. Servo 2 goes into the box on the yoke the same way, and the arm goes on
   like the yoke did.
4. Servo 2's lead leaves the open end of the box on the thin-leg side. Tie it
   to the two notches in that leg, then take both leads down through the slot
   in the lid.
5. Tray (picture below): the battery holder, if you fit one, lies in the middle row, between
   the two low walls. In the row on one side of it the board sits on its four
   posts, parts up, with its USB end at the opening. Push a piece of filament
   down through each mounting hole into the post, cut it off a millimetre
   proud, and flatten the top with the soldering iron. The IMU goes in the
   corner beyond the board with its two holes at the end wall: one M3 screw
   into the round hole, the other into the slot. The narrow row on the other
   side of the battery is for the wiring. The servo leads come down between
   the board and the IMU.
6. Slide the lid in from the USB end and push a piece of filament down the
   small hole in the corner of the lid to lock it.
7. The horns go on last, with the servos switched on, because a servo has to
   be at its centre when its horn is fitted. Put the firmware on the board
   with `MODE = "centre"` (main README, "Flash") and leave it plugged in: both
   servos turn to their centre and hold. Stand the yoke and the arm straight
   up. In each thick leg, push a printed horn through the large hole onto the
   shaft, open end first, with its arm lying in the pocket, and fit the
   servo's horn screw; its head sinks into the horn.

<img src="preview_inside.png" alt="The tray with the lid off: battery, board and IMU" width="480">

## Wiring

<img src="wiring.png" alt="Top view of the open tray with every wire drawn in" width="640">

- Leave the header pins off the board and the IMU and solder the wires
  straight to the pads, pushed in from the top and trimmed short underneath.
  Both boards sit on posts 4 mm above the floor, so the solder joints under
  them touch nothing. Solder before you mount them.
- Thread both servo leads down through the slot in the lid before you solder
  them, and leave about 10 cm of each inside. The lid then slides off without
  unsoldering anything.
- Both servo red wires go to the board's 5V pad and both brown wires to GND.
  Plugged into USB, that pad carries the cable's 5 V.
- A capacitor of 470 µF or more across the servo power, red to brown, stops
  the board restarting when a servo stalls. It fits in the spare channel.

The picture also shows a battery, which is optional and for later: the robot
runs from the USB cable. If you do fit an 18650 cell:

- Its + goes to the same 5V (or VIN) pad, which feeds the board's regulator,
  and its - to GND. Never to 3V3: a full cell is 4.2 V and the chip's limit
  is 3.6 V.
- Take the cell out before plugging in USB, unless your board has an input
  made for a battery. On many boards the 5V pad is joined straight to the USB
  socket, and USB would then push 5 V into the cell.
- It is 47 g low in the base, which makes it a different robot. Put the
  weight in `sim/robot.xml`, score the policy again, and train again if the
  score has dropped (main README, "Wire").

The firmware keeps both servos within 90 degrees each side of centre. Just
past that, the fork of servo 1 touches the lid.

## What it is sized for

- Servos: SG90 size, case 22.5 x 12.2 mm, 32.3 mm across the tabs, shaft
  4.8 mm across its teeth and 3.2 mm long.
- Board: a 40 x 23 mm circuit board, 46.5 mm long with the radio module's
  antenna overhanging the far end. Four 2 mm mounting holes, 34 mm apart
  along it and 16 mm across. It sits parts up; the opening for the USB plug
  is 21 mm wide and reaches 11.5 mm up from the floor.
- Battery, if you fit one: one 18650 cell in a holder of up to 78 x 22 x 21 mm, cell
  included. Holders differ by a millimetre or two, so measure yours.
- IMU: 20 x 16 mm, with two 3 mm mounting holes along one long edge. The
  slot takes holes anywhere from 12 to 16 mm apart.
- Wires are soldered. There is 22 mm of height under the lid.

If yours differ, the tray and the lid are the two parts to change:
`step/tray.step` and `step/lid.step`.

With a cell fitted, it is the heaviest thing in the robot, and it sits near
the middle of the base on purpose. Against one wall, the robot could not get
up from that side.
