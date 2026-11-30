"""Write the trained policy where the robot can read it.

    uv run python -m sim.export            # out/policy.pt -> firmware/policy.py

firmware/policy.py holds the network's numbers as plain Python lists, and the
servo travel the policy was trained with. Before writing it, this checks that
firmware/brain.py, which does the arithmetic with nothing but loops, gives the
same answers as PyTorch did in training.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from firmware.brain import run_network

from .env import OBS_DIM
from .robot import load, travel
from .train import as_lists
from .train import load as load_policy

OUT = Path("firmware/policy.py")


def _rows(rows: list[list[float]], indent: str) -> str:
    return "".join(f"{indent}[{', '.join(f'{x:.7g}' for x in row)}],\n" for row in rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--policy", type=Path, default=Path("out/policy.pt"))
    args = ap.parse_args()

    agent = load_policy(args.policy)
    layers = as_lists(agent)

    obs = np.random.default_rng(0).uniform(-1.5, 1.5, (500, OBS_DIM)).astype(np.float32)
    with torch.no_grad():
        trained = agent.actor(torch.from_numpy(obs)).numpy()
    plain = np.array([run_network(layers, row.tolist()) for row in obs])
    worst = float(np.abs(plain - trained).max())
    if worst > 1e-4:
        raise SystemExit(f"firmware/brain.py disagrees with the trained network by {worst:.3g}: not written")

    sizes = [len(layers[0][0][0])] + [len(biases) for _, biases in layers]
    text = (f"# Written by sim/export.py from {args.policy}. Do not edit: train and export again instead.\n"
            f"\nTRAVEL = {travel(load(drawn=False)[0]):.9f}  # how far a servo may be sent each side of centre, rad\n"
            f"\n# The network, {' -> '.join(map(str, sizes))}: one (weights, biases) pair per layer.\nLAYERS = [\n")
    for weights, biases in layers:
        text += f"    ([\n{_rows(weights, '        ')}    ], [{', '.join(f'{x:.7g}' for x in biases)}]),\n"
    OUT.write_text(text + "]\n")
    count = sum(len(biases) * (len(weights[0]) + 1) for weights, biases in layers)
    print(f"wrote {OUT}: a {' -> '.join(map(str, sizes))} network, {count} numbers")
    print(f"firmware/brain.py and PyTorch agree on 500 test inputs to within {worst:.1e}")


if __name__ == "__main__":
    main()
