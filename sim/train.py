"""The policy network, and PPO to train it. A few minutes on a laptop CPU.

    uv run python -m sim.train                 # -> out/policy.pt
    uv run python -m sim.train --exact --out out/policy_exact.pt
                                               # train on one perfect robot only, to see
                                               # what that costs (README, "Does it matter?")

PPO in one paragraph: run many robots at once with the current policy plus
some random noise, and record what happened. Work out which actions turned
out better than the critic expected. Nudge the policy toward those actions,
but only a little (the "clip"), because the recording was made with the old
policy and stops being a fair guide if the policy moves far from it. Repeat.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .env import ACT_DIM, EXACT, OBS_DIM, Randomization, StandUpEnv

HIDDEN = 24  # width of the two hidden layers: small enough for the robot to run in plain Python
ENVS, HORIZON = 128, 64  # robots simulated at once, and steps collected from each between updates
GAMMA, LAMBDA = 0.99, 0.95  # how far ahead rewards count, and how advantages are smoothed
EPOCHS, MINIBATCHES = 5, 4
CLIP, VF_COEF, MAX_GRAD_NORM = 0.2, 0.5, 0.5
LR = 3e-4


def _mlp(sizes: list[int], out_gain: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        last = i == len(sizes) - 2
        linear = nn.Linear(sizes[i], sizes[i + 1])
        nn.init.orthogonal_(linear.weight, out_gain if last else 2**0.5)
        nn.init.zeros_(linear.bias)
        layers.append(linear)
        if not last:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


class Agent(nn.Module):
    """Two small networks. The actor turns 8 observations into 2 servo targets and
    is the only part that goes on the robot. The critic guesses how well things
    are going and is only needed for training."""

    def __init__(self, hidden: int = HIDDEN) -> None:
        super().__init__()
        self.hidden = hidden
        self.actor = _mlp([OBS_DIM, hidden, hidden, ACT_DIM], out_gain=0.01)
        self.critic = _mlp([OBS_DIM, hidden, hidden, 1], out_gain=1.0)
        self.log_std = nn.Parameter(torch.full((ACT_DIM,), -0.5))  # exploration noise

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.actor(obs), self.log_std.exp())


def as_lists(agent: Agent) -> list[tuple[list, list]]:
    """The actor's numbers as plain lists, one (weights, biases) pair per layer:
    the form firmware/brain.py runs."""
    return [(m.weight.tolist(), m.bias.tolist()) for m in agent.actor if isinstance(m, nn.Linear)]


def save(agent: Agent, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"hidden": agent.hidden, "agent": agent.state_dict()}, path)


def load(path: Path | str) -> Agent:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    agent = Agent(ckpt["hidden"])
    agent.load_state_dict(ckpt["agent"])
    return agent.eval()


def evaluate(agent: Agent, randomization: Randomization, episodes: int = 512,
             seed: int = 10_000) -> float:
    """Fresh episodes with the exploration noise switched off.
    Returns the fraction that end the episode standing."""
    env = StandUpEnv(episodes, seed=seed, randomization=randomization)
    obs = env.reset()
    for _ in range(env.episode_steps):
        with torch.no_grad():
            action = agent.actor(torch.from_numpy(obs)).numpy()
        obs, _, _ = env.step(action)
    return float(env.final_standing.mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--steps", type=float, default=3e6, help="total environment steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exact", action="store_true",
                    help="no randomization: every episode is the same perfect robot")
    ap.add_argument("--out", type=Path, default=Path("out/policy.pt"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(4)  # the simulator threads want the other cores
    env = StandUpEnv(ENVS, seed=args.seed, randomization=EXACT if args.exact else Randomization())
    agent = Agent(HIDDEN)
    optim = torch.optim.Adam(agent.parameters(), lr=LR, eps=1e-5)

    n, batch = ENVS, ENVS * HORIZON
    updates = max(1, int(args.steps) // batch)
    obs_buf = torch.zeros(HORIZON, n, OBS_DIM)
    act_buf = torch.zeros(HORIZON, n, ACT_DIM)
    logp_buf, rew_buf, val_buf, end_buf = (torch.zeros(HORIZON, n) for _ in range(4))

    obs = torch.from_numpy(env.reset().copy())
    returns, level = [], []
    start = time.time()
    for update in range(1, updates + 1):
        optim.param_groups[0]["lr"] = LR * (1 - (update - 1) / updates)

        # 1. Collect experience.
        for t in range(HORIZON):
            with torch.no_grad():
                dist = agent.dist(obs)
                action = dist.sample()
                logp_buf[t] = dist.log_prob(action).sum(-1)
                val_buf[t] = agent.value(obs)
            obs_buf[t], act_buf[t] = obs, action
            next_obs, reward, truncated = env.step(action.numpy())
            reward = torch.from_numpy(reward.copy())
            if truncated.any():
                # The episode ran out of time rather than ending, so credit the
                # value of the state it was cut off in.
                idx = np.flatnonzero(truncated)
                with torch.no_grad():
                    reward[idx] += GAMMA * agent.value(torch.from_numpy(env.final_obs[idx]))
                returns.extend(env.final_return[idx])
                level.extend(env.final_level[idx])
            rew_buf[t] = reward
            end_buf[t] = torch.from_numpy(truncated.astype(np.float32))
            obs = torch.from_numpy(next_obs.copy())

        # 2. How much better was each action than expected? (generalised advantage estimate)
        with torch.no_grad():
            next_val = agent.value(obs)
        adv = torch.zeros(HORIZON, n)
        last = torch.zeros(n)
        for t in reversed(range(HORIZON)):
            alive = 1 - end_buf[t]
            delta = rew_buf[t] + GAMMA * next_val * alive - val_buf[t]
            adv[t] = last = delta + GAMMA * LAMBDA * alive * last
            next_val = val_buf[t]
        b_obs, b_act = obs_buf.flatten(0, 1), act_buf.flatten(0, 1)
        b_logp, b_adv = logp_buf.flatten(), adv.flatten()
        b_ret = b_adv + val_buf.flatten()

        # 3. Nudge the policy toward the better actions, and the critic toward what happened.
        for _ in range(EPOCHS):
            for mb in torch.randperm(batch).chunk(MINIBATCHES):
                dist = agent.dist(b_obs[mb])
                ratio = (dist.log_prob(b_act[mb]).sum(-1) - b_logp[mb]).exp()
                a = (b_adv[mb] - b_adv[mb].mean()) / (b_adv[mb].std() + 1e-8)
                policy_loss = -torch.min(ratio * a, ratio.clamp(1 - CLIP, 1 + CLIP) * a).mean()
                value_loss = (agent.value(b_obs[mb]) - b_ret[mb]).pow(2).mean()
                optim.zero_grad()
                (policy_loss + VF_COEF * value_loss).backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), MAX_GRAD_NORM)
                optim.step()

        if update % 20 == 0 or update == updates:
            steps = update * batch
            print(f"{steps / 1e6:5.2f}M steps  {steps / (time.time() - start):6.0f} steps/s  "
                  f"return {np.mean(returns[-500:]):5.2f}  "
                  f"base level at end {np.mean(level[-500:]):4.0%}  "
                  f"noise {agent.log_std.exp().mean().item():.2f}", flush=True)
            save(agent, args.out)  # checkpoint, so the policy so far can be watched mid-run

    save(agent, args.out)
    print(f"\nsaved {args.out}  ({time.time() - start:.0f} s)")
    agent.eval()
    for label, r in (("the exact robot", EXACT), ("randomized robots", Randomization())):
        print(f"512 fresh episodes on {label:17s}: {evaluate(agent, r):.1%} end standing")


if __name__ == "__main__":
    main()
