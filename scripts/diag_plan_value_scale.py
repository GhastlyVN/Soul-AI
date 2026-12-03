"""Diagnostic: how much does the learned value vary across planner candidates?

Reads a checkpoint produced by scripts.experiment_plan_value (or an equivalent
trusted checkpoint) and records the spread of reward-head and value-head outputs
over the candidate batch at each planning step. A value term can only change a
decision if its spread is comparable to the reward spread after weighting.

Usage:
    python -m scripts.diag_plan_value_scale --checkpoint results/plan_value_seed0.pt

No training and no benchmark claim; prints measured spreads only.
"""

import argparse
import statistics

import numpy as np
import torch

from soul.config import Config
from soul.demo import PendulumEnv
from soul.soul import Soul


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--episodes', type=int, default=5)
    ap.add_argument('--seed', type=int, default=7000)
    args = ap.parse_args()

    # Checkpoint is produced by our own experiment script; read its config so
    # dimensions match, then use the repo's explicit-trust load path.
    raw = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    soul = Soul(Config.from_dict(raw['config']), trusted_checkpoint=True)
    soul.load(args.checkpoint, trusted=True)
    soul.cfg.model.plan_value_weight = 1.0

    reward_spreads = []
    value_spreads = []
    reward_call = soul.model.reward_head.forward
    value_call = soul.model.value_head.forward

    def spy(module, sink):
        original = module.forward

        def wrapped(*a, **kw):
            out = original(*a, **kw)
            sink.append(float(out.detach().std().item()))
            return out

        module.forward = wrapped
        return original

    original_reward = spy(soul.model.reward_head, reward_spreads)
    original_value = spy(soul.model.value_head, value_spreads)
    try:
        for i in range(args.episodes):
            env = PendulumEnv(seed=args.seed + i)
            env.reset(np.random.default_rng(args.seed + i))
            soul.reset_state()
            soul.set_goal(env.goal_vec())
            obs = env._obs()
            for _ in range(200):
                action = soul.act(obs, deterministic=False)
                obs, _, done, _ = env.step(action)
                if done:
                    break
    finally:
        soul.model.reward_head.forward = original_reward
        soul.model.value_head.forward = original_value

    print('planning steps:', len(reward_spreads))
    print('reward spread mean/median:', round(statistics.mean(reward_spreads), 5),
          round(statistics.median(reward_spreads), 5))
    print('value spread mean/median:', round(statistics.mean(value_spreads), 5),
          round(statistics.median(value_spreads), 5))
    ratio = [v / r for v, r in zip(value_spreads, reward_spreads) if r > 0]
    if ratio:
        print('value/reward spread ratio median:', round(statistics.median(ratio), 5))


if __name__ == '__main__':
    main()
