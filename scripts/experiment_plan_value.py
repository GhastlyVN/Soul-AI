"""Paired pilot: value-bootstrap planning (plan_value_weight 0 vs 1).

Trains one checkpoint with the historical planner (weight 0), then evaluates
both planner weights on the same fixed environment seeds. Only the planner
changes; policy weights are identical. Reports per-seed paired differences and
the bootstrap 95% lower bound.

Usage:
    python -m scripts.experiment_plan_value --seed 0 --train-episodes 200 \
        --eval-episodes 30 --out results/plan_value_seed0.json

No benchmark claim beyond the printed numbers.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from soul.config import Config
from soul.demo import PendulumEnv, run_episode
from soul.soul import Soul


def build_cfg():
    # Same demo configuration as soul/demo.py.
    cfg = Config()
    cfg.model.hidden_dim = 64
    cfg.model.latent_dim = 16
    cfg.model.action_dim = 1
    cfg.model.discrete_dim = 0
    cfg.model.goal_dim = 4
    cfg.model.use_goal = True
    cfg.train.batch_size = 4
    cfg.train.seq_len = 16
    cfg.train.updates_per_batch = 1
    cfg.train.lr = 3e-4
    return cfg


def apply_plan_samples(cfg, value):
    if value > 0:
        cfg.model.plan_samples = int(value)
    return cfg


def evaluate_planner(soul, weight, seeds, steps=200, use_applied=False):
    soul.cfg.model.plan_value_weight = float(weight)
    rewards = []
    for index, seed in enumerate(seeds):
        if (index + 1) % 10 == 0:
            print(f'[eval w={weight}] {index + 1}/{len(seeds)} '
                  f'mean={np.mean(rewards):.2f}', flush=True)
        env = PendulumEnv(seed=seed)
        env.reset(np.random.default_rng(seed))
        soul.reset_state()
        soul.set_goal(env.goal_vec())
        # Same candidate noise for both arms; paths diverge only because the
        # planner ranks the same candidates differently.
        torch.manual_seed(seed)
        obs = env._obs()
        total = 0.0
        for _ in range(steps):
            action = soul.act(obs, deterministic=False)
            obs, reward, done, info = env.step(action)
            # With unclipped candidates the environment applies a different
            # action; the recurrence must see what was actually applied.
            soul.observe(
                obs, action, reward, done, record=False,
                applied_action=(info.get('applied_action')
                                if use_applied else None))
            total += float(reward)
            if done:
                break
        rewards.append(total)
    return rewards


def bootstrap_lower_95(diffs):
    diffs = np.asarray(diffs, dtype=float)
    n = len(diffs)
    rng = np.random.default_rng(7)
    idx = rng.integers(0, n, size=(2000, n))
    means = diffs[idx].mean(axis=1)
    means.sort()
    return float(means[49])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--train-episodes', type=int, default=200)
    ap.add_argument('--eval-episodes', type=int, default=30)
    ap.add_argument('--eval-seed-offset', type=int, default=7000)
    ap.add_argument('--plan-samples', type=int, default=0,
                    help='Override cfg.model.plan_samples (0 keeps default).')
    ap.add_argument('--checkpoint', type=str, default='')
    ap.add_argument('--out', type=str, default='')
    args = ap.parse_args()

    # Seed torch too: action sampling and head initialisation otherwise use an
    # unseeded global RNG, so the checkpoint could not be reproduced.
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    cfg = apply_plan_samples(build_cfg(), args.plan_samples)
    # Soul.__init__ re-seeds torch from cfg.train.seed, so the call above does not
    # vary the initial weights; set the config seed so --seed changes the init.
    cfg.train.seed = int(args.seed)
    soul = Soul(cfg)
    env = PendulumEnv()

    t0 = time.time()
    train_rewards = []
    for episode in range(args.train_episodes):
        result = run_episode(soul, env, rng, train=True)
        train_rewards.append(float(result['total_reward']))
        if (episode + 1) % 10 == 0:
            print(f'[train] {episode + 1}/{args.train_episodes} '
                  f'reward={train_rewards[-1]:.2f}', flush=True)

    if args.checkpoint:
        checkpoint = Path(args.checkpoint)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        soul.save(str(checkpoint))

    seeds = [args.eval_seed_offset + i for i in range(args.eval_episodes)]
    print('[eval] weight=0', flush=True)
    base = evaluate_planner(soul, 0.0, seeds)
    print('[eval] weight=1', flush=True)
    variant = evaluate_planner(soul, 1.0, seeds)
    diffs = np.asarray(variant) - np.asarray(base)

    payload = {
        'train_seed': args.seed,
        'torch_seed': args.seed,
        'checkpoint': args.checkpoint,
        'eval_seed_offset': args.eval_seed_offset,
        'train_episodes': args.train_episodes,
        'eval_episodes': args.eval_episodes,
        'train_last20_mean': float(np.mean(train_rewards[-20:])),
        'train_all_mean': float(np.mean(train_rewards)),
        'base_eval_mean': float(np.mean(base)),
        'variant_eval_mean': float(np.mean(variant)),
        'paired_mean_diff': float(diffs.mean()),
        'bootstrap_lower_95': bootstrap_lower_95(diffs),
        'base_eval': base,
        'variant_eval': variant,
        'paired_diff': diffs.tolist(),
        'wall_seconds': round(time.time() - t0, 1),
    }
    print(json.dumps(payload, indent=2))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
