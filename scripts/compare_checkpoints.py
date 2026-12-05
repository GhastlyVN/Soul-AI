"""Paired policy-only comparison of saved checkpoints on fresh episode seeds.

Each checkpoint is rolled deterministically (policy mean, planner off) on the
same seeds; the first checkpoint is the baseline. Prints and optionally writes
the paired means, bootstrap lower bounds (project recipe: rng seed 7, 2000
resamples, sorted lower index 49), and per-seed differences.

Usage:
    python -m scripts.compare_checkpoints results/plan_pg210.pt \
        results/plan_value_train/plan_value_train2_w2.pt \
        --labels PG210,seed2_w2 --eval-seed-offset 9880 \
        --out results/pg210_vs_train_w2_9880.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from soul.demo import PendulumEnv
from scripts.experiment_plan_distill import load_soul
from scripts.experiment_plan_value_training import bootstrap_lower_95


def rollout(soul, seed, steps=200):
    env = PendulumEnv(seed=seed)
    env.reset(np.random.default_rng(seed))
    soul.reset_state()
    soul.set_goal(env.goal_vec())
    torch.manual_seed(seed)
    obs = env._obs()
    total = 0.0
    for _ in range(steps):
        action = soul.act(obs, deterministic=True)
        obs, reward, done, _ = env.step(action)
        total += float(reward)
        if done:
            break
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('checkpoints', nargs='+')
    ap.add_argument('--labels', default='')
    ap.add_argument('--eval-seed-offset', type=int, default=9880)
    ap.add_argument('--eval-episodes', type=int, default=20)
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    labels = args.labels.split(',') if args.labels else args.checkpoints
    seeds = [args.eval_seed_offset + i for i in range(args.eval_episodes)]

    returns = {}
    for label, path in zip(labels, args.checkpoints):
        soul = load_soul(path)
        returns[label] = [rollout(soul, seed, args.steps) for seed in seeds]

    base_label = labels[0]
    base = np.asarray(returns[base_label])
    comparisons = []
    for label in labels[1:]:
        variant = np.asarray(returns[label])
        diff = variant - base
        comparisons.append({
            'name': f'{label} - {base_label}',
            'baseline_mean': float(base.mean()),
            'variant_mean': float(variant.mean()),
            'paired_mean_diff': float(diff.mean()),
            'bootstrap_lower_95': bootstrap_lower_95(diff),
            'wins': int((diff > 0).sum()),
            'paired_diff': diff.tolist(),
        })

    payload = {
        'eval_seed_offset': args.eval_seed_offset,
        'eval_episodes': args.eval_episodes,
        'steps': args.steps,
        'labels': labels,
        'returns': returns,
        'comparisons': comparisons,
    }
    print(json.dumps(payload, indent=2))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
