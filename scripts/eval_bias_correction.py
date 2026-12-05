"""Eval-only: does removing the policy's constant action offset help?

Calibration seeds estimate the mean raw action of the deterministic policy.
Evaluation seeds then compare the saved policy against the same policy with
that constant subtracted. No training and no gradient steps; calibration and
evaluation seeds are disjoint.

Usage:
    python -m scripts.eval_bias_correction results/plan_pg210.pt \
        --calib-offset 7800 --eval-seed-offset 7810 --out results/bias_7810.json
"""

import argparse
import json

import numpy as np

from soul.demo import PendulumEnv
from scripts.experiment_plan_distill import load_soul
from scripts.experiment_plan_value import bootstrap_lower_95


def rollout(soul, seed, offset=0.0, steps=200):
    env = PendulumEnv(seed=seed)
    env.reset(np.random.default_rng(seed))
    soul.reset_state()
    soul.set_goal(env.goal_vec())
    obs = env._obs()
    total = 0.0
    raw_sum = 0.0
    steps_run = 0
    for _ in range(steps):
        action = soul.act(obs, deterministic=True)
        raw_sum += float(action[0])
        action = np.asarray(action, dtype=np.float32) + offset
        obs, reward, done, info = env.step(action)
        soul.observe(obs, action, reward, done, record=False,
                     applied_action=info.get('applied_action'))
        total += float(reward)
        steps_run += 1
        if done:
            break
    return total, raw_sum / max(1, steps_run)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('checkpoint')
    ap.add_argument('--calib-offset', type=int, default=7800)
    ap.add_argument('--calib-episodes', type=int, default=10)
    ap.add_argument('--eval-seed-offset', type=int, default=7810)
    ap.add_argument('--eval-episodes', type=int, default=20)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    soul = load_soul(args.checkpoint)
    calib_seeds = [args.calib_offset + i for i in range(args.calib_episodes)]
    eval_seeds = [args.eval_seed_offset + i for i in range(args.eval_episodes)]

    raws = [rollout(soul, seed)[1] for seed in calib_seeds]
    offset = -float(np.mean(raws))

    base = [rollout(soul, seed)[0] for seed in eval_seeds]
    corrected = [rollout(soul, seed, offset=offset)[0] for seed in eval_seeds]
    diff = np.asarray(corrected) - np.asarray(base)

    summary = {
        'checkpoint': args.checkpoint,
        'calib_offset': args.calib_offset,
        'calib_mean_raw': float(np.mean(raws)),
        'applied_correction': offset,
        'eval_seed_offset': args.eval_seed_offset,
        'eval_episodes': args.eval_episodes,
        'base_mean': float(np.mean(base)),
        'corrected_mean': float(np.mean(corrected)),
        'paired_mean_diff': float(diff.mean()),
        'bootstrap_lower_95': bootstrap_lower_95(diff),
        'wins': int((diff > 0).sum()),
        'base_rewards': base,
        'corrected_rewards': corrected,
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as fh:
            json.dump(summary, fh, indent=2)


if __name__ == '__main__':
    main()
