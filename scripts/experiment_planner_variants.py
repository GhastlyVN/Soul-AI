"""Compare planner variants on one frozen checkpoint, paired by seed.

Variants isolate three changes: the value term, clipping candidates to the
applied action range, and multi-step lookahead. All arms see the same seeds
and candidate noise.

Usage:
    python -m scripts.experiment_planner_variants \
        --checkpoint results/plan_value_seed1.pt --value-weight 2 \
        --eval-episodes 20 --eval-seed-offset 8400 \
        --out results/planner_variants_tuning.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from soul.config import Config
from soul.soul import Soul
from scripts.experiment_plan_value import bootstrap_lower_95, evaluate_planner


def load_soul(path):
    raw = torch.load(path, map_location='cpu', weights_only=False)
    soul = Soul(Config.from_dict(raw['config']), trusted_checkpoint=True)
    soul.load(path, trusted=True)
    return soul


def build_variants(value_weight):
    return {
        'w0_noclip': dict(plan_value_weight=0.0, plan_clip_actions=False,
                          plan_rollout=False),
        'w0_clip': dict(plan_value_weight=0.0, plan_clip_actions=True,
                        plan_rollout=False),
        'w1_noclip': dict(plan_value_weight=1.0, plan_clip_actions=False,
                          plan_rollout=False),
        f'w{value_weight:g}_noclip': dict(
            plan_value_weight=value_weight, plan_clip_actions=False,
            plan_rollout=False),
        f'w{value_weight:g}_clip': dict(
            plan_value_weight=value_weight, plan_clip_actions=True,
            plan_rollout=False),
        f'w{value_weight:g}_clip_r2': dict(
            plan_value_weight=value_weight, plan_clip_actions=True,
            plan_rollout=True, plan_horizon=2, plan_elite=8),
        f'w{value_weight:g}_clip_r3': dict(
            plan_value_weight=value_weight, plan_clip_actions=True,
            plan_rollout=True, plan_horizon=3, plan_elite=8),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default='results/plan_value_seed1.pt')
    ap.add_argument('--value-weight', type=float, default=2.0)
    ap.add_argument('--eval-episodes', type=int, default=20)
    ap.add_argument('--eval-seed-offset', type=int, default=8400)
    ap.add_argument('--only', default='',
                    help='Comma-separated variant names to run (default: all).')
    ap.add_argument('--applied-action-feedback', action='store_true',
                    help='Feed the clipped action back into the recurrence.')
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    seeds = [args.eval_seed_offset + i for i in range(args.eval_episodes)]
    soul = load_soul(args.checkpoint)
    variants = build_variants(args.value_weight)
    if args.only:
        wanted = [name.strip() for name in args.only.split(',') if name.strip()]
        missing = [name for name in wanted if name not in variants]
        if missing:
            raise SystemExit(f'unknown variants: {missing}')
        variants = {name: variants[name] for name in wanted}

    t0 = time.time()
    rewards = {}
    for name, patch in variants.items():
        print(f'[variant] {name}', flush=True)
        for key, value in patch.items():
            setattr(soul.cfg.model, key, value)
        rewards[name] = evaluate_planner(
            soul, patch['plan_value_weight'], seeds,
            use_applied=args.applied_action_feedback)

    baseline = np.asarray(rewards['w0_noclip'])
    ref_name = f'w{args.value_weight:g}_noclip'
    reference = (np.asarray(rewards[ref_name]) if ref_name in rewards
                 else None)
    payload = {
        'checkpoint': args.checkpoint,
        'eval_seed_offset': args.eval_seed_offset,
        'eval_episodes': args.eval_episodes,
        'seeds': seeds,
        'applied_action_feedback': bool(args.applied_action_feedback),
        'variants': {},
        'wall_seconds': 0.0,
    }
    for name, patch in variants.items():
        arr = np.asarray(rewards[name])
        vs_base = arr - baseline
        row = {
            'patch': patch,
            'mean': float(arr.mean()),
            'median': float(np.median(arr)),
            'paired_mean_diff_vs_base': float(vs_base.mean()),
            'bootstrap_lower_95_vs_base': bootstrap_lower_95(vs_base),
            'rewards': arr.tolist(),
        }
        if reference is not None:
            vs_ref = arr - reference
            row['paired_mean_diff_vs_value'] = float(vs_ref.mean())
            row['bootstrap_lower_95_vs_value'] = bootstrap_lower_95(vs_ref)
            row['wins_vs_value'] = int((vs_ref > 0).sum())
        payload['variants'][name] = row
    payload['wall_seconds'] = round(time.time() - t0, 1)

    summary = {name: {k: v for k, v in row.items()
                      if k not in ('rewards', 'patch')}
               for name, row in payload['variants'].items()}
    print(json.dumps(summary, indent=2), flush=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
