"""Confirm a saved train-time value A/B pair on a fresh seed block.

Loads the two checkpoints produced by
``scripts/experiment_plan_value_training.py`` (trained with
``plan_value_weight`` 0 and w) and compares them again on seeds that were
never used for tuning. Primary comparison uses the planner at w=0 for both
arms (same scoring rule; isolates the learned model/policy); secondary
comparisons use planner-free deterministic acting and the planner at w.

Usage:
    python -m scripts.confirm_value_training \
        --base results/plan_value_train/plan_value_train2_w0.pt \
        --variant results/plan_value_train/plan_value_train2_w2.pt \
        --eval-seed-offset 9820 --out results/plan_value_training_seed2_confirm.json
"""

import argparse
import json
import time
from pathlib import Path

import torch

from soul.config import Config
from soul.soul import Soul
from scripts.experiment_plan_value_training import compare, evaluate


def load_soul(path):
    raw = torch.load(path, map_location='cpu', weights_only=False)
    soul = Soul(Config.from_dict(raw['config']), trusted_checkpoint=True)
    soul.load(path, trusted=True)
    return soul


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--variant', required=True)
    ap.add_argument('--weight', type=float, default=2.0)
    ap.add_argument('--eval-episodes', type=int, default=20)
    ap.add_argument('--eval-seed-offset', type=int, default=9820)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    t0 = time.time()
    seeds = [args.eval_seed_offset + i for i in range(args.eval_episodes)]
    base = load_soul(args.base)
    variant = load_soul(args.variant)

    base_0 = evaluate(base, 0.0, seeds)
    variant_0 = evaluate(variant, 0.0, seeds)
    base_policy = evaluate(base, 0.0, seeds, deterministic=True)
    variant_policy = evaluate(variant, 0.0, seeds, deterministic=True)
    base_w = evaluate(base, args.weight, seeds)
    variant_w = evaluate(variant, args.weight, seeds)

    payload = {
        'base': args.base,
        'variant': args.variant,
        'weight': args.weight,
        'eval_episodes': args.eval_episodes,
        'eval_seed_offset': args.eval_seed_offset,
        'comparisons': [
            compare('planner w0 (primary)', base_0, variant_0),
            compare('planner free policy', base_policy, variant_policy),
            compare('planner w (base)', base_0, base_w),
            compare('planner w (combined)', base_0, variant_w),
        ],
        'base_0': base_0,
        'base_w': base_w,
        'base_policy': base_policy,
        'variant_0': variant_0,
        'variant_w': variant_w,
        'variant_policy': variant_policy,
        'wall_seconds': round(time.time() - t0, 1),
    }
    print(json.dumps(payload, indent=2))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
