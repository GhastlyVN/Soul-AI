"""Confirm a saved two_hot A/B pair on a fresh seed block.

Loads the two checkpoints produced by
``scripts/experiment_two_hot.py`` (trained with
``two_hot_bins`` 0 and 255) and compares them again on seeds that were
never used for tuning. Primary comparison uses the planner at w=0 for both
arms (same scoring rule; isolates the learned model/policy); secondary
comparison uses planner-free deterministic acting.

Usage:
    python -m scripts.confirm_two_hot \
        --base results/two_hot_train2_bins0.pt \
        --variant results/two_hot_train2_bins255.pt \
        --eval-seed-offset 11020 --out results/two_hot_seed2_confirm.json
"""

import argparse
import json
import time
from pathlib import Path

import torch

from soul.config import Config
from soul.soul import Soul
from scripts.experiment_two_hot import compare, evaluate


def load_soul(path):
    raw = torch.load(path, map_location='cpu', weights_only=False)
    soul = Soul(Config.from_dict(raw['config']), trusted_checkpoint=True)
    soul.load(path, trusted=True)
    return soul


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--variant', required=True)
    ap.add_argument('--eval-episodes', type=int, default=20)
    ap.add_argument('--eval-seed-offset', type=int, default=11020)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    t0 = time.time()
    seeds = [args.eval_seed_offset + i for i in range(args.eval_episodes)]
    base = load_soul(args.base)
    variant = load_soul(args.variant)

    base_0 = evaluate(base, seeds)
    variant_0 = evaluate(variant, seeds)
    base_policy = evaluate(base, seeds, deterministic=True)
    variant_policy = evaluate(variant, seeds, deterministic=True)

    payload = {
        'base': args.base,
        'variant': args.variant,
        'eval_episodes': args.eval_episodes,
        'eval_seed_offset': args.eval_seed_offset,
        'comparisons': [
            compare('planner w0 (primary)', base_0, variant_0),
            compare('planner free policy', base_policy, variant_policy),
        ],
        'base_0': base_0,
        'base_policy': base_policy,
        'variant_0': variant_0,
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