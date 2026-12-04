"""Sweep plan_value_weight on a frozen checkpoint, paired by environment seed.

Loads a saved checkpoint, evaluates several planner weights on the same seeds
with the same candidate noise, and reports paired differences against w=0.
Tuning seeds only; the selected weight must be confirmed on fresh seeds.

Usage:
    python -m scripts.experiment_plan_value_sweep \
        --checkpoint results/plan_value_seed1.pt \
        --weights 0,0.5,1,2,4 --eval-episodes 20 --eval-seed-offset 8300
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default='results/plan_value_seed1.pt')
    ap.add_argument('--weights', default='0,0.5,1,2,4')
    ap.add_argument('--eval-episodes', type=int, default=20)
    ap.add_argument('--eval-seed-offset', type=int, default=8300)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    weights = [float(x) for x in args.weights.split(',')]
    if 0.0 not in weights:
        raise SystemExit('weights must include 0 for the paired baseline')
    seeds = [args.eval_seed_offset + i for i in range(args.eval_episodes)]
    soul = load_soul(args.checkpoint)

    t0 = time.time()
    rewards = {}
    for weight in weights:
        print(f'[sweep] w={weight}', flush=True)
        rewards[str(weight)] = evaluate_planner(soul, weight, seeds)

    base = np.asarray(rewards['0.0'])
    payload = {
        'checkpoint': args.checkpoint,
        'eval_seed_offset': args.eval_seed_offset,
        'eval_episodes': args.eval_episodes,
        'seeds': seeds,
        'weights': {},
        'wall_seconds': 0.0,
    }
    for weight in weights:
        arr = np.asarray(rewards[str(weight)])
        diffs = arr - base
        payload['weights'][str(weight)] = {
            'mean': float(arr.mean()),
            'median': float(np.median(arr)),
            'wins_vs_base': None if weight == 0.0 else int((diffs > 0).sum()),
            'paired_mean_diff': 0.0 if weight == 0.0 else float(diffs.mean()),
            'bootstrap_lower_95': 0.0 if weight == 0.0 else bootstrap_lower_95(diffs),
            'rewards': arr.tolist(),
        }
    payload['wall_seconds'] = round(time.time() - t0, 1)

    summary = {w: {k: v for k, v in row.items() if k != 'rewards'}
               for w, row in payload['weights'].items()}
    print(json.dumps(summary, indent=2), flush=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
