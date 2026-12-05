"""Where does the distilled policy's constant action bias come from?

Reconstructs the replay states used by recipe A, asks the teacher planner for
its targets exactly as ``experiment_plan_distill`` does, and reports the mean
target, the base policy mean, and the distilled policy mean on the same states.
Policy-head only, no training.
"""

import argparse

import numpy as np
import torch

from scripts.experiment_plan_distill import (
    collect_states, load_soul, planner_targets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default='results/plan_value_seed1.pt')
    ap.add_argument('--distilled', default='results/plan_distill_policy.pt')
    ap.add_argument('--max-states', type=int, default=3000)
    ap.add_argument('--candidates', type=int, default=12)
    ap.add_argument('--value-weight', type=float, default=2.0)
    args = ap.parse_args()

    base = load_soul(args.checkpoint)
    h, z, g = collect_states(base, args.max_states)
    with torch.no_grad():
        target = planner_targets(
            base, h, z, g, args.candidates, args.value_weight,
            clip=True, seed=0)
        base_mean, _, _ = base.model.policy_head(h, z, g)
        distilled = load_soul(args.distilled)
        dist_mean, _, _ = distilled.model.policy_head(h, z, g)

    def stats(name, t):
        a = t.detach().cpu().numpy().reshape(-1)
        print(f'  {name:<16} mean={a.mean():+.4f} std={a.std():.4f} '
              f'frac_neg={(a < 0).mean():.3f}')

    print(f'states={h.shape[0]} candidates={args.candidates} '
          f'value_weight={args.value_weight}')
    stats('teacher target', target)
    stats('base policy', base_mean)
    stats('distilled A', dist_mean)
    print('  mse(A, target)     = %.5f' % torch.mean(
        (dist_mean - target).square()).item())
    print('  mse(base, target)  = %.5f' % torch.mean(
        (base_mean - target).square()).item())
    print('  target - base mean = %+.4f' % (
        target.mean() - base_mean.mean()).item())


if __name__ == '__main__':
    main()
