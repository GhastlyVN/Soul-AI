"""Paired A/B: does value-bootstrap planning improve the trained agent?

Two agents are trained from identical environment seeds:

* ``base``    -- plan_value_weight = 0 (historical one-step reward planner)
* ``variant`` -- plan_value_weight = w (adds gamma * V(s') to the score)

Both are then evaluated on the same fresh holdout seeds under both planner
weights. That 2x2 keeps the two effects separate:

  base(0) -> variant(0)   policy learned differently
  base(0) -> base(w)      planner uses the critic at test time
  base(0) -> variant(w)   combined effect

The bootstrap uses the project recipe (rng seed 7, 2000 resamples, sorted 95%
lower index 49). Numbers are printed and, with --out, written to JSON. No
benchmark claim beyond these paired runs.

Usage:
    python -m scripts.experiment_plan_value_training --train-seed 0 \
        --train-episodes 100 --eval-episodes 30 \
        --out results/plan_value_training_seed0.json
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
    # Identical to soul/demo.py so results are comparable with the demo.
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
    cfg.train.w_recon = 1.0
    cfg.train.w_kl = 0.5
    cfg.train.w_reward = 1.0
    cfg.train.w_policy = 0.5
    cfg.train.w_value = 0.5
    cfg.device = 'cpu'
    return cfg


def train(seed, episodes, weight, plan_samples=0, distill_weight=0.0,
          variant_overrides=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cfg = build_cfg()
    if plan_samples > 0:
        cfg.model.plan_samples = int(plan_samples)
    cfg.model.plan_value_weight = float(weight)
    cfg.model.plan_distill_weight = float(distill_weight)
    for key, value in (variant_overrides or {}).items():
        setattr(cfg.model, key, value)
    soul = Soul(cfg)
    env = PendulumEnv()
    rewards = []
    losses = []
    for episode in range(episodes):
        result = run_episode(soul, env, rng, train=True)
        rewards.append(float(result['total_reward']))
        losses.append({k: float(v) for k, v in result.items()
                       if k.startswith('loss_')})
        if (episode + 1) % 10 == 0:
            print(f'[train w={weight} d={distill_weight}] '
                  f'{episode + 1}/{episodes} reward={rewards[-1]:.2f}',
                  flush=True)
    return soul, rewards, losses


def evaluate(soul, weight, seeds, steps=200, deterministic=False):
    soul.cfg.model.plan_value_weight = float(weight)
    out = []
    for index, seed in enumerate(seeds):
        if (index + 1) % 10 == 0:
            print(f'[eval w={weight}] {index + 1}/{len(seeds)} '
                  f'mean={np.mean(out):.2f}', flush=True)
        env = PendulumEnv(seed=seed)
        env.reset(np.random.default_rng(seed))
        soul.reset_state()
        soul.set_goal(env.goal_vec())
        torch.manual_seed(seed)
        obs = env._obs()
        total = 0.0
        for _ in range(steps):
            action = soul.act(obs, deterministic=deterministic)
            obs, reward, done, _ = env.step(action)
            total += float(reward)
            if done:
                break
        out.append(total)
    return out


def bootstrap_lower_95(diffs):
    diffs = np.asarray(diffs, dtype=float)
    n = len(diffs)
    rng = np.random.default_rng(7)
    idx = rng.integers(0, n, size=(2000, n))
    means = diffs[idx].mean(axis=1)
    means.sort()
    return float(means[49])


def compare(name, baseline, variant):
    diffs = np.asarray(variant) - np.asarray(baseline)
    return {
        'name': name,
        'baseline_mean': float(np.mean(baseline)),
        'variant_mean': float(np.mean(variant)),
        'paired_mean_diff': float(diffs.mean()),
        'bootstrap_lower_95': bootstrap_lower_95(diffs),
        'paired_diff': diffs.tolist(),
    }


def loss_means(losses, tail=20):
    tail = losses[-tail:]
    keys = sorted({key for row in tail for key in row})
    return {key: float(np.mean([row[key] for row in tail if key in row]))
            for key in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-seed', type=int, default=0)
    ap.add_argument('--train-episodes', type=int, default=100)
    ap.add_argument('--eval-episodes', type=int, default=30)
    ap.add_argument('--eval-seed-offset', type=int, default=9000)
    ap.add_argument('--weight', type=float, default=1.0)
    ap.add_argument('--distill-weight', type=float, default=0.0,
                    help='Online planner-distillation weight (variant arm only).')
    ap.add_argument('--plan-samples', type=int, default=0,
                    help='Override cfg.model.plan_samples (0 keeps default).')
    ap.add_argument('--variant-min-policy-std', type=float, default=None,
                    help='Variant-only policy std floor (base arm keeps 0.6).')
    ap.add_argument('--checkpoint-dir', type=str, default='')
    ap.add_argument('--out', type=str, default='')
    args = ap.parse_args()

    t0 = time.time()
    seeds = [args.eval_seed_offset + i for i in range(args.eval_episodes)]

    base, base_train, base_losses = train(args.train_seed, args.train_episodes,
                                          0.0, args.plan_samples)
    base_0 = evaluate(base, 0.0, seeds)
    base_w = evaluate(base, args.weight, seeds)
    base_policy = evaluate(base, 0.0, seeds, deterministic=True)

    variant, variant_train, variant_losses = train(
        args.train_seed, args.train_episodes, args.weight, args.plan_samples,
        args.distill_weight,
        variant_overrides=({'min_policy_std': args.variant_min_policy_std}
                           if args.variant_min_policy_std is not None else None))

    base_checkpoint = variant_checkpoint = ''
    if args.checkpoint_dir:
        out_dir = Path(args.checkpoint_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        base_checkpoint = str(out_dir / f'plan_value_train{args.train_seed}_w0.pt')
        variant_name = f'plan_value_train{args.train_seed}_w{args.weight:g}'
        if args.distill_weight > 0:
            variant_name += f'_d{args.distill_weight:g}'
        variant_checkpoint = str(out_dir / f'{variant_name}.pt')
        base.save(base_checkpoint)
        variant.save(variant_checkpoint)
        print(f'[saved] {base_checkpoint} {variant_checkpoint}', flush=True)

    variant_0 = evaluate(variant, 0.0, seeds)
    variant_w = evaluate(variant, args.weight, seeds)
    variant_policy = evaluate(variant, 0.0, seeds, deterministic=True)

    payload = {
        'train_seed': args.train_seed,
        'torch_seed': args.train_seed,
        'checkpoints': {'base': base_checkpoint,
                        'variant': variant_checkpoint},
        'train_episodes': args.train_episodes,
        'eval_episodes': args.eval_episodes,
        'eval_seed_offset': args.eval_seed_offset,
        'weight': args.weight,
        'distill_weight': args.distill_weight,
        'variant_min_policy_std': args.variant_min_policy_std,
        'base_train_last20_mean': float(np.mean(base_train[-20:])),
        'variant_train_last20_mean': float(np.mean(variant_train[-20:])),
        'base_train_last20_losses': loss_means(base_losses),
        'variant_train_last20_losses': loss_means(variant_losses),
        'comparisons': [
            compare('eval planner w0 (base0 -> variant0)', base_0, variant_0),
            compare('planner free policy (base -> variant)',
                    base_policy, variant_policy),
            compare('planner w (base0 -> basew)', base_0, base_w),
            compare('planner w (variant0 -> variantw)', variant_0, variant_w),
            compare('combined (base0 -> variantw)', base_0, variant_w),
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
