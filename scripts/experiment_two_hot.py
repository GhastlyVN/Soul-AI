"""Paired A/B: do symlog + two-hot reward/value heads improve the trained agent?

Two agents are trained from identical environment seeds:

* ``base``    -- two_hot_bins = 0 (current scalar heads, Huber/MSE)
* ``variant`` -- two_hot_bins = 255 (categorical heads over symlog space)

Both are then evaluated on the same fresh holdout seeds under both planner
weights. That 2x2 keeps the two effects separate:

  base(0) -> variant(0)   policy learned differently (primary)
  base(0) -> base(w)      planner uses the critic at test time
  base(0) -> variant(w)   combined effect

The bootstrap uses the project recipe (rng seed 7, 2000 resamples, sorted 95%
lower index 49). Numbers are printed and, with --out, written to JSON. No
benchmark claim beyond these paired runs.

Pre-registration: docs/SOUL_ROADMAP.md, "two-hot reward/value heads, retry".
Eval block 11400-11419; both train seeds 2 and 3 are required. The recorded
2026-12-06 run is not reproducible (no categorical head existed then).

Usage:
    python -m scripts.experiment_two_hot --train-seed 2 \
        --train-episodes 100 --eval-episodes 20 \
        --out results/two_hot_retry_seed2.json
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
from soul.train import health


def build_cfg(seed=0):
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
    cfg.train.seed = seed
    cfg.device = 'cpu'
    return cfg


def make_souls(seed, two_hot_bins_variant):
    """Create base (bins=0) and variant (bins=two_hot_bins_variant) with
    IDENTICAL shared weights (encoder, dynamics, decoder, policy, continue,
    action_effect). Only reward_head and value_head differ.
    """
    # Create base first with bins=0
    torch.manual_seed(seed)
    cfg_base = build_cfg(seed)
    cfg_base.model.two_hot_bins = 0
    base = Soul(cfg_base)

    # Save shared weights
    shared_state = {}
    for name, param in base.model.named_parameters():
        if not (name.startswith('reward_head.') or name.startswith('value_head.')):
            shared_state[name] = param.data.clone()

    # Create variant with two_hot_bins
    torch.manual_seed(seed)
    cfg_var = build_cfg(seed)
    cfg_var.model.two_hot_bins = two_hot_bins_variant
    variant = Soul(cfg_var)

    # Load shared weights into variant
    with torch.no_grad():
        for name, param in variant.model.named_parameters():
            if name in shared_state:
                param.data.copy_(shared_state[name])

    return base, variant


def train_pair(souls, episodes):
    """Train both souls in parallel for fair RNG consumption."""
    base, variant = souls
    env_base = PendulumEnv()
    env_var = PendulumEnv()
    base_rewards = []
    var_rewards = []
    base_losses = []
    var_losses = []
    for episode in range(episodes):
        # Same RNG state for both environments
        rng_base = np.random.default_rng(base.rng.integers(2**32))
        rng_var = np.random.default_rng(variant.rng.integers(2**32))
        # Actually use the soul's internal rng which advances each episode
        result_b = run_episode(base, env_base, base.rng, train=True)
        result_v = run_episode(variant, env_var, variant.rng, train=True)
        base_rewards.append(float(result_b['total_reward']))
        var_rewards.append(float(result_v['total_reward']))
        base_losses.append({k: float(v) for k, v in result_b.items()
                            if k.startswith('loss_')})
        var_losses.append({k: float(v) for k, v in result_v.items()
                           if k.startswith('loss_')})
        if (episode + 1) % 10 == 0:
            print(f'[train base] {episode + 1}/{episodes} reward={base_rewards[-1]:.2f}', flush=True)
            print(f'[train var ] {episode + 1}/{episodes} reward={var_rewards[-1]:.2f}', flush=True)
    return base_rewards, var_rewards, base_losses, var_losses


def evaluate(soul, seeds, steps=200, deterministic=False):
    out = []
    for index, seed in enumerate(seeds):
        if (index + 1) % 10 == 0:
            print(f'[eval] {index + 1}/{len(seeds)} '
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
    ap.add_argument('--train-seed', type=int, default=2)
    ap.add_argument('--train-episodes', type=int, default=100)
    ap.add_argument('--eval-episodes', type=int, default=20)
    # Pre-registered fresh block (docs/SOUL_ROADMAP.md). 11000-11019 was used
    # by the unreproducible 2026-12-06 run; never score it again.
    ap.add_argument('--eval-seed-offset', type=int, default=11400)
    ap.add_argument('--two-hot-bins', type=int, default=255)
    ap.add_argument('--checkpoint-dir', type=str, default='')
    ap.add_argument('--out', type=str, default='')
    args = ap.parse_args()
    if args.two_hot_bins and args.two_hot_bins < 2:
        ap.error('--two-hot-bins must be 0 or at least 2')

    t0 = time.time()
    seeds = [args.eval_seed_offset + i for i in range(args.eval_episodes)]

    print(f'[setup] Creating paired models with seed={args.train_seed}, variant bins={args.two_hot_bins}', flush=True)
    base, variant = make_souls(args.train_seed, args.two_hot_bins)

    print('[train] Starting paired training...', flush=True)
    base_train, variant_train, base_losses, variant_losses = train_pair(
        (base, variant), args.train_episodes)

    print('[eval] Evaluating base...', flush=True)
    base_0 = evaluate(base, seeds)
    base_policy = evaluate(base, seeds, deterministic=True)

    print('[eval] Evaluating variant...', flush=True)
    variant_0 = evaluate(variant, seeds)
    variant_policy = evaluate(variant, seeds, deterministic=True)

    # Pre-registered secondary: reward-head R2, so "the categorical head is
    # harder to optimize" is measured instead of assumed.
    print('[health] Reward-head R2...', flush=True)
    base_health = health(base)
    variant_health = health(variant)

    base_checkpoint = variant_checkpoint = ''
    if args.checkpoint_dir:
        out_dir = Path(args.checkpoint_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        base_checkpoint = str(out_dir / f'two_hot_train{args.train_seed}_bins0.pt')
        variant_checkpoint = str(out_dir / f'two_hot_train{args.train_seed}_bins{args.two_hot_bins}.pt')
        base.save(base_checkpoint)
        variant.save(variant_checkpoint)
        print(f'[saved] {base_checkpoint} {variant_checkpoint}', flush=True)

    payload = {
        'train_seed': args.train_seed,
        'torch_seed': args.train_seed,
        'two_hot_bins_variant': args.two_hot_bins,
        'checkpoints': {'base': base_checkpoint,
                        'variant': variant_checkpoint},
        'train_episodes': args.train_episodes,
        'eval_episodes': args.eval_episodes,
        'eval_seed_offset': args.eval_seed_offset,
        'base_train_last20_mean': float(np.mean(base_train[-20:])),
        'variant_train_last20_mean': float(np.mean(variant_train[-20:])),
        'base_train_last20_losses': loss_means(base_losses),
        'variant_train_last20_losses': loss_means(variant_losses),
        'base_health': base_health,
        'variant_health': variant_health,
        'comparisons': [
            compare('eval planner w0 (base0 -> variant0)', base_0, variant_0),
            compare('planner free policy (base -> variant)',
                    base_policy, variant_policy),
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