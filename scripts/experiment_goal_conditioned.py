"""Paired A/B: goal-conditioned reward/continue heads (roadmap item G).

Two agents are trained from identical environment seeds and shared weights:

* ``base``    -- goal_conditioned_heads = False (reward/continue see only h,z)
* ``variant`` -- goal_conditioned_heads = True  (they also see the goal vector)

Everything except ``reward_head.*`` and ``continue_head.*`` is copied
base -> variant, so the only difference is the treatment. Both are evaluated on
the same holdout seeds under the default planner (plan_value_weight=0) and
under the deterministic policy mean.

Pre-registered protocol (docs/SOUL_ROADMAP.md):
  train seeds 2 and 3, eval block 11200-11219, 20 episodes.
  Primary metric: paired eval return (planner w0), bootstrap 95% lower > 0.
  Guard: no train regression (last-20 train mean).
  Adopt only if BOTH seeds pass.

Bootstrap uses the project recipe (rng seed 7, 2000 resamples, sorted 95%
lower index 49).

Eval seeds are pre-registered per run; pass --eval-seed-offset explicitly.
Smoke runs (2 episodes) may only use 10800-10801.

Usage:
    python -m scripts.experiment_goal_conditioned --train-seed 2 \
        --train-episodes 100 --eval-episodes 20 --eval-seed-offset 11200 \
        --out results/goal_conditioned_seed2.json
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


def make_souls(seed):
    """Base and variant with IDENTICAL shared weights; only the two heads differ."""
    torch.manual_seed(seed)
    cfg_base = build_cfg(seed)
    cfg_base.model.goal_conditioned_heads = False
    base = Soul(cfg_base)

    shared_state = {}
    for name, param in base.model.named_parameters():
        if not (name.startswith('reward_head.')
                or name.startswith('continue_head.')):
            shared_state[name] = param.data.clone()

    torch.manual_seed(seed)
    cfg_var = build_cfg(seed)
    cfg_var.model.goal_conditioned_heads = True
    variant = Soul(cfg_var)

    with torch.no_grad():
        for name, param in variant.model.named_parameters():
            if name in shared_state:
                param.data.copy_(shared_state[name])

    # Guard against a silently invalid A/B (item F shipped one once).
    for name, param in variant.model.named_parameters():
        if name in shared_state:
            assert torch.equal(param.data, shared_state[name]), name
    assert variant.model.reward_head.goal_dim == 4
    assert variant.model.continue_head.goal_dim == 4
    assert base.model.reward_head.goal_dim == 0

    return base, variant


def train_pair(souls, episodes):
    """Train both souls in parallel, one episode each per iteration."""
    base, variant = souls
    env_base = PendulumEnv()
    env_var = PendulumEnv()
    base_rewards, var_rewards = [], []
    base_losses, var_losses = [], []
    for episode in range(episodes):
        result_b = run_episode(base, env_base, base.rng, train=True)
        result_v = run_episode(variant, env_var, variant.rng, train=True)
        base_rewards.append(float(result_b['total_reward']))
        var_rewards.append(float(result_v['total_reward']))
        base_losses.append({k: float(v) for k, v in result_b.items()
                            if k.startswith('loss_')})
        var_losses.append({k: float(v) for k, v in result_v.items()
                           if k.startswith('loss_')})
        if (episode + 1) % 10 == 0:
            print(f'[train base] {episode + 1}/{episodes} '
                  f'reward={base_rewards[-1]:.2f}', flush=True)
            print(f'[train var ] {episode + 1}/{episodes} '
                  f'reward={var_rewards[-1]:.2f}', flush=True)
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
    ap.add_argument('--train-seed', type=int, required=True)
    ap.add_argument('--train-episodes', type=int, default=100)
    ap.add_argument('--eval-episodes', type=int, default=20)
    ap.add_argument('--eval-seed-offset', type=int, required=True)
    ap.add_argument('--checkpoint-dir', type=str, default='')
    ap.add_argument('--out', type=str, default='')
    args = ap.parse_args()

    t0 = time.time()
    seeds = [args.eval_seed_offset + i for i in range(args.eval_episodes)]

    print(f'[setup] paired goal-conditioned models seed={args.train_seed} '
          f'eval={seeds[0]}..{seeds[-1]}', flush=True)
    base, variant = make_souls(args.train_seed)

    print('[train] Starting paired training...', flush=True)
    base_train, variant_train, base_losses, variant_losses = train_pair(
        (base, variant), args.train_episodes)

    print('[eval] Evaluating base...', flush=True)
    base_0 = evaluate(base, seeds)
    base_policy = evaluate(base, seeds, deterministic=True)

    print('[eval] Evaluating variant...', flush=True)
    variant_0 = evaluate(variant, seeds)
    variant_policy = evaluate(variant, seeds, deterministic=True)

    base_checkpoint = variant_checkpoint = ''
    if args.checkpoint_dir:
        out_dir = Path(args.checkpoint_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        base_checkpoint = str(out_dir / f'goal_heads_train{args.train_seed}_off.pt')
        variant_checkpoint = str(out_dir / f'goal_heads_train{args.train_seed}_on.pt')
        base.save(base_checkpoint)
        variant.save(variant_checkpoint)
        print(f'[saved] {base_checkpoint} {variant_checkpoint}', flush=True)

    base_train_last20 = float(np.mean(base_train[-20:]))
    variant_train_last20 = float(np.mean(variant_train[-20:]))
    primary = compare('eval planner w0 (base -> variant)', base_0, variant_0)
    free = compare('deterministic policy (base -> variant)',
                   base_policy, variant_policy)

    payload = {
        'experiment': 'goal_conditioned_heads',
        'train_seed': args.train_seed,
        'goal_conditioned_heads_variant': True,
        'checkpoints': {'base': base_checkpoint,
                        'variant': variant_checkpoint},
        'train_episodes': args.train_episodes,
        'eval_episodes': args.eval_episodes,
        'eval_seed_offset': args.eval_seed_offset,
        'eval_seeds': seeds,
        'base_train_last20_mean': base_train_last20,
        'variant_train_last20_mean': variant_train_last20,
        'train_regression': variant_train_last20 - base_train_last20,
        'base_train_last20_losses': loss_means(base_losses),
        'variant_train_last20_losses': loss_means(variant_losses),
        'comparisons': [primary, free],
        'primary_passed': (primary['bootstrap_lower_95'] > 0
                           and variant_train_last20 >= base_train_last20),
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
