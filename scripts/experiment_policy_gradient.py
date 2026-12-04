"""REINFORCE fine-tuning of the frozen checkpoint's policy on real reward.

All earlier experiments distil a planner that is a *worse actor* than the
distilled policy, so more imitation has nothing to teach. This experiment
learns from the environment return instead: roll the policy, compute
discounted returns, use the frozen value head as a baseline, and take a
score-function step on the policy head only.

Protocol (fixed before the run):
- Start from results/plan_distill_policy.pt (the best measured policy A).
- Train rollouts use seeds 10000+ (disjoint from every eval block).
- Tuning evaluation: seeds 9300-9319 (never used before). Gate: paired
  bootstrap 95% lower bound of (PG - A) > 0 on policy-only evaluation.
- If the gate passes, confirm on the still-unused block 9500-9519.

Usage:
    python -m scripts.experiment_policy_gradient \
        --checkpoint results/plan_distill_policy.pt \
        --eval-seed-offset 9300 --out results/plan_pg_tuning.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from soul.config import Config
from soul.demo import PendulumEnv
from soul.soul import Soul
from scripts.experiment_plan_distill import evaluate_policy, load_soul
from scripts.experiment_plan_value import bootstrap_lower_95


def rollout(soul, seed, steps=200, gamma=0.99):
    """One stochastic episode; returns detached transition tensors."""
    env = PendulumEnv(seed=seed)
    env.reset(np.random.default_rng(seed))
    soul.reset_state()
    soul.set_goal(env.goal_vec())
    goal = torch.as_tensor(soul._goal, dtype=torch.float32)
    h = torch.zeros(1, soul.model.hidden)
    z = torch.zeros(1, soul.model.latent)
    prev = torch.zeros(1, soul.cfg.model.action_dim)
    obs = env._obs()
    rows = []
    total = 0.0
    with torch.no_grad():
        for _ in range(steps):
            enc = soul._encode_observation(obs)
            vec = np.concatenate([enc['values'], enc['mask'], enc['text']])
            o = torch.as_tensor(vec, dtype=torch.float32).unsqueeze(0)
            h, _, _ = soul.model.dynamics.step(h, z, prev)
            z = soul.model.encoder(o)[0]
            mean, logstd, logits = soul.model.policy_head(h, z, goal)
            action = soul.model.policy_head.sample(
                mean, logstd, logits, deterministic=False)
            obs, reward, done, info = env.step(action.squeeze(0).numpy())
            rows.append((h.squeeze(0), z.squeeze(0), goal.squeeze(0),
                         action.squeeze(0), float(reward)))
            # The next recurrence sees what the environment actually applied.
            prev = torch.as_tensor(
                info['applied_action'], dtype=torch.float32).unsqueeze(0)
            total += float(reward)
            if done:
                break
    returns = []
    running = 0.0
    for _, _, _, _, reward in reversed(rows):
        running = reward + gamma * running
        returns.append(running)
    returns.reverse()
    return rows, returns, total


def train(soul, args):
    torch.manual_seed(args.train_seed)
    policy_params = list(soul.model.policy_head.parameters())
    opt = torch.optim.Adam(policy_params, lr=args.lr)
    soul.model.value_head.eval()
    history = []
    for iteration in range(args.iterations):
        rows, returns = [], []
        episode_returns = []
        for i in range(args.episodes):
            seed = args.train_seed_offset + iteration * 1000 + i
            ep_rows, ep_returns, total = rollout(
                soul, seed, args.steps, args.gamma)
            rows.extend(ep_rows)
            returns.extend(ep_returns)
            episode_returns.append(total)
        h = torch.stack([r[0] for r in rows])
        z = torch.stack([r[1] for r in rows])
        g = torch.stack([r[2] for r in rows])
        actions = torch.stack([r[3] for r in rows])
        ret = torch.as_tensor(returns, dtype=torch.float32)
        with torch.no_grad():
            baseline = soul.model.value_head(h, z, g)
        adv = ret - baseline
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        adv = adv.clamp(-5.0, 5.0)
        mean, logstd, logits = soul.model.policy_head(h, z, g)
        logprob = soul.model.policy_head.log_prob(
            mean, logstd, logits, actions)
        loss = -(logprob * adv).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        history.append(float(loss.item()))
        print(f'[pg] iter {iteration + 1}/{args.iterations} '
              f'episodes={len(episode_returns)} '
              f'return={np.mean(episode_returns):.2f} '
              f'loss={history[-1]:.4f}', flush=True)
    return history


def summarize(base, variant):
    base = np.asarray(base, dtype=float)
    variant = np.asarray(variant, dtype=float)
    diff = variant - base
    return {
        'base_mean': float(base.mean()),
        'variant_mean': float(variant.mean()),
        'paired_mean_diff': float(diff.mean()),
        'bootstrap_lower_95': bootstrap_lower_95(diff),
        'wins': int((diff > 0).sum()),
        'base_rewards': base.tolist(),
        'variant_rewards': variant.tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default='results/plan_distill_policy.pt')
    ap.add_argument('--eval-episodes', type=int, default=20)
    ap.add_argument('--eval-seed-offset', type=int, default=9300)
    ap.add_argument('--iterations', type=int, default=5)
    ap.add_argument('--episodes', type=int, default=24)
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--gamma', type=float, default=0.99)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--train-seed-offset', type=int, default=10000)
    ap.add_argument('--train-seed', type=int, default=0)
    ap.add_argument('--save', default='')
    ap.add_argument('--variant-checkpoint', default='',
                    help='evaluate this saved policy instead of training')
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    t0 = time.time()
    seeds = [args.eval_seed_offset + i for i in range(args.eval_episodes)]

    base = load_soul(args.checkpoint)
    base_rewards = evaluate_policy(base, seeds)

    if args.variant_checkpoint:
        soul = load_soul(args.variant_checkpoint)
        history = []
        print(f'[pg] evaluating {args.variant_checkpoint}', flush=True)
    else:
        soul = load_soul(args.checkpoint)
        history = train(soul, args)
        if args.save:
            path = Path(args.save)
            path.parent.mkdir(parents=True, exist_ok=True)
            soul.save(str(path))
            print(f'[pg] saved {path}', flush=True)
    variant_rewards = evaluate_policy(soul, seeds)

    result = summarize(base_rewards, variant_rewards)
    payload = {**{k: v for k, v in result.items()
                  if k not in ('base_rewards', 'variant_rewards')},
               'checkpoint': args.checkpoint,
               'eval_seed_offset': args.eval_seed_offset,
               'eval_episodes': args.eval_episodes,
               'iterations': args.iterations,
               'episodes': args.episodes,
               'lr': args.lr,
               'gamma': args.gamma,
               'train_seed': args.train_seed,
               'variant_checkpoint': args.variant_checkpoint,
               'train_seed_offset': args.train_seed_offset,
               'loss_history': history,
               'base_rewards': result['base_rewards'],
               'variant_rewards': result['variant_rewards'],
               'wall_seconds': round(time.time() - t0, 1)}
    print(json.dumps({k: v for k, v in payload.items()
                      if not k.endswith('_rewards')}, indent=2), flush=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
