"""Offline planner distillation: teach the policy the planner's choices.

Loads one frozen checkpoint, reconstructs latent states from its replay
buffer, asks the planner which action it would pick at each state, and
trains only the policy head to imitate that action. World model, reward
and value heads stay frozen.

Evaluation compares the base policy and the distilled policy on the same
held-out environment seeds, both with the planner off (policy mean) and
on (paired planner arms).

Usage:
    python -m scripts.experiment_plan_distill \
        --checkpoint results/plan_value_seed1.pt \
        --eval-episodes 20 --eval-seed-offset 8600 \
        --out results/plan_distill_tuning.json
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
from scripts.experiment_plan_value import bootstrap_lower_95, evaluate_planner


def load_soul(path):
    raw = torch.load(path, map_location='cpu', weights_only=False)
    soul = Soul(Config.from_dict(raw['config']), trusted_checkpoint=True)
    soul.load(path, trusted=True)
    return soul


def collect_states(soul, max_states, start=0):
    """Reconstruct (h, z, goal) for replay rows with the model's own encoder."""
    states = []
    with torch.no_grad():
        for ep in soul.replay.episodes[start:]:
            if ep.length < 2:
                continue
            values = torch.as_tensor(
                np.stack(ep.values), dtype=torch.float32)
            masks = torch.as_tensor(np.stack(ep.masks), dtype=torch.float32)
            texts = torch.as_tensor(np.stack(ep.texts), dtype=torch.float32)
            actions = torch.as_tensor(
                np.stack(ep.actions), dtype=torch.float32)
            goals = torch.as_tensor(np.stack(ep.goals), dtype=torch.float32)
            obs_in = torch.cat([values, masks, texts], dim=-1).unsqueeze(0)
            valid = torch.ones((1, len(ep)), dtype=torch.float32)
            out = soul.model.dynamics.observe_sequence(
                obs_in, actions.unsqueeze(0), soul.model.encoder, valid)
            # Row 0 was stepped with a zero action (no predecessor action in
            # the window), so drop it and keep only valid transitions.
            h = out['h_seq'].squeeze(0)[1:]
            z = out['z_seq'].squeeze(0)[1:]
            states.append((h, z, goals[1:]))
            if sum(s[0].shape[0] for s in states) >= max_states:
                break
    if not states:
        raise SystemExit('checkpoint replay is empty; cannot distil')
    h = torch.cat([s[0] for s in states])[:max_states]
    z = torch.cat([s[1] for s in states])[:max_states]
    g = torch.cat([s[2] for s in states])[:max_states]
    return h, z, g


def planner_targets(soul, h, z, g, candidates, value_weight, clip, seed):
    """Return the continuous action the planner would pick at each state."""
    torch.manual_seed(seed)
    n = h.shape[0]
    mean, logstd, logits = soul.model.policy_head(h, z, g)
    cand = torch.stack([
        soul.model.policy_head.sample(mean, logstd, logits, deterministic=False)
        for _ in range(candidates)
    ], dim=1)  # (N, K, A)
    cont_dim = soul.model.policy_head.cont_dim
    if clip and cont_dim > 0:
        cand[..., :cont_dim] = cand[..., :cont_dim].clamp(-1.0, 1.0)
    flat = cand.reshape(n * candidates, -1)
    h_b = h.repeat_interleave(candidates, dim=0)
    z_b = z.repeat_interleave(candidates, dim=0)
    g_b = g.repeat_interleave(candidates, dim=0)
    h_next, _, _ = soul.model.dynamics.step(h_b, z_b, flat)
    pred = z_b + soul.model.action_effect_head(h_next, z_b, flat)
    score = (soul.model.reward_head(h_next, pred)
             - 0.05 * flat.square().mean(-1))
    if value_weight > 0:
        score = score + value_weight * float(soul.cfg.train.gamma) * (
            soul.model.value_head(h_next, pred, g_b))
    best = score.reshape(n, candidates).argmax(dim=1)
    chosen = cand[torch.arange(n), best]
    return chosen[:, :cont_dim].detach()


def distil_policy(soul, h, z, g, args):
    policy_params = list(soul.model.policy_head.parameters())
    opt = torch.optim.Adam(policy_params, lr=args.lr)
    history = []
    for iteration in range(args.iterations):
        target = planner_targets(
            soul, h, z, g, args.candidates, args.value_weight,
            args.clip, seed=args.seed + iteration)
        for step in range(args.steps_per_iter):
            mean, _, _ = soul.model.policy_head(h, z, g)
            loss = (mean - target).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 25 == 0:
                history.append(float(loss.item()))
        print(f'[distil] iter {iteration + 1}/{args.iterations} '
              f'loss={history[-1]:.5f}', flush=True)
    return history


def evaluate_policy(soul, seeds, steps=200, record=False):
    rewards = []
    for index, seed in enumerate(seeds):
        if (index + 1) % 10 == 0:
            print(f'[policy] {index + 1}/{len(seeds)} '
                  f'mean={np.mean(rewards):.2f}', flush=True)
        env = PendulumEnv(seed=seed)
        env.reset(np.random.default_rng(seed))
        soul.reset_state()
        soul.set_goal(env.goal_vec())
        torch.manual_seed(seed)
        obs = env._obs()
        total = 0.0
        for _ in range(steps):
            action = soul.act(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            # The environment clips the action; feed the applied one back so
            # the recurrence is not fed values the world model never saw.
            soul.observe(obs, action, reward, done, record=record,
                         applied_action=info.get('applied_action'))
            total += float(reward)
            if done:
                break
        rewards.append(total)
    return rewards


def run_arms(soul, seeds, value_weight, policy_only=False):
    """Evaluate both planner clip modes and the planner-free policy."""
    if policy_only:
        return (evaluate_policy(soul, seeds),)
    soul.cfg.model.plan_clip_actions = True
    plan_clip = evaluate_planner(soul, value_weight, seeds, use_applied=True)
    soul.cfg.model.plan_clip_actions = False
    plan_noclip = evaluate_planner(soul, value_weight, seeds, use_applied=True)
    soul.cfg.model.plan_clip_actions = True
    policy = evaluate_policy(soul, seeds)
    return plan_clip, plan_noclip, policy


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
    ap.add_argument('--checkpoint', default='results/plan_value_seed1.pt')
    ap.add_argument('--eval-episodes', type=int, default=20)
    ap.add_argument('--eval-seed-offset', type=int, default=8600)
    ap.add_argument('--candidates', type=int, default=12)
    ap.add_argument('--value-weight', type=float, default=2.0)
    ap.add_argument('--clip', action='store_true', default=True)
    ap.add_argument('--no-clip', dest='clip', action='store_false')
    ap.add_argument('--iterations', type=int, default=3)
    ap.add_argument('--steps-per-iter', type=int, default=100)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--max-states', type=int, default=3000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--save-distilled', default='',
                    help='optional path to save the distilled checkpoint')
    ap.add_argument('--compare-checkpoint', default='',
                    help='earlier distilled checkpoint; policy arms are '
                         'paired as (this checkpoint -> new distilled)')
    ap.add_argument('--init-checkpoint', default='',
                    help='start distillation from this checkpoint instead of '
                         '--checkpoint (e.g. the already distilled policy)')
    ap.add_argument('--dagger-episodes', type=int, default=0,
                    help='roll this many episodes with the init policy and '
                         'label the visited states instead of the old replay')
    ap.add_argument('--dagger-seed-offset', type=int, default=9900,
                    help='environment seed for the first DAgger rollout')
    ap.add_argument('--policy-only', action='store_true',
                    help='skip the two planner arms; evaluate policy only')
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    t0 = time.time()
    seeds = [args.eval_seed_offset + i for i in range(args.eval_episodes)]

    base = load_soul(args.checkpoint)
    base_arms = run_arms(base, seeds, args.value_weight,
                         policy_only=args.policy_only)

    distilled = load_soul(args.init_checkpoint or args.checkpoint)
    if args.dagger_episodes > 0:
        start = len(distilled.replay.episodes)
        collect_seeds = [args.dagger_seed_offset + i
                         for i in range(args.dagger_episodes)]
        evaluate_policy(distilled, collect_seeds, record=True)
        h, z, g = collect_states(distilled, args.max_states, start=start)
        print(f'[dagger] {h.shape[0]} states from '
              f'{args.dagger_episodes} own-policy episodes', flush=True)
    else:
        h, z, g = collect_states(base, args.max_states)
    print(f'[states] {h.shape[0]} training states', flush=True)

    history = distil_policy(distilled, h, z, g, args)
    if args.save_distilled:
        save_path = Path(args.save_distilled)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        distilled.save(str(save_path))
        print(f'[distil] saved {save_path}', flush=True)
    distilled_arms = run_arms(distilled, seeds, args.value_weight,
                              policy_only=args.policy_only)

    names = ('policy_deterministic',) if args.policy_only else (
        'planner_clip', 'planner_noclip', 'policy_deterministic')
    payload = {
        'checkpoint': args.checkpoint,
        'eval_seed_offset': args.eval_seed_offset,
        'eval_episodes': args.eval_episodes,
        'value_weight': args.value_weight,
        'clip_candidates': args.clip,
        'candidates': args.candidates,
        'iterations': args.iterations,
        'steps_per_iter': args.steps_per_iter,
        'lr': args.lr,
        'max_states': args.max_states,
        'applied_action_feedback': True,
        'distill_loss': history,
        'save_distilled': args.save_distilled,
        'init_checkpoint': args.init_checkpoint,
        'dagger_episodes': args.dagger_episodes,
        'dagger_seed_offset': args.dagger_seed_offset,
        'arms': {},
        'wall_seconds': 0.0,
    }
    for name, base_r, dist_r in zip(names, base_arms, distilled_arms):
        payload['arms'][name] = summarize(base_r, dist_r)
    if args.compare_checkpoint:
        previous = load_soul(args.compare_checkpoint)
        previous_policy = evaluate_policy(previous, seeds)
        payload['compare_checkpoint'] = args.compare_checkpoint
        payload['arms']['policy_vs_previous_distilled'] = summarize(
            previous_policy, distilled_arms[-1])
    payload['wall_seconds'] = round(time.time() - t0, 1)

    summary = {name: {k: v for k, v in row.items()
                      if k not in ('base_rewards', 'variant_rewards')}
               for name, row in payload['arms'].items()}
    print(json.dumps(summary, indent=2), flush=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
