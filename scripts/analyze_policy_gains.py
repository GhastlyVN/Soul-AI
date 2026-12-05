"""Decompose a policy's return gap against LQR on the demo pendulum.

Rolls a checkpoint out deterministically, fits the linear map
``a ~ 1 + x + v`` that best explains its applied actions, then measures the
fitted controller, the LQR controller and a velocity-only controller on the
same seeds. Every controller runs through the real ``PendulumEnv`` so noise,
clipping and resets match checkpoint evaluation exactly.

LQR is derived from the environment parameters and the demo reward
``-(x^2 + 0.1 v^2)``; no magic gains.
"""

import argparse
import json

import numpy as np

from soul.demo import PendulumEnv
from scripts.experiment_plan_distill import load_soul

STEPS = 200


def lqr_gain(dt, k):
    A = np.array([[1.0 - k * dt * dt, dt], [-k * dt, 1.0]])
    B = np.array([[dt * dt], [dt]])
    Q = np.diag([1.0, 0.1])
    R = np.array([[1.0]])
    P = Q.copy()
    for _ in range(10000):
        S = R + B.T @ P @ B
        P_next = Q + A.T @ P @ A - A.T @ P @ B @ np.linalg.solve(S, B.T @ P @ A)
        if np.max(np.abs(P_next - P)) < 1e-13:
            P = P_next
            break
        P = P_next
    return np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A).ravel()


def simulate(seed, policy, steps=STEPS):
    env = PendulumEnv(seed=seed)
    env.reset(np.random.default_rng(seed))
    total = 0.0
    for _ in range(steps):
        action = np.array([policy(env.x, env.v)], dtype=np.float32)
        _, reward, done, _ = env.step(action)
        total += float(reward)
        if done:
            break
    return total


def roll_policy(soul, seed, steps=STEPS, planner=False):
    env = PendulumEnv(seed=seed)
    env.reset(np.random.default_rng(seed))
    soul.reset_state()
    soul.set_goal(env.goal_vec())
    if planner:
        import torch
        torch.manual_seed(seed)
    xs, vs, raw, applied, total = [], [], [], [], 0.0
    obs = env._obs()
    for _ in range(steps):
        xs.append(env.x)
        vs.append(env.v)
        action = soul.act(obs, deterministic=not planner)
        raw.append(float(action[0]))
        obs, reward, done, info = env.step(action)
        applied.append(float(info['applied_action'][0]))
        total += float(reward)
        if done:
            break
    return {
        'total': total,
        'x': np.array(xs),
        'v': np.array(vs),
        'raw': np.array(raw),
        'applied': np.array(applied),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('checkpoint')
    ap.add_argument('--label', default='')
    ap.add_argument('--eval-seed-offset', type=int, default=9700)
    ap.add_argument('--eval-episodes', type=int, default=10)
    ap.add_argument('--planner', action='store_true',
                    help='Act with the planner (stochastic) instead of the policy mean.')
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    soul = load_soul(args.checkpoint)
    seeds = [args.eval_seed_offset + i for i in range(args.eval_episodes)]

    policy_returns, rolls = [], []
    for seed in seeds:
        roll = roll_policy(soul, seed, planner=args.planner)
        policy_returns.append(roll['total'])
        rolls.append(roll)
    x = np.concatenate([r['x'] for r in rolls])
    v = np.concatenate([r['v'] for r in rolls])
    raw = np.concatenate([r['raw'] for r in rolls])
    actions = np.concatenate([r['applied'] for r in rolls])

    def fit(target):
        design = np.stack([np.ones_like(x), x, v], axis=1)
        coef, *_ = np.linalg.lstsq(design, target, rcond=None)
        resid = target - design @ coef
        return coef, resid

    coef, resid = fit(actions)
    raw_coef, raw_resid = fit(raw)

    k_lqr = lqr_gain(PendulumEnv().dt, PendulumEnv().k)
    controllers = {
        'lqr': lambda x, v: -(k_lqr[0] * x + k_lqr[1] * v),
        'velocity_only': lambda x, v: -(k_lqr[1] * v),
        'zero': lambda x, v: 0.0,
        'fitted_policy': lambda x, v: coef[0] + coef[1] * x + coef[2] * v,
        'fitted_no_bias': lambda x, v: coef[1] * x + coef[2] * v,
    }
    returns = {name: [simulate(s, fn) for s in seeds]
               for name, fn in controllers.items()}
    # Sanity: the LQR controller must at least beat doing nothing.
    assert np.mean(returns['lqr']) > np.mean(returns['zero']), (
        'LQR sanity check failed; check the gain sign or Riccati solve')

    label = args.label or args.checkpoint
    print(f'{label}: policy mean={np.mean(policy_returns):.2f}'
          f'  mean_applied={actions.mean():+.4f} mean_raw={raw.mean():+.4f}'
          f'  mean_x={x.mean():+.4f} mean_v={v.mean():+.4f}')
    print(f'  fitted applied a = {coef[0]:+.4f} {coef[1]:+.4f}*x'
          f' {coef[2]:+.4f}*v  resid_std={resid.std():.4f}'
          f'  | raw intercept={raw_coef[0]:+.4f} resid_std={raw_resid.std():.4f}')
    print(f'  LQR    a = {-k_lqr[0]:+.4f}*x {-k_lqr[1]:+.4f}*v'
          f'  mean={np.mean(returns["lqr"]):.2f}')
    for name in ('velocity_only', 'zero', 'fitted_policy', 'fitted_no_bias'):
        print(f'  {name:<15} mean={np.mean(returns[name]):.2f}')

    payload = {
        'label': label,
        'eval_seed_offset': args.eval_seed_offset,
        'eval_episodes': args.eval_episodes,
        'planner': bool(args.planner),
        'policy_mean': float(np.mean(policy_returns)),
        'mean_applied': float(actions.mean()),
        'mean_raw': float(raw.mean()),
        'mean_x': float(x.mean()),
        'mean_v': float(v.mean()),
        'fit_intercept': float(coef[0]),
        'fit_x': float(coef[1]),
        'fit_v': float(coef[2]),
        'fit_resid_std': float(resid.std()),
        'raw_fit_intercept': float(raw_coef[0]),
        'raw_fit_resid_std': float(raw_resid.std()),
        'lqr_x': float(-k_lqr[0]),
        'lqr_v': float(-k_lqr[1]),
        'means': {name: float(np.mean(r)) for name, r in returns.items()},
        'returns': {'policy': policy_returns, **returns},
    }
    print(json.dumps(payload['means'], indent=2))
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as fh:
            json.dump(payload, fh, indent=2)


if __name__ == '__main__':
    main()
