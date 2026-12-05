"""How does a saved policy's action depend on pendulum position and velocity?

Deterministic rollouts on one seed block; correlations are pooled over steps.
`partial(a,x|v)` removes the linear velocity component. Raw and applied
(clipped) actions are both reported because the environment clips at +/-1.
"""
import argparse

import numpy as np

from soul.demo import PendulumEnv
from scripts.experiment_plan_distill import load_soul


def _partial(x, v, a):
    r_ax = np.corrcoef(a, x)[0, 1]
    r_av = np.corrcoef(a, v)[0, 1]
    r_xv = np.corrcoef(x, v)[0, 1]
    return (r_ax - r_xv * r_av) / np.sqrt((1 - r_xv ** 2) * (1 - r_av ** 2))


def run(soul, seeds, steps=200):
    xs, vs, raw, applied, rewards = [], [], [], [], []
    for seed in seeds:
        env = PendulumEnv(seed=seed)
        env.reset(np.random.default_rng(seed))
        soul.reset_state()
        soul.set_goal(env.goal_vec())
        obs = env._obs()
        total = 0.0
        for _ in range(steps):
            action = soul.act(obs, deterministic=True)
            xs.append(env.x)
            vs.append(env.v)
            raw.append(float(action[0]))
            obs, reward, done, info = env.step(action)
            applied.append(float(info['applied_action'][0]))
            soul.observe(obs, action, reward, done,
                         applied_action=info.get('applied_action'))
            total += float(reward)
            if done:
                break
        rewards.append(total)
    return (np.array(xs), np.array(vs), np.array(raw),
            np.array(applied), rewards)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('checkpoint')
    ap.add_argument('--label', default='')
    ap.add_argument('--eval-seed-offset', type=int, default=9700)
    ap.add_argument('--eval-episodes', type=int, default=10)
    args = ap.parse_args()
    soul = load_soul(args.checkpoint)
    seeds = [args.eval_seed_offset + i for i in range(args.eval_episodes)]
    x, v, raw, applied, rewards = run(soul, seeds)
    name = args.label or args.checkpoint
    print(f'{name}: return={np.mean(rewards):.2f}'
          f' raw corr(a,x)={np.corrcoef(raw, x)[0, 1]:+.3f}'
          f' corr(a,v)={np.corrcoef(raw, v)[0, 1]:+.3f}'
          f' partial={_partial(x, v, raw):+.3f}'
          f' | applied corr(a,x)={np.corrcoef(applied, x)[0, 1]:+.3f}'
          f' corr(a,v)={np.corrcoef(applied, v)[0, 1]:+.3f}'
          f' partial={_partial(x, v, applied):+.3f}')


if __name__ == '__main__':
    main()
