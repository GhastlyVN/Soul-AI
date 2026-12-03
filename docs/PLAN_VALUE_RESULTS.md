# Planner value-bootstrap: measured results

`ModelConfig.plan_value_weight` adds `w * gamma * V(s')` to the planner score:

```
score = reward_head(s') - 0.05 * mean(a^2) + w * gamma * value_head(s')
```

Default `w = 0.0` keeps the historical one-step planner byte-identical. The
value head already existed and is trained by the imagination actor-critic, but
the planner never used it before.

## Protocol

- Environment: `soul.demo.PendulumEnv`, configuration identical to `soul/demo.py`
  (`hidden=64`, `latent=16`, `action=1`, `goal=4`, `updates_per_batch=1`,
  `batch=4`, `seq=16`).
- One checkpoint is trained with `w = 0`; policy weights are then frozen.
- Both planner weights are evaluated on the **same** environment seeds, with
  torch reseeded per seed so both arms see the same candidate stream. Only the
  scoring rule changes.
- Paired differences: `variant_reward - base_reward` (Pendulum rewards are
  negative, so positive is better).
- Bootstrap: `rng = np.random.default_rng(7)`,
  `idx = rng.integers(0, n, size=(2000, n))`, sorted 95% lower index `49`.

## Run 1 (exploratory, not reproducible as recorded)

- Train seed 0, 100 episodes. Training reward, last 20: **-76.12**.
- Holdout seeds 7000-7029 (30 episodes).
- Planner `w=0`: mean **-50.25**; planner `w=1`: mean **-31.19**.
- Paired mean difference: **+19.06**; bootstrap 95% lower: **+13.63**;
  30/30 seeds improved. Wall time 6672 s.

Caveat: this run was made before the script seeded `torch` and did not save its
checkpoint, so it is exploratory only and is **not** the merge gate evidence.
The numbers are the raw output of `scripts.experiment_plan_value` as run.

## Run 2 (seeded confirmation)

Pending. Protocol: train seed 1, 60 episodes, checkpoint saved to
`results/plan_value_seed1.pt`, holdout seeds 8100-8119 (20 episodes). Both arms
use the same checkpoint and candidate stream. This run, not Run 1, is the
evidence used for the merge decision.

## Scope

This measures planner-only acting with a frozen policy trained by the old
planner. It does **not** measure training with `w > 0`, does not cover the
MiniCraft alpha, and does not establish that `w = 1.0` is best for other
checkpoints. Default stays `0.0` until broader evidence exists.
