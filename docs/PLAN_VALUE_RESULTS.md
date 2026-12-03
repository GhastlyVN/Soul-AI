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
  negative, so positive is better). Episode return is the sum over at most 200
  steps, as defined by the environment.
- Bootstrap: `rng = np.random.default_rng(7)`,
  `idx = rng.integers(0, n, size=(2000, n))`, sorted 95% lower index `49`.

## Run 1 (exploratory; not reproducible as recorded)

- Train seed 0, 100 episodes. Training reward, last 20: **-76.12**.
- Holdout seeds 7000-7029 (30 episodes).
- Planner `w=0`: mean **-50.25**; planner `w=1`: mean **-31.19**.
- Paired mean **+19.06**, median +13.20, sd 16.76; 30/30 seeds improved.
- Bootstrap 95% CI: **[+13.63, +25.40]**. Wall time 6672 s.

Caveat: this run predates torch seeding and saved no checkpoint, so it is
exploratory only. It is consistent with Run 2 but is not the gate evidence.

## Run 2 (seeded confirmation — merge gate)

- Train seed 1, 60 episodes; `torch.manual_seed(1)` set before model creation.
- Training reward, last 20: **-174.25**. Policy here is weaker than Run 1
  because it trained for fewer episodes; it is not a training-quality claim.
- Checkpoint saved as `results/plan_value_seed1.pt` (git-ignored, 52 MB).
- Holdout seeds 8100-8119 (20 episodes), never used for tuning.
- Planner `w=0`: mean **-308.08**; planner `w=1`: mean **-181.89**.
- Paired mean **+126.18**, median +94.47, sd 141.08; 17/20 seeds improved.
- Bootstrap 95% CI: **[+70.97, +191.60]** — lower bound strictly `> 0`.
- Wall time 3373 s.
- Re-evaluation of the saved checkpoint on the same seeds reproduced the values
  exactly: base -308.0790146058, variant -181.8945199796, diff +126.1844946262.

This run passes the pre-registered paired-holdout gate for the mechanism.

## Limits

- Planner-only acting with a frozen policy trained by the old planner. It does
  **not** measure training with `w > 0`, so it says nothing about whether
  enabling the term during learning helps or hurts.
- One checkpoint per run; only `w = 1.0` was tested on Run 2.
- MiniCraft and Phase 0/1 alpha results are untouched; no model-quality or
  promotion claim is made here.
- The checkpoint is not committed, so reproducing Run 2 requires re-running
  `scripts/experiment_plan_value` with the recorded seed and episode count.
