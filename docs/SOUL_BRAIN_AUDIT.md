# Soul brain audit — 2026-12-03

Scope: read the core perceive → plan → act → learn path (`soul/soul.py`,
`soul/model.py`, `soul/trainer.py`, `soul/imagine.py`, `soul/demo.py`) and the
planner experiments. This is a code-and-measurement audit, not a claim that the
model is generally intelligent. Anything not measured here is labelled as such.

## Defects and gaps found (with evidence)

1. **The planner scored actions the environment never applies.**
   `Soul.plan_action` sampled continuous candidates and scored them raw
   (`soul/soul.py`), while `PendulumEnv.step` clips to `[-1, 1]`
   (`soul/demo.py:90`), and `run_episode` stores `info['applied_action']` in
   replay (`soul/demo.py:126`). The world model is therefore trained on clipped
   actions but asked to score unclipped ones. Fixed by `plan_clip_actions`
   (default `True`), covered by
   `test_plan_clip_actions_returns_the_applied_action`.

2. **`plan_horizon` and `plan_elite` were dead config.** Both were validated in
   `ModelConfig` but never read by `Soul.act`/`plan_action`, so the planner was
   always one step. Implemented as opt-in `plan_rollout`: after one-step
   scoring, the top `plan_elite` candidates are extended for `plan_horizon`
   steps with the learned dynamics, action-effect head, reward head and value
   head. Default `False` keeps the historical planner. Covered by
   `test_plan_rollout_adds_lookahead_steps`.

3. **The planner ignored the trained value head.** Fixed earlier in this
   branch series by `ModelConfig.plan_value_weight` (default `2.0` since
   2026-12-09, after four training seeds; formerly `0.0`); see
   `docs/PLAN_VALUE_RESULTS.md` for the paired measurements.

## Measured effects

Numbers live in `docs/PLAN_VALUE_RESULTS.md` and `results/*.json`. The short
version:

- Value term on a frozen checkpoint: positive paired effect across independent
  seed sets. The `w=2` arm was selected on tuning seeds `8300-8319` and then
  confirmed on fresh seeds `9100-9119`: baseline mean -95.61, `w=2` mean
  -67.67, paired mean +27.93, bootstrap 95% lower +10.29 (12/20 wins).
  A second fresh block `9200-9219` replicated the effect: baseline -230.23,
  `w=2` -158.63, paired mean +71.60, lower +44.32 (17/20 wins).
- Corrected-feedback ablation (seed block `9600-9619`, checkpoint
  `plan_value_seed1.pt`): clip helps the baseline (+23.86, lower +12.08) and
  does **not** hurt with the value term (+15.36 vs noclip, lower -3.22; 13/20,
  not significant). The old "clip hurts with the value term" result was an
  artifact of raw-action feedback in the noclip arms. Rollout (h=2,3) still
  does not help. See `docs/PLAN_VALUE_RESULTS.md`.
- Policy-gradient fine-tuning on the real demo reward beats the distilled
  policy by a consistent margin that grows with more iterations, up to 210:
  5 seeded iterations +1.81 (lower +1.30), 15 iterations +5.88 (lower +3.92)
  on tuning `6000-6019`; 15 beat 5 by +4.07 (lower +2.60). PG15 confirmed on
  the fresh block `6100-6119`: +5.40, lower +3.66, 20/20 wins. 30 iterations
  beat A by +13.16 (lower +9.43) on tuning `6200-6219` and confirmed on
  `6300-6319`: +12.76, lower +8.31, 20/20 wins; it also beats PG15 by +6.66
  (lower +4.24). 60 iterations beat A by +23.57 (lower +15.14) on tuning
  `6400-6419` and confirmed on `6500-6519`: +8.96, lower +4.77, 19/20 wins;
  it also beats PG30 by +10.60 (lower +6.69) on tuning and +3.77 (lower +1.82)
  on the fresh block. 90 iterations beat A by +20.25 (lower +11.43) on tuning
  `6600-6619` and confirmed on `6700-6719`: +36.39, lower +24.64, 20/20 wins;
  it also beats PG60 by +4.37 (lower +2.15) on tuning and +8.06 (lower +5.26)
  on the fresh block. 120 iterations beat A by +25.47 (lower +14.84) on tuning
  `6800-6819` and confirmed on `6900-6919`: +41.59, lower +27.06, 18/20 wins;
  it also beats PG90 by +3.83 (lower +2.15) on tuning and +6.33 (lower +4.06)
  on the fresh block. 150 iterations beat A by +24.28 (lower +13.05) on tuning
  `7000-7019` and confirmed on `7100-7119`: +19.91, lower +8.84, 19/20 wins;
  it also beats PG120 by +3.10 (lower +1.63) on tuning and +2.10 (lower +0.99)
  on the fresh block. 180 iterations beat A by +36.21 (lower +22.56) on tuning
  `7200-7219` and confirmed on `7300-7319`: +38.95, lower +22.32, 20/20 wins;
  it also beats PG150 by +3.14 (lower +2.31) on tuning and +3.70 (lower +2.42)
  on the fresh block. 210 iterations beat A by +46.45 (lower +30.51) on tuning
  `7400-7419` and confirmed on `7500-7519`: +35.24, lower +23.89, 20/20 wins;
  it also beats PG180 by +2.51 (lower +1.73) on tuning and +2.07 (lower +1.54)
  on the fresh block. PG210 is the best policy on the PG ladder. Its diagnostic
  (corr(a,x) +0.323, corr(a,v) -0.898, partial +0.120) is only marginally
  different from PG180 (+0.310, -0.897, +0.124), so position feedback is at a
  plateau and the pre-registered "more iterations" ladder ends here. The
  train-time value checkpoints also beat PG210 on a paired fresh block
  `9880-9899` (policy-only): PG210 -23.28, seed 2 `w=2` -17.19 (+6.09, lower
  +1.58, 16/20), seed 3 `w=2` -14.92 (+8.36, lower +5.77, 19/20). That is a
  paired gate, so the train-time `w=2` recipes are better than PG210.

## Remaining limitations (not fixed here)

- **Reward and continue heads are not goal-conditioned.** `RewardHead` and
  `ContinueHead` take `(h, z)`; `PolicyHead` and `ValueHead` also take `goal`
  (`soul/model.py`). With one fixed goal this is invisible, but a multi-goal
  agent cannot predict different rewards for different goals. Fixing it changes
  the checkpoint format and needs retraining.
- **The demo used to evaluate with the planner off.** `run_episode` calls
  `soul.act(obs, deterministic=not train)` (`soul/demo.py`), and
  `deterministic=True` bypasses `plan_action`. Hence `--eval-only` measured the
  policy mean. Now `--plan` keeps the planner on during evaluation; the default
  is unchanged for backward compatibility.
- **Planning still does not teach the policy online.** Planner distillation is
  implemented and measured **offline** (see `docs/PLAN_VALUE_RESULTS.md`):
  policy-only return improves by +137.54 on a fresh holdout, lower +78.69.
  Online training with `plan_distill_weight=1.0` **was measured on train seed
  2 and failed**: train return last-20 -110.42 → -173.29; planner-free policy
  on `7600-7619` -64.64 → -92.65, paired **-28.01**, lower **-38.05**, 1/20
  wins. Default `plan_distill_weight=0.0` stays.
- **Imagination used to roll unclipped continuous actions.** `imagine.py` now
  clips imagined actions to `[-1, 1]`, matching the applied actions stored in
  replay. This changes training and its effect has **not** been measured; it is
  a consistency fix, not a demonstrated gain.
- **Evaluation recurrence used the raw action.** The environment clips actions
  to `[-1, 1]`, but the experiment helpers fed the unclipped policy output back
  into the recurrence. `evaluate_planner(..., use_applied=True)` and the demo
  now feed the applied action. The distillation effect survived the correction
  unchanged; historical noclip planner numbers are suspect.
- **Training with `plan_value_weight > 0` was unmeasured until now.** It has
  since been measured on the Codespace (`scripts/experiment_plan_value_training`,
  train seed 2, 100 episodes, 2 cores / 7 GB). Training with `w=2` beats `w=0`
  on fresh seeds `9800-9819`: planner `w=0` -84.35 -> -46.37, paired +37.99,
  lower +25.72, 20/20; planner-free -35.76 -> -23.42, +12.34, lower +4.45.
  Confirmed on `9820-9839`: +30.67 (lower +19.53) planner, +9.38 (lower +4.58)
  planner-free. Replicated on train seed 3: +9.51 (lower +6.11) on `9840-9859`,
  confirmed +18.16 (lower +12.19) on `9860-9879`, 20/20 in every gate. The
  seed-3 `w=2` checkpoint also acts near LQR (-36.17 vs LQR -36.55 on
  `9700-9709`). Four seeds pass; `plan_value_weight=2.0` is measured-better and
  is the default since 2026-12-09 (saved checkpoints keep their own value).
- **The real policy defect is a constant action offset, not weak position
  feedback.** Fitting the saved policies as `a ~ 1 + x + v` shows a large
  negative intercept (`-0.32` PG210, `-0.37` A) that moves the resting point to
  `x ~ a/2`. Subtracting the calibrated mean action improves PG210 by +5.39
  (lower +1.13) on `7810-7829` and +5.98 (lower +2.55, 16/20) on the
  confirmatory block `7830-7849`. Training with `w=2` already removes it: the
  seed-2 `w=2` checkpoint fits `+0.13 -0.656x -0.704v`, close to LQR
  `-0.194x -0.743v`, and scores -35.84 vs -50.59 for PG210 on `9700-9709`.
  The pendulum reward is `-(x^2 + 0.1 v^2)`, so velocity damping is nearly
  optimal; "weak position feedback" was never the main lever.
- **One checkpoint.** All planner tests use `results/plan_value_seed1.pt`
  (train seed 1, 60 episodes, train last-20 return -174.25). It is a weak
  policy; the effect may differ on a stronger or differently trained model.
- **Multi-step rollout depends on world-model accuracy.** This audit does not
  re-measure open-loop model error; a bad model can make longer rollouts worse,
  which is why rollout is opt-in and measured rather than default-on.
- **No MiniCraft / Phase 0–1 claims.** Nothing here touches those results.

## What would move the needle next

1. Replicate the train-time `w=2` A/B on a second train seed (pre-registered
   `9840-9879`, confirm `9860-9879`). Seed 2 passed decisively; change the
   default only if the replicate passes.
2. Add goal conditioning to reward/continue heads with a new checkpoint format,
   then retrain and compare.
3. Train with `plan_distill_weight > 0` and check that the offline gain does
   not degrade the world model or the value head. Offline distillation is
   already measured; online is not.
4. Remove the constant action offset at the source (training), not only by
   calibration. The seed-2 `w=2` checkpoint already fits an offset near zero;
   verify whether that holds across seeds, or add an explicit bias penalty.
   Do not chase position feedback: the reward makes damping near-optimal and
   the diagnostic shows position feedback at a plateau.
