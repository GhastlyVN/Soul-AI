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
   branch series by `ModelConfig.plan_value_weight` (default `0.0`); see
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
- Clip helps baseline (+21.55, lower +9.16) but hurts with value term
  (−11.36, lower −27.40). Rollout (h=2,3) does not help. See
  `docs/PLAN_VALUE_RESULTS.md` for full numbers.

## Remaining limitations (not fixed here)

- **Reward and continue heads are not goal-conditioned.** `RewardHead` and
  `ContinueHead` take `(h, z)`; `PolicyHead` and `ValueHead` also take `goal`
  (`soul/model.py`). With one fixed goal this is invisible, but a multi-goal
  agent cannot predict different rewards for different goals. Fixing it changes
  the checkpoint format and needs retraining.
- **The demo evaluates with the planner off.** `run_episode` calls
  `soul.act(obs, deterministic=not train)` (`soul/demo.py:122`), and
  `deterministic=True` bypasses `plan_action` entirely (`soul/soul.py:402`).
  So `--eval-only` measures the policy mean, not planning. The planner
  experiments avoid this by calling `act(..., deterministic=False)`.
- **Planning never teaches the policy.** The planner picks among policy samples,
  but no loss moves the policy toward the planner's choice. Planning improves
  acting, not learning. Planner distillation is the obvious next step and is
  not implemented.
- **Imagination rolls unclipped continuous actions.** `imagine.py` builds
  `cont_action = mean + noise` without clipping, while replay stores the
  environment's applied (clipped) action. The planner fix aligns acting with
  replay, but the actor-critic still trains on an action range the environment
  does not execute. Fixing that changes training and needs a fresh checkpoint.
- **Training with `plan_value_weight > 0` is unmeasured.** The two-arm
  train-time A/B was started and stopped because the machine has 4 GB RAM and
  began paging heavily; no result exists. Do not claim a training benefit.
- **One checkpoint.** All planner tests use `results/plan_value_seed1.pt`
  (train seed 1, 60 episodes, train last-20 return -174.25). It is a weak
  policy; the effect may differ on a stronger or differently trained model.
- **Multi-step rollout depends on world-model accuracy.** This audit does not
  re-measure open-loop model error; a bad model can make longer rollouts worse,
  which is why rollout is opt-in and measured rather than default-on.
- **No MiniCraft / Phase 0–1 claims.** Nothing here touches those results.

## What would move the needle next

1. Train two arms (`w=0` vs the selected `w`) from the same seed, then
   cross-evaluate on fresh seeds. Needs roughly 1–2 hours and enough RAM.
2. Add goal conditioning to reward/continue heads with a new checkpoint format,
   then retrain and compare.
3. Distil planner choices into the policy (cross-entropy or regression on the
   selected action) and measure whether it improves learning, not just acting.
