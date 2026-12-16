CHANGELOG_SOUL.md — sửa tối thiểu cho RAWA (G3.0 transition mask, G3.1 infrastructure); không thêm mạng/tầng/thư viện mới

2026-10-11 — `soul/demo.py`: `PendulumEnv.step()` đưa action đã clip vào `info['applied_action']`, đúng hợp đồng mà collector, evaluator, plan và verify đang đọc. Không đổi động lực học hay giá trị action áp dụng.
2026-10-11 — `soul/soul.py`: `Soul.observe(..., applied_action=...)` tùy chọn ghi action môi trường thực tế vào replay/event và trạng thái action hồi quy. Lệnh gọi cũ vẫn dùng `action` như trước.
2026-10-11 — `soul/diag_actioncausal.py`: phép đo prior chỉ đưa phần input có action vào chuỗi; bỏ observation lookahead cuối vốn dành cho target của replay, tránh lệch độ dài actions/observations.
2026-10-11 — `soul/diag_prior.py`, `soul/diag_final.py`: các phép đo dùng chuỗi input cùng độ dài với action/reward, bỏ hàng lookahead chỉ dành cho target replay.
2026-10-11 — `soul/soul.py`: `observe(record=False)` cho phép evaluator tiến trạng thái runtime mà không ghi episode đánh giá vào replay hoặc memory; mặc định vẫn ghi như trước.
2026-10-11 — `soul/train.py` health metric căn observation theo độ dài action, đúng quy ước replay và Trainer.learn(). `soul/plan.py` open-loop/counterfactual cũng bỏ observation lookahead trước khi gọi observe_sequence.
2026-10-11 — `soul/eval.py` bỏ snapshot các thuộc tính runtime không tồn tại trên Soul hiện tại; evaluator vẫn khôi phục những trường runtime thực sự có mặt. `soul/plan.py` dùng `Soul.act` để cập nhật belief online và clip CEM action khớp Pendulum [-1,1]; xử lý std CEM không chệch để elite=1 không sinh NaN.
2026-10-11 — thêm `wm_api/cost.py` và `scripts/measure_cost.py` để đo latency rollout và ghi provenance/độ ổn định vào JSONL.
2026-10-11 — `soul/config.py`, `soul/model.py`, `soul/imagine.py`: allow fully discrete action models and train imagined categorical actions with straight-through Gumbel-Softmax; enables MiniCraft 9-action WM training without a synthetic continuous action. `tests/test_wm_api.py` covers its training update.
2026-10-11 — `soul/obs.py`: add explicit feature-schema freezing so dev observations cannot silently assign slots absent from the train-fitted checkpoint.
2026-10-11 — Add Phase 0 MiniCraft contract/protocol draft and train-only collector, RSSM trainer, schema-frozen multi-horizon scorer with persistence and action-shuffle diagnostic; smoke run is documented as non-evidentiary.
2026-10-11 — `wm_api/cost.py`: calculate p95 using the nearest-rank percentile so low-repetition smoke measurements and formal cost records do not report a lower quantile by indexing error.
2026-10-11 — Add `scripts/phase0_measure_cost.py` to measure the 9-action MiniCraft WM adapter at H={1,5,20,100}, with runtime/source provenance; `ρ(h)` remains deferred until skill-step cost is measurable.
2026-10-11 — Prevent the Soul adapter's surprise consistency check from double-counting omitted encoder features in overflow provenance.
2026-10-11 — Add an explicit protocol-config SHA-256 field to Phase 0 scorer reports, matching the train and cost report provenance contract.
2026-10-11 — Embed Phase 0 train split, dataset, seed, protocol, and source provenance in fitted checkpoints; scorer now rejects checkpoints without valid train-only provenance.
2026-10-11 — Synchronize CUDA before and after Phase 0 adapter timings so wall-clock cost includes completed GPU work.
2026-10-11 — Refresh project status for the checkpoint provenance gate and synchronized CUDA cost measurements.
2026-10-11 — Complete and archive a non-evidentiary alpha run-through across collection, training, provenance-gated dev scoring, and cost measurement; dev seed 1002 is now marked seen.
2026-10-11 — Add `scripts/phase0_alpha_run.py` for a one-command smoke pipeline with tiny defaults, isolated work/ outputs, and a non-evidentiary manifest; defer PyTorch imports so CLI help stays light.
2026-10-11 — Run the one-command alpha pipeline end-to-end; dev seed 1003 is now recorded as seen for exploratory iteration.
2026-10-11 — Add a Phase 1 Candidate skill interface over the existing MiniCraft expert, with explicit task-goal expectation, empirical episode counts, safety-filtered smoke runner, and no automatic promotion thresholds.
2026-10-11 — Add a train-seed Candidate-versus-action-replay diagnostic; archive three one-seed-per-task traces as exploratory comparisons without promotion or generalization claims.
2026-10-11 — Add `scripts/phase1_skill_sweep.py` and archive paired Candidate-versus-replay runs on train seeds 200–209 for all three tasks; results remain exploratory, with no held-out or promotion claim.
2026-10-11 — Extend the Phase 1 sweep summary with proposal-only local timing and archive a timing-enriched manifest; document that failed replay is not a matched-performance compute baseline.
2026-10-11 — Add descriptive same-seed Candidate/replay success-pair counts to the multi-seed sweep manifest.
2026-10-11 — Store paired outcomes and proposal timing in each per-task manifest and hash child manifests from the sweep summary.
2026-10-11 — Add an alpha scope checklist with separate Phase 0 smoke and Phase 1 engineering status; add offline CLI/archive sanity command.
2026-10-11 — Add an observation-only mapped Candidate with online local-map memory/frontier exploration; archive train smoke 400–409 (10/10 each task) and a failed decision-tree distillation attempt.
2026-10-11 — Add hand-coded one-step outcome expectations to the mapped skill and record next-observation agreement in its exploratory traces.
2026-10-11 — Add a cheap skill expectation monitor that reports field/action deviations and invalidates the cached route without a world-model call.
# 2026-10-13 — Alpha protocol/provenance hardening

- `phase0_validate_protocol` now rejects duplicate YAML keys instead of
  accepting ambiguous configuration.
- `alpha_sanity` distinguishes executed exploratory smoke paths from the
  untouched Confirm split and uses explicit bounded runtime budgets.
- Full regression validation reached 104 passing tests; these checks do not
  establish model quality, promotion, or adaptive-compute evidence.

# 2026-12-03 — Optional value-bootstrap planner term

- `ModelConfig.plan_value_weight` (default `0.0`) adds
  `w * gamma * V(s')` from the existing value head to planner scoring.
  Default-off keeps the historical one-step planner byte-identical.
- Seeded paired Pendulum confirmation with a saved checkpoint: planner `w=0`
  mean -308.08 vs `w=1` mean -181.89 over 20 fresh seed-paired holdout
  episodes, paired mean +126.18, bootstrap 95% lower +70.97. An earlier
  30-seed exploratory run showed the same sign (+19.06, lower +13.63).
  Planner-only, frozen policy; details and limits in
  `docs/PLAN_VALUE_RESULTS.md`. No training or MiniCraft claim.
- `ModelConfig.plan_clip_actions` (default `True`) and `plan_rollout`
  (default `False`) wire the previously unused `plan_horizon`/`plan_elite`
  into the planner. Both are opt-in flags with validation and tests.
- Weight sweep on fresh tuning seeds `8300-8319` selected `w=2` (paired mean
  +52.28, lower +22.45). Two independent fresh holdout blocks confirmed:
  `9100-9119`: baseline -95.61, `w=2` -67.67, paired +27.93, lower +10.29;
  `9200-9219`: baseline -230.23, `w=2` -158.63, paired +71.60, lower +44.32.
- Clip ablation: `plan_clip_actions=True` helps the baseline planner (+21.55
  mean, lower +9.16) but hurts when combined with the value term (−11.36 mean,
  lower −27.40). Multi-step rollout (h=2,3) does not improve on this
  checkpoint. Full results in `docs/PLAN_VALUE_RESULTS.md`.
- Offline planner distillation on the frozen checkpoint. The planner labels
  3000 replay states (best of 12 candidates, `w=2`, clipped) and the policy mean
  is trained toward that label. Tuning `8600-8619` policy-only: base -249.32 vs
  distilled -83.90, paired +165.42, bootstrap lower +102.41, 20/20 wins. Fresh
  holdout `9400-9419`: base -220.60 vs -83.07, paired +137.54, lower +78.69,
  19/20 wins. The planner arms are not significant. Post-hoc: the distilled
  policy learns velocity damping (corr with velocity -0.75) but almost no
  position feedback; it still trails a hand PD controller. Details and limits
  in `docs/PLAN_VALUE_RESULTS.md`.
- `ModelConfig.plan_distill_weight` (default `0.0`) adds the masked policy-mean
  MSE loss; planner choices are stored per episode for training. Offline
  distillation is measured, training-time distillation is not.
- Evaluation helpers gained `use_applied` (`evaluate_planner`) and the demo
  gained `--plan`; both let an evaluation feed back the action the environment
  actually applied instead of the raw policy output.

# 2026-12-04 — Demo eval-only loads the saved brain

- `python -m soul.demo --eval-only` used to construct a fresh untrained
  `Soul` and evaluate random weights. It now loads `--checkpoint` (default
  `soul_ckpt.pt`) and exits with a clear message when the file is missing.
- Added a regression test that saves a checkpoint, reloads it through
  `build_soul`, and compares parameters.

# 2026-12-04 — Policy-gradient fine-tuning; negative distillation ablations

- Offline distillation recipe A stays: a larger budget (6000 states, 6
  refreshes, 24 candidates) did not beat A on tuning 8900-8919 (paired
  -8.89, lower -18.30, 8/20 wins).
- DAgger-style relabelling of A's own visited states made it worse (paired
  -15.63, lower -18.24, 0/20 wins). The planner is a weaker actor than A on
  this checkpoint, so more imitation has nothing to teach.
- scripts/experiment_policy_gradient.py: REINFORCE on the real demo reward,
  policy head only, frozen value head as baseline. Tuning 9300-9319:
  +4.06 (lower +2.74, 18/20). Fresh 9500-9519: +2.78 (lower +1.49, 18/20).
  The gain is small and the policy still has almost no position feedback
  (corr with position -0.04).
- scripts/experiment_plan_distill.py gained --compare-checkpoint,
  --init-checkpoint, --dagger-episodes/--dagger-seed-offset, and
  --policy-only; --train-seed makes PG training repeatable.

# 2026-12-04 — PG budget: 15 iterations confirmed; 5 vs 15 measured

- Seeded REINFORCE rerun (5 iterations) on tuning 6000-6019: +1.81 over A
  (lower +1.30, 20/20).
- 15 iterations on the same block: +5.88 (lower +3.92, 20/20). 15 beats 5 by
  +4.07 (lower +2.60, 20/20).
- 15 iterations confirmed on the fresh block 6100-6119: A -79.22, PG15
  -73.82, paired +5.40, lower +3.66, 20/20 wins. This is the best measured
  policy; it remains far from the hand PD controller.
- Added fast self-checks for 
ollout and 	rain in
  	ests/test_regressions.py (finite returns, policy parameters move).
- soul/plan.py check_filter now feeds the environment-applied action back
  into the recurrence, matching every other evaluator.

# 2026-12-04 — PG budget: 30 iterations beat 15 and confirm

- 30 PG iterations vs A on tuning 6200-6219: +13.16 (lower +9.43, 20/20);
  vs PG15: +6.66 (lower +4.65, 20/20).
- Confirmed on the fresh block 6300-6319: A -91.28, PG30 -78.52, paired
  +12.76, lower +8.31, 20/20 wins; PG30 also beats PG15 by +6.66 (lower
  +4.24) on that block.
- PG30 is the best measured policy. It is still far from the hand PD
  controller (-27.52 on 8600-8619).

# 2026-12-04 — PG budget: 60 iterations beat 30 and confirm

- 60 PG iterations vs A on tuning 6400-6419: +23.57 (lower +15.14, 19/20);
  vs PG30: +10.60 (lower +6.69, 19/20).
- Confirmed on the fresh block 6500-6519: A -40.84, PG60 -31.88, paired
  +8.96, lower +4.77, 19/20 wins; PG60 also beats PG30 by +3.77 (lower
  +1.82, 17/20) on that block.
- PG60 is the best measured policy. Diagnostic shows it finally learns a
  small positive position feedback (corr +0.080 vs -0.006 for PG30) while
  strengthening velocity damping. Still far from hand PD controller (-27.52).

# 2026-12-04 — PG budget: 90 iterations beat 60 and confirm

- 90 PG iterations vs A on tuning 6600-6619: +20.25 (lower +11.43, 20/20);
  vs PG60: +4.37 (lower +2.15, 17/20).
- Confirmed on the fresh block 6700-6719: A -108.11, PG90 -71.73, paired
  +36.39, lower +24.64, 20/20 wins; PG90 also beats PG60 by +8.06 (lower
  +5.26, 19/20) on that block.
- PG90 is the best measured policy. Diagnostic shows strongest position
  feedback yet (corr +0.148 vs +0.080 for PG60) while velocity damping
  strengthens. Partial correlation corr(a,x|v) is near zero (-0.054),
  meaning position and velocity signals are more disentangled. Still far
  from hand PD controller (-27.52).

# 2026-12-04 — PG budget: 120 iterations beat 90 and confirm

- 120 PG iterations vs A on tuning 6800-6819: +25.47 (lower +14.84, 19/20);
  vs PG90: +3.83 (lower +2.15, 19/20).
- Confirmed on the fresh block 6900-6919: A -105.65, PG120 -64.06, paired
  +41.59, lower +27.06, 18/20 wins; PG120 also beats PG90 by +6.33 (lower
  +4.06, 19/20) on that block.
- PG120 is the best measured policy. Diagnostic shows strongest position
  feedback (corr +0.208 vs +0.148 for PG90) and crucially **partial
  correlation corr(a,x|v) crosses zero to +0.013** — the position signal
  is now fully disentangled from velocity, meaning genuine position
  control has emerged. Still far from hand PD controller (-27.52).

# 2026-12-04 — PG budget: 150 iterations beat 120 and confirm; near hand PD

- 150 PG iterations vs A on tuning 7000-7019: +24.28 (lower +13.05, 19/20);
  vs PG120: +3.10 (lower +1.63, 20/20).
- Confirmed on the fresh block 7100-7119: A -51.20, PG150 -31.29, paired
  +19.91, lower +8.84, 19/20 wins; PG150 also beats PG120 by +2.10 (lower
  +0.99, 20/20) on that block.
- PG150 is the best measured policy, within ~4 points of hand PD controller
  (-27.52). Diagnostic shows strongest position feedback (corr +0.283) and
  partial correlation corr(a,x|v) clearly positive (+0.113).
- Diminishing returns: each 30-iteration step yields less gain
  (120→150: +1.63 lower tuning, +0.99 lower holdout).

# 2026-12-04 — PG budget: 180 iterations beat 150 and confirm

- 180 PG iterations vs A on tuning 7200-7219: +36.21 (lower +22.56, 20/20);
  vs PG150: +3.14 (lower +2.31, 20/20).
- Confirmed on the fresh block 7300-7319: A -83.12, PG180 -44.17, paired
  +38.95, lower +22.32, 20/20 wins; PG180 also beats PG150 by +3.70 (lower
  +2.42, 20/20) on that block.
- PG180 is the best measured policy. Diagnostic shows strongest position
  feedback (corr +0.312 vs +0.283 for PG150) and partial correlation
  corr(a,x|v) clearly positive (+0.132). Position and velocity signals are
  well disentangled.
- Diminishing returns continue (150→180: +2.31 lower tuning, +2.42 lower
  holdout). Pre-registered follow-up: 180 vs 210 on block 7400-7419.

# 2026-12-05 � Diagnostic consistency + PG regression tests

- `soul/plan.py` `check_filter` now feeds the environment-applied (clipped)
  action back via `applied_action`, matching the evaluators. This is a
  diagnostic-only fix; it does not change any measured policy result.
- Added PG rollout/train regression tests (one row per step, finite returns,
  policy parameters actually move). Targeted run: 2 passed.

# 2026-12-05 � PG budget: 210 iterations win, confirm, then the ladder ends

- 210 PG iterations vs A on tuning 7400-7419: +46.45 (lower +30.51, 20/20);
  vs PG180: +2.51 (lower +1.73, 20/20).
- Confirmed on the fresh block 7500-7519: A -70.48, PG210 -35.25, paired
  +35.24, lower +23.89, 20/20 wins; PG210 also beats PG180 by +2.07 (lower
  +1.54, 20/20) on that block. PG210 is the best measured policy.
- Diagnostic 9700-9709: PG180 -54.10 / corr(a,x) +0.310 / partial +0.124;
  PG210 -50.79 / +0.323 / +0.120. The gain is small and position feedback is
  at a plateau, so the pre-registered "more iterations" ladder ends here.
- Added scripts/diagnose_policy_feedback.py (deterministic rollout; raw and
  applied-action correlations; reproduces the PG180 diagnostic).

# 2026-12-05 � Corrected-feedback clip ablation settles the clip question

- Ran all planner variants on checkpoint plan_value_seed1.pt, seeds 9600-9619,
  with applied-action feedback on every arm.
- w0_clip vs w0_noclip: +23.86 (lower +12.08) � clip helps the baseline.
- w2_clip vs w2_noclip: +15.36 (lower -3.22, 13/20) � positive point estimate
  but not significant. The old "clip hurts with the value term" claim was a
  raw-action-feedback artifact and is withdrawn.
- Value term remains positive: w2_noclip +38.66 (lower +18.74) and w2_clip
  +54.02 (lower +25.54) vs the baseline.
- Rollout h=2,3 still gives no reliable gain.

# 2026-12-05 - Train-time value term wins; constant action offset is the real defect

- Ran the two-arm train-time A/B on the Codespace (train seed 2, 100 episodes,
  `scripts/experiment_plan_value_training`). Training with `plan_value_weight=2`
  beats `0` on tuning seeds 9800-9819: planner `w=0` -84.35 -> -46.37, paired
  +37.99, lower +25.72, 20/20 wins; planner-free -35.76 -> -23.42, paired +12.34,
  lower +4.45, 19/20. Training return last-20 -110.42 -> -71.98.
- Confirmed on the fresh block 9820-9839: planner -88.07 -> -57.40, paired
  +30.67, lower +19.53, 20/20; planner-free -40.17 -> -30.79, +9.38, lower
  +4.58, 19/20; combined base `w=0` -> variant `w=2` +41.79, lower +25.90.
- Added scripts/analyze_policy_gains.py (rolls a checkpoint, fits `a ~ 1+x+v`,
  simulates the fitted controller, LQR and velocity-only). On 9700-9709 the
  w=2 checkpoint acts near LQR (+0.13 -0.656x -0.704v, return -35.84) while
  PG210 keeps a -0.32 offset (-50.59). The pendulum reward makes velocity
  damping near-optimal, so "weak position feedback" is not the main defect.
- Added scripts/eval_bias_correction.py. Subtracting the calibrated mean raw
  action improves PG210 by +5.39 (lower +1.13) on 7810-7829 and +5.98
  (lower +2.55, 16/20) on the confirmatory block 7830-7849. The offset is real,
  and training with `w=2` already fixes it.
- Added scripts/diagnose_distill_targets.py; recipe A's teacher targets drift
  from +2.70 to -0.47 because candidates are sampled around the training policy,
  which is how the offset enters the distilled checkpoint.
- Pre-registered a second train seed (3) for the value term: gate 9840-9859,
  confirm 9860-9879. Default `plan_value_weight` stays 0.0 until it passes.

- Replicated the train-time value A/B on train seed 3 (same protocol).
  Tuning 9840-9859: planner w=0 -44.25 -> -34.74, paired +9.51, lower +6.11,
  20/20; planner-free +4.94, lower +3.28, 20/20. Confirm 9860-9879: planner
  -87.17 -> -69.01, +18.16, lower +12.19, 20/20; planner-free +9.68, lower
  +4.86, 20/20; combined +27.59, lower +18.08. The seed-3 w=2 checkpoint acts
  near LQR (fitted controller -36.17 vs LQR -36.55 on 9700-9709).
  plan_value_weight=2.0 is measured-better on two seeds; the library default
  stays 0.0 for backward compatibility.

- Added scripts/compare_checkpoints.py (paired policy-only rollouts of saved
  checkpoints) and pre-registered block 9880-9899. PG210 -23.28; train seed 2
  w=2 -17.19 (+6.09, lower +1.58, 16/20); train seed 3 w=2 -14.92 (+8.36,
  lower +5.77, 19/20). Both lower bounds positive: the train-time w=2
  checkpoints beat PG210 on a paired fresh block, not just cross-block.

- Ran training-time weight sweep seed 4 (w=1 vs w=2, eval 9900-9919). On
  planner-free policy, w=2 vs w=1 is +5.74 (lower -9.68, 5/20; inconclusive),
  but w=2 beats w=1 with the planner on (+34.67, lower +14.75 under w=0; +24.47,
  lower +16.74 at own w) and improves train last-20 (-102.04 -> -83.50 ->
  -67.06). w=2 also beats w=0 on this third seed (+27.72, lower +16.20 under
  w=0; +29.71, lower +17.26 combined), while w=1 does not beat w=0 (-6.96).

- Ran weight sweep seed 5 (w=2 vs w=4, eval 9920-9939). w=4 loses to w=2 on
  planner-free (-4.05, lower -8.48), planner w=0 (-10.94, lower -21.46) and
  own-weight (-10.01, lower -19.52). w=2 also beats w=0 on this fourth seed
  (planner +44.16, lower +19.29; policy +10.13, lower +3.02). Weight sweep
  closed: w=2 is the training-time choice.

- Added docs/SOUL_ROADMAP.md: triage of the external audit, with the measured
  clamp-gradient probe (hard clamp keeps correct sign; tanh flips sign near
  saturation; straight-through overstates), the already-rejected multi-step
  start, the non-firing boundary leak, and the dead-config checkpoint caveat.
  Registered the next A/B: model.min_policy_std 0.15 vs 0.6 on train seed 6,
  eval block 9940-9959, confirm seed 7 on 9960-9979. Default stays 0.6.

- Ran the pre-registered policy std floor A/B (seed 6, eval 9940-9959):
  base min_policy_std=0.6 vs variant 0.15. Policy-only deterministic eval
  improved (+10.17, lower +2.04, 16/20), but train last-20 regressed
  (-72.57 -> -90.80) and closed-loop planner w=0 regressed (-8.48, lower
  -15.60, 7/20). Gate required no train regression, so the arm is rejected;
  default stays 0.6 and no confirm block was opened. JSON:
  results/actor_minstd015_seed6.json.

- 2026-12-06 - Added opt-in discrete behaviour cloning (`model.bc_weight`,
  default `0.0`) and `scripts/experiment_minicraft_control.py`: collect
  privileged `T_wood` expert trajectories (stop at first success, no padding),
  fit the RSSM + policy, then let the deterministic policy drive MiniCraft.
  Pre-registered gate on fresh dev seeds 1200-1219. Result: success
  0.00 -> 0.30 (paired +0.30, bootstrap lower +0.10, 6/20 wins), so the
  primary gate passes; reward regressed 0.175 -> -0.995 (lower -2.07) because
  failures usually die. All brain successes are 6-7 tick harvests of a tree
  already visible at spawn, not navigation. Default stays `bc_weight=0.0`;
  no default policy behaviour changed. JSON:
  results/minicraft_brain_control.json.
- 2026-12-06 - MiniCraft control replication failed on a fresh block
  (1220-1239): success 0.05 -> 0.15, paired +0.10, bootstrap lower 0.00
  (not > 0), 2/20 wins; reward -1.425 (lower -2.175). The first block's
  PASS (6/20 vs 0/20) is therefore not robust. Also found a seed-wiring bug:
  `Soul.__init__` re-seeds torch with `cfg.train.seed`, so the CLI `--seed 1`
  did not change the model; `build_cfg(seed=...)` now wires it and a test
  covers different initial weights. A corrected seed-1 run on 1240-1259 is
  exploratory only. No default change; `bc_weight` stays 0.0.
- 2026-12-06 - Corrected seed-1 MiniCraft run (block 1240-1259) also FAILED:
  success 0.05 -> 0.25 (paired +0.20, bootstrap lower 0.00, 5/20),
  reward -1.095 (lower -1.69), wood +0.15 (lower -0.90). Across three fresh
  blocks the brain's success is 6/20, 2/20, 5/20 vs random 0/20, 1/20, 1/20:
  a weak easy-spawn gain, not a MiniCraft controller. Recorded honestly; no
  default change. Next pre-registered step is DAgger on the on-policy states
  (eval 1260-1279, paired against the BC-only arm).
- 2026-12-06 - MiniCraft DAgger (pre-registered, block 1260-1279) FAILED and
  hurt the cloned policy: success 0.00 -> 0.05 (lower 0.00) vs BC-only 0.20
  (lower +0.05) on the same seeds; paired DAgger-vs-BC success -0.15 (lower
  -0.35), reward -0.56, wood -0.75. Rollout labels were 8.5% `use` vs 76% in
  demos, so the policy learned to wander. Two diagnostics: (a) a tree is in
  the 7x7 patch in 99.2% of visited states, so visibility is not the
  bottleneck; (b) a direct patch->action MLP with broad data gets 3/20 on
  fresh 1280-1299 (71% expert-state accuracy but 35% off-distribution). The
  imitation ceiling is real; Soul's encoder is not the first suspect. Decision:
  close the MiniCraft imitation line, keep bc_weight=0.0, require a new
  pre-registration (RL/exploration or map memory) for further MiniCraft work.
  JSONs: results/minicraft_dagger_seed0.json, minicraft_bc5000_seed0.json,
  minicraft_information.json, minicraft_supervised_ceiling.json.
- 2026-12-06 - Two-hot reward/value heads (pre-registered, item F) FAILED on
  seed 2: training regressed (-68 -> -288), eval planner w=0 regressed (-62 ->
  -343, paired -281, lower -362). Value loss 4x higher (82 vs 20). The
  categorical head is harder to optimize at this model scale / data volume.
  Decision: keep two_hot_bins=0 default. JSON: results/two_hot_seed2.json.
- 2026-12-14 - Correction to item F: the seed-2 result above cannot be
  reproduced from this tree. No symlog/two-hot head was ever committed
  (`git log -S two_hot -- soul` is empty), so `scripts/experiment_two_hot.py`
  compared two bit-identical arms; the recorded losses differ in `kl`/`policy`,
  which a heads-only change cannot cause. The decision (keep scalar heads)
  stands, but this JSON is not evidence for it.
- 2026-12-14 - Two-hot heads implemented and pre-registered for a retry (item
  F). `ModelConfig.two_hot_bins` (default 0) now switches `RewardHead` and
  `ValueHead` to categorical heads over N symlog bins (limit +/-20), trained
  with two-hot cross-entropy; `forward` keeps the decoded-scalar contract, so
  planner/imagination are unchanged. Mechanics are tested (encode, decode,
  learning a scalar, one trainer update, config round-trip). Retry protocol in
  `docs/SOUL_ROADMAP.md`: both train seeds 2 and 3, fresh eval block
  11400-11419, smoke 1094-1095, same paired bootstrap gate. Default stays 0
  until both seeds pass.
- 2026-12-15 - Two-hot retry (item F) FAILED on both train seeds with real
  categorical heads. Primary eval planner-w=0 paired lower 95: -4.51 (seed 2),
  -5.59 (seed 3); train last-20 regressed (-59.95 -> -61.19, -69.78 -> -81.00).
  Reward-head R2 was high for both arms (~98-99%), so the head does learn; the
  policy simply does not benefit. Decision per pre-registration: keep
  `two_hot_bins=0`, close item F, eval block 11400-11419 consumed. JSONs:
  `results/two_hot_retry_seed2.json`, `results/two_hot_retry_seed3.json`.
- 2026-12-08 - Pre-register goal-conditioned reward/continue heads (item G,
  roadmap). Code adds `ModelConfig.goal_conditioned_heads` (default False) and
  passes the goal to `RewardHead`/`ContinueHead` in the trainer, imagination
  and planner only when enabled. Locked protocol: paired shared-weights training
  on seeds 2 and 3, eval block 11200-11219, primary paired eval return
  (planner w=0) bootstrap lower > 0 plus no train regression; adopt only if both
  seeds pass. Script: scripts/experiment_goal_conditioned.py. Default unchanged
  pending the measured result.
- 2026-12-08 - Goal-conditioned reward/continue heads (item G) FAILED on both
  seeds. Seed 2: train -41.72 -> -40.98 (guard pass) but eval planner w=0
  -54.01 -> -55.65 (paired -1.64, lower -3.50) and deterministic -3.94 (lower
  -6.64). Seed 3: train regressed -58.42 -> -63.09 (-4.67), eval planner
  -61.16 -> -66.07 (paired -4.91, lower -8.30), deterministic -2.49 (lower
  -4.03). Decision: keep goal_conditioned_heads=False; the opt-in feature and
  its tests stay, no default changed. JSONs: results/goal_conditioned_seed2.json,
  results/goal_conditioned_seed3.json.
- 2026-12-09 - Train-time plan value term is now the default:
  `ModelConfig.plan_value_weight` 0.0 -> 2.0. Measured on four training seeds
  (2-5) with paired, pre-registered fresh blocks: planner-w0 gains
  +37.99/+9.51/+27.72/+44.16 with positive 95% lower bounds, and train last-20
  return did not regress. Saved checkpoints keep their stored value;
  experiment scripts still set the weight explicitly. Test updated.
- 2026-12-16 - Spatial MiniCraft encoder / obs_grid (item H, seed 0) FAILED on
  eval block 1520-1539. Base brain vs random success lower 95 -0.15 (reward
  -1.57); variant `--patch-conv --obs-grid --policy-obs` success lower 95 -0.15
  (reward -2.24), variant-base paired lower 95 0.0/0.0/0.0 (success/reward/target).
  Decision: close this variant, keep defaults, do not rerun 1520-1539. JSONs:
  `results/item_h_base_seed0_1520.json`, `results/item_h_var_seed0_1520.json`.
