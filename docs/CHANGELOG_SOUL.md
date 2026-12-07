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

# 2026-12-06 - Two silent gradient bugs fixed in the learning core

- `soul/trainer.py`: the second KL-balancing branch computed
  `KL(sg(prior) || post)` while the surrounding comment and design notes
  specified `KL(post || sg(prior))`. `_kl_normal(mu_p, lv_p, mu_q, lv_q)`
  returns `KL(q || p)`, so the arguments were reversed and the entropy term
  flipped sign; when `kl_post_weight` is raised this would pull the posterior
  variance the wrong way. Dormant at the default `kl_post_weight=0.0`, so the
  fix is zero-cost there and correct once the weight is enabled. A shared
  `_kl_balancing` helper now computes both branches; covered by
  `test_kl_balancing_post_branch_matches_documented_formula` and
  `test_kl_balancing_stop_grad_directions` in `tests/test_regressions_g31.py`.
- `soul/imagine.py`: the lambda-return recursion bootstrapped the truncation
  boundary with `v_next = 0` instead of `V(s_H)`. At the last imagined step the
  term `(1-lam)*V(s_H) + lam*0` was therefore scaled by `(1-lam)`, so the critic
  barely bootstrapped and its target collapsed toward the in-horizon reward
  only. Initialising `v_next = v_h` (already detached) makes the last step
  return exactly `V(s_H)`, matching the documented DreamerV3 lambda-return.
  `imagine_actor_critic` also returns `value_targets` now for regression
  testing; covered by `LambdaReturnBootstrapTests` in `tests/test_regressions.py`
  (fails on the previous revision).
- Full suite after both fixes: 436 passed, 75 subtests passed.

# 2026-12-06 - Import silently merged done-delimited episodes

- `soul/dataset.py`: `_group` claimed to start a new episode on "episode id
  change OR a done row" but only split on the `ep` column. Files without an
  `ep` column (and `.npz` without an `ep` array, which defaults to all zeros)
  were merged into a single episode, so replay sampled windows across episode
  boundaries as if the two segments were continuous, and `observe_sequence`
  never saw the boundary-invalid mask it expects. `_group` now also starts a
  new episode after a `done` row; covered by
  `test_read_csv_splits_episodes_on_done_without_ep_column` in
  `tests/test_regressions.py` (fails on the previous revision).
- Full suite: 437 passed, 75 subtests passed.
