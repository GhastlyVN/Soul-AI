# Soul-AI roadmap after the external audit

## Pre-registered: direct observation path into the policy head (`policy_obs`)

The MiniCraft line is closed for the current learner + 7x7 observer, except for
a change to the objective or the observation contract with fresh
pre-registration. This is that allowed variant: the policy's input contract
changes, the objective does not.

Diagnostics on train-range seeds only (no eval block consumed): on the same
T_tools demos and labels, a fresh MLP on the encoder latent `z` reaches 0/10
seen-seed rollouts while `z + raw observation` reaches 6/10 (raw alone 1/10;
Soul BC policy 0/10 with craft-7 recall 0.0). The bottleneck is the policy
input, not the information in the observation.

- Change (opt-in, default off): `model.policy_obs` / `--policy-obs`
  concatenates the encoded observation vector (values+mask+text) into
  `PolicyHead`'s input; imagined/planner steps pass `obs=None` (zeros).
- Arms: A control (default BC), B `--policy-obs`. Same task T_tools, 240
  train seeds 0-239, 3000 updates, 64/16, seed 0, `bc_chunk=1`,
  `--policy-lr 1e-3`.
- Eval block: **`1500-1519` (fresh)**. Smoke: **`1092-1093`**, plumbing only,
  not scored as an arm.
- Primary gate: brain vs seeded random success, paired bootstrap lower 95
  `> 0` (`rng=np.random.default_rng(7)`, 2000 draws, sorted lower index 49).
  Secondary: mean episode reward and target item, same lower `> 0`.
- Fixed reading: B passes primary and train reward does not regress -> keep
  opt-in and pre-register a confirm block before any default change. B fails
  -> close the variant and record it; no further runs on this block.
- Limits: single train seed, one block. Diagnostic evidence above is
  train-range only.

---

## Result: policy_obs (block 1500-1519) → CLOSED

**Arms run on Codespace (train seed 0, 240 seeds, 3000 updates, 64/16):**

| Arm | Success (brain vs random) | Reward | Target (wood) | Verdict |
|-----|---------------------------|--------|---------------|---------|
| A control (BC) | 0.05 vs 0.0, lower 95 = -0.15 | -0.44 vs -0.30, lower 95 = -0.74 | 1.0 vs 10.35, lower 95 = 0.35 | FAIL |
| B `--policy-obs` | 0.05 vs 0.0, lower 95 = -0.15 | -0.44 vs -1.66, lower 95 = -1.89 | 1.0 vs 0.0, lower 95 = -1.45 | FAIL |

**Primary gate (success lower 95 > 0): NOT MET** for either arm.
**Secondary (reward/target lower 95 > 0): NOT MET** for Arm B (worse on both).

**Reading (pre-registered):** The direct observation path does not fix the MiniCraft control failure. The bottleneck remains the **objective** (behaviour cloning fits labels but does not produce control), not the policy input. Arm B regresses reward and target collection.

**Action:** Close the `policy_obs` variant. No confirm block. Block `1500-1519` consumed; do not rerun.

---

Status: working document. Every item here is either **measured**, **already
measured and rejected**, or **not yet measured**; nothing is claimed as a win
until it passes the gate below. This file exists so the audit's 20 suggestions
do not turn into a wish list.

Protocol (unchanged from `docs/PLAN_VALUE_RESULTS.md`):

1. Pre-register a fresh evaluation block that has never been scored.
2. Train an A/B pair from the same seed with only the treatment differing.
3. Adopt only when the training reward does not materially regress **and**
   the paired holdout bootstrap 95% lower bound is strictly `> 0`
   (`rng=np.random.default_rng(7)`, 2000 resamples, sorted lower index `49`).
4. Then confirm on a second, fully fresh block before flipping any default.

---

## Triage of the audit table

| # | Audit claim | Verdict | Evidence / decision |
|---|---|---|---|
| A | Imagination clamp kills the actor gradient | **Real but fix is unsafe as proposed** | Measured below. Hard clamp keeps the **correct sign**; `tanh` flips sign near saturation; straight-through overstates ~5x. Do not swap blindly. |
| B | Policy std floor `0.6` is too high | **Tested: rejected** | Lowering to `0.15` improved the deterministic policy (+10.17, lower +2.04) but **regressed training reward** (-72.57 → -90.80) and closed-loop planner control (-8.48, lower -15.60). Gate required no train regression → not adopted; default stays `0.6`. |
| C | Imagine only from the last step | **Already measured worse** | `trainer.py` records that random/multi-step starts raised imagined reward std `3.28 -> 8.77` and collapsed the policy to a constant. Not retried. |
| D | Latent leaks across episode boundaries | **Does not fire with the current sampler** | `memory.py` cuts windows inside one episode (`start` in `[0, L-seq-1]`), so `valid=0` can only occur at a terminal row at the end of a window; the carried `z` is then unused. Revisit if sampling ever crosses boundaries. |
| E | `plan_iters`, `normalize_advantage`, `warmup_updates` are dead | **True, but removal is a breaking change** | No read sites outside `config.py`. Rx: `Config.from_dict` passes saved keys as constructor kwargs, so deleting fields makes old checkpoints fail to load. Keep them, label reserved, remove only with a config-version migration. (A real CEM exists in `soul/plan.py` for diagnostics, not in `Soul.act`.) |
| F | Reward/value use MSE instead of symlog + two-hot | **Real, deferred** | Changes head output shape and checkpoint format, needs full retrain. Own pre-registered track. |
| G | Reward/continue are not goal-conditioned | **Real, deferred** | Checkpoint format + retrain, same reason as F. |
| H | Grid observation is flattened into 256 slots | **Real for MiniCraft, deferred** | Needs a spatial encoder and its own benchmark; not a Pendulum change. |
| I | The brain never controls MiniCraft | **Measured, capped by the learner** | `T_wood` imitation 15-30% over four blocks; `T_tools`/`T_iron` 0/20 (does not even fit the longer demos: BC 2.15→1.03). Imagined actor: no effect at `w_policy=1`, destructive at 1000. Real-env REINFORCE (4000 sampled episodes): 0/20 and more wood broken, no craft (below). |
| J | Memory/skills are heuristic and not trained | Deferred | Needs an architecture decision before code. |
| K | No exploration / calibrated OOD | Deferred | Needs a calibrated `surprise` first. |
| L | Single checkpoint / single environment | Acknowledged | Multi-seed holdout blocks already used; multi-env is Tier 3. |
| M | Gaussian latent variance inflation | **Measured: categorical latent rejected** | `kl_post_weight=0`, `latent_std_max=1.5` are measured settings. Categorical latent failed both gate horizons on seeds 2 and 3 (below). |

---

## Measured: the clamp-gradient claim (audit item A)

Probe: real `PolicyHead`, fixed `logstd = log(0.6)`, toy loss `(a - (-0.5))^2`,
4000 noise draws per mean. Correct gradient sign is **negative** for
`mean < -0.5` and **positive** for `mean > -0.5`.

| mean | frac `|u|>1` | dL/dmean clamp | tanh | straight-through |
|---:|---:|---:|---:|---:|
| -1.5 | 0.793 | -0.0660 | -0.0931 | -0.8550 |
| -1.0 | 0.500 | -0.0218 | **+0.0064** | -0.5066 |
| -0.5 | 0.202 | +0.3331 | +0.3413 | +0.1363 |
|  0.0 | 0.099 | +0.8906 | +0.7817 | +1.0014 |
| +0.5 | 0.213 | +1.2775 | +1.0253 | +1.8783 |
| +1.0 | 0.497 | +1.0347 | +0.9195 | +2.5311 |
| +1.5 | 0.799 | +0.4655 | +0.6153 | +2.8723 |

What this means:

- Clamp is **not** "gradient = 0 everywhere outside the range": the unclipped
  tail still carries a correctly signed (if diluted) gradient.
- `tanh` squash gets the sign wrong at `mean = -1.0`; it is not a drop-in fix.
- Straight-through restores magnitude but overstates it ~5x and can push a
  saturated mean further out. Not safe.
- Conclusion: item A is a real limitation near saturation, but it needs a
  targeted experiment (e.g. bound/parameterise the mean inside `[-1, 1]`),
  not a one-line swap. Left open, no default change.

---

## Pre-registered: policy std floor (item B)

Implementation: `model.min_policy_std` (default `0.6`) is threaded through
`PolicyHead.sample`, `log_prob`, `entropy`, and the imagined actor rollout.
Default behaviour is unchanged.

Tuning run (registered before launch):

- Script: `scripts/experiment_plan_value_training.py`
- Train seed `6`, 100 episodes, both arms `plan_value_weight=0`,
  `plan_samples=96`.
- Base arm: `min_policy_std=0.6`. Variant arm: `min_policy_std=0.15`.
- Eval block `9940-9959` (fresh, never scored).
- Gate: `planner free policy (base -> variant)` paired mean diff `> 0` and
  bootstrap lower `> 0`; `variant_train_last20_mean` no worse than
  `base_train_last20_mean - 1.0`.
- Confirm only if tuning passes: train seed `7`, eval block `9960-9979`,
  same gate.
- If it fails: record it, keep the default `0.6`, close the floor question.

### Result (seed 6, `9940-9959`): rejected

| measure | base `0.6` | variant `0.15` | paired diff | lower 95 | wins |
|---|---:|---:|---:|---:|---:|
| train last-20 | -72.57 | -90.80 | **-18.23** | — | — |
| policy-only (deterministic) | -80.14 | -69.97 | +10.17 | +2.04 | 16/20 |
| planner `w=0` (stochastic) | -85.91 | -94.39 | -8.48 | -15.60 | 7/20 |

The deterministic policy improved, but the closed-loop control and the
training reward got worse. The pre-registered gate required the training reward
not to regress, so the arm is **not adopted**. Default remains `0.6`. The
policy-only gain is recorded as a lead, not a win: it would need a separate
pre-registration (e.g. a milder floor) before another run. No confirm block was
opened.

---

## Pre-registered: MiniCraft brain control (item I)

First closed-loop test of the learned brain on the real MiniCraft task. This
is imitation of a privileged expert by a local observer, not autonomous RL.

- Script: `scripts/experiment_minicraft_control.py`
- Task: `T_wood` (success = 5 wood).
- Training data: privileged `MiniCraftExpert("T_wood")` on train seeds
  `0-399`, stopped at the first success with **no post-success padding**.
  Episodes shorter than `seq_len + 1 = 7` are skipped.
- Model: `hidden=64`, `latent=16`, `action=discrete=9`, `seq_len=6`,
  `batch=16`, `updates=3000`, `bc_weight=1.0`, `w_policy=w_value=0`,
  `warmup_updates=0`. The only policy signal is behaviour cloning.
- Control: deterministic policy argmax (no planner rollout).
- Eval block: **`1200-1219` (fresh)**. All arms stop at the first success.
- Reference: the privileged expert is a ceiling, not a gate.
- Primary gate: brain vs seeded random `T_wood` success paired mean diff `> 0`
  and bootstrap lower `> 0` (`rng=7`, 2000 draws, sorted lower index 49).
- Secondary: mean episode reward, same rule; if the primary ties but the
  secondary passes, report `PARTIAL`, not `PASS`.
- Seeds `1100-1105` were used only for a local smoke test of the plumbing and
  must not be used in the formal result.

Implementation note: `model.bc_weight` (default `0.0`) adds a discrete
cross-entropy loss on the recorded actions. The target is shifted by one step
(`h_seq[:, :-1]` vs `actions[:, 1:]`) because `Episode` stores
`(o_{t+1}, a_t)` at index `t`. Continuous BC is deliberately not implemented.

### Result (train seeds 0-399, eval `1200-1219`): PASS, narrow

| measure | random | brain | paired diff | lower 95 | wins |
|---|---:|---:|---:|---:|---:|
| `T_wood` success | 0.00 | **0.30** | **+0.30** | **+0.10** | 6/20 |
| mean reward | +0.175 | -0.995 | -1.17 | -2.07 | 7/20 |
| wood | 0.60 | 1.50 | +0.90 | -0.05 | 6/20 |

Collection: 400 expert episodes, 175 usable (`len >= 7`), 3000 BC+WM
updates, final BC loss 0.30. The privileged expert reaches 20/20 (ceiling).

The pre-registered primary gate passes. **Do not** read this as general
MiniCraft control:

- All six brain successes happen in 6-7 ticks: the policy harvests a tree that
  is already visible at spawn and stops. It has no navigation or exploration.
- On the other 14 seeds it usually dies (reward around `-2.1`), so the reward
  secondary is **negative**. Random walks longer and occasionally collects
  milestones.
- Single training seed; imitation of a privileged full-map expert by a local
  7x7 observer; dev block `1200-1219` is now seen.

Decision: keep `bc_weight=0.0` as the library default. The opt-in path and
the measurement are kept; no default policy behaviour changed. A survival or
exploration follow-up needs its own pre-registration.

Post-hoc mechanism check (seen seeds `1200-1219`, no new claim): a local
retrain of the same protocol (`seed=0`) produced 4/20 instead of 6/20, and the
policy's action stream is one directional move followed by ~99% `use`. A
constant-`use` baseline gets 1/20. So the gain is not a spatial navigator: it
succeeds when the first move happens to put a tree in front, and otherwise
spams a no-op interaction. This is consistent with the reward regression and
with the local 7x7 view not containing the target on harder spawns.

### Replication (pre-registered before launch)

- Same script and hyperparameters, training seed `1`, fresh eval block
  `1220-1239`. Same primary gate (success, brain vs random, lower `> 0`).
- This is a reproducibility check of the single-seed result, not a new method
  and not a confirm block for a default change. Record it either way.

### Result: FAIL, plus a seed-wiring bug

| measure | random | brain | paired diff | lower 95 | wins |
|---|---:|---:|---:|---:|---:|
| `T_wood` success | 0.05 | 0.15 | +0.10 | 0.00 | 2/20 |
| mean reward | +0.295 | -1.13 | -1.425 | -2.175 | 5/20 |
| wood | 0.70 | 0.75 | +0.05 | -0.55 | 2/20 |

The primary gate **fails** (lower is exactly `0.00`, not strictly positive).

Important: this run did **not** use training seed 1. `Soul.__init__` re-seeds
torch with `cfg.train.seed` (default `0`), so the CLI `--seed 1` never reached
model initialisation; the training log is byte-for-byte the seed-0 run. The
run is therefore a **same-model fresh-eval-block check**, not a training-seed
replication, and it already shows the first block's PASS is not robust.
`build_cfg(seed=...)` now wires the seed into `cfg.train.seed`; a regression
test checks that different seeds produce different initial weights.

### Corrected seed-1 run (exploratory, not a gate)

Before launch: fresh eval block `1240-1259`, `--seed 1`, everything else
unchanged. This only measures model/block variance. It **cannot** rescue the
failed replication above; the decision (no default change, no general-control
claim) is already fixed. Record it descriptively.

Result (seed 1, block `1240-1259`): FAIL again.

| measure | random | brain | paired diff | lower 95 | wins |
|---|---:|---:|---:|---:|---:|
| `T_wood` success | 0.05 | 0.25 | +0.20 | 0.00 | 5/20 |
| mean reward | +0.065 | -1.03 | -1.095 | -1.69 | 5/20 |
| wood | 1.10 | 1.25 | +0.15 | -0.90 | 5/20 |

BC loss moved (2.049 -> 0.394 vs 2.061 -> 0.398 for seed 0), so the seed fix
really changed initialisation. The lower bound is still exactly `0.00`: the
success gain survives as a point estimate but is not statistically positive on
a fresh block. Three blocks now: 6/20, 2/20, 5/20 brain wins against a random
baseline that gets 0, 1, 1. Treat the policy as **weakly better than random on
easy spawns, not as a MiniCraft controller**.

### Next: DAgger on the on-policy state distribution (pre-registered)

The measured defect is covariate shift, not capacity: demonstrations contain
only states within ~1 step of a tree, so at eval the policy lands in unseen
states and collapses to the majority action `use` (76% of expert actions are
`use`). DAgger labels the states the policy actually visits with the privileged
expert, which directly supplies "move" targets in no-tree-adjacent states.

Protocol (register before launch):

- Expert data unchanged: train seeds `0-399`, stop at first success, no
  padding, 175 usable episodes.
- DAgger rounds: `2`. Each round rolls the current deterministic policy on
  train seeds `400 + 150*(round-1)` to `+149`, capped at `120` ticks per
  episode, stops at first success, and labels every visited state with
  `MiniCraftExpert("T_wood")` (safety-filtered). Rows keep the replay
  convention: `rows[t].obs` is `O_{t+1}` and `rows[t].action` is the expert
  action at `O_t`, so the trainer's one-step shift pairs `h(O_{t+1})` with
  the expert action at `O_{t+1}`.
- Training: 2000 updates on expert data, then after each round 1500 updates
  on the accumulated replay. Everything else identical to the BC-only run
  (`seed=0`, `hidden=64`, `latent=16`, `seq_len=6`, `bc_weight=1.0`,
  `w_policy=w_value=0`).
- Eval block: **`1260-1279` (fresh)**. The BC-only arm is re-run on the same
  block with the same seed and the same total update budget (5000) so the
  DAgger-vs-BC comparison is paired per seed and does not confound data with
  compute.
- Primary gate: DAgger brain vs seeded random `T_wood` success paired lower
  `> 0` (same bootstrap recipe).
- Key secondary (the actual question): DAgger brain vs BC-only brain on the
  same seeds, success paired lower `> 0`. If the primary passes but this does
  not, DAgger added nothing over the BC baseline and the report says so.
- Honest limits: single training seed, two rounds, no exploration reward, no
  map memory. A pass is evidence about this benchmark, not general control.

### Result: DAgger FAILED and hurt the cloned policy

Training: 2000 updates on 175 expert episodes, then 2 rounds of 150 policy
rollouts on train seeds 400-699 (~12.5k labelled transitions each), 1500
updates after each round.

| block `1260-1279` | random | BC-only (5000 upd) | DAgger |
|---|---:|---:|---:|
| `T_wood` success | 0.00 | **0.20** | 0.05 |
| mean reward | -0.44 | -0.91 | -1.47 |
| wood | 0.70 | 1.00 | 0.25 |
| success lower vs random | - | **+0.05** | 0.00 |

Paired DAgger vs BC-only on the same 20 seeds: success `-0.15` (lower `-0.35`,
1/20), reward `-0.56` (lower `-1.215`), wood `-0.75` (lower `-1.75`). The key
secondary pre-registered as "does DAgger add anything" answers **no, it
subtracts**. The cause is visible in the label counts: the rollouts wander, so
the expert labels are 25,395 transitions of which only 2,171 (8.5%) are `use`,
versus 76% `use` in the demonstrations. The policy learns to walk and stops
harvesting. No default change.

### Diagnostic: the 7x7 view contains the tree almost always

`scripts/diagnose_minicraft_information.py` labels expert and random-walk
states with the privileged expert and groups them by observable content:

| distribution | states | tree visible in 7x7 | expert moves when tree hidden |
|---|---:|---:|---:|
| expert demos | 2,627 | 99.3% | 19/19 |
| random walk | 33,772 | 99.2% | 252/282 |

So visibility is not the bottleneck: a tree is in the local patch in ~99% of
visited states, including states reached by a random walk. The hidden-tree
case is rare and the expert moves there.

### Diagnostic: a direct supervised policy hits the same ceiling

`scripts/diagnose_minicraft_supervised.py` trains a plain MLP (patch + facing +
wood/food/health -> 9 actions) on the demonstration states plus expert-labelled
random-walk states, then deploys the argmax policy with the same safety filter.

- Held-out expert states (seeds 900-999): accuracy **0.713** (majority 0.291).
- Held-out random-walk states: accuracy **0.350**, barely above majority.
- Fresh block `1280-1299` (now seen): **3/20** success, lower vs random `0.00`;
  reward -1.165.

This is the same 15-30% band as Soul's BC runs (6/20, 2/20, 5/20, 4/20 across
four blocks). Caveat: the MLP is a diagnostic, not a tuned model (1500 Adam
steps, no class weighting, hand-built features), so this is evidence, not a
hard information-theoretic ceiling. But it removes "Soul's RSSM/trainer is
broken" as the first explanation: a much simpler learner lands in the same
place. The 5-9 step demonstration policy is a local harvest reflex; it does
not contain navigation, survival, or recovery behaviour, and cloning it cannot
create them.

### Decision for the MiniCraft line

Close the imitation line. Keep `bc_weight=0.0` as the default and keep the
scripts as reproducible negative evidence. Further MiniCraft work must change
the objective (reward-driven RL / exploration) or the observation contract
(map memory), and it needs a new pre-registration. Do not run another cloning
variant on this task.

### Pre-registered: reward-driven actor on the same demos (item I, phase 2)

The information and MLP diagnostics say cloning cannot exceed the local harvest
reflex. This changes only the **objective**; data, model, seed and eval
protocol stay fixed, so it isolates "do imagined returns buy anything over
cloning".

- Data: identical privileged expert demos for both arms, train seeds `0-399`
  (the run used the harness default `240` seeds, 110 usable episodes), stop at
  first success, no padding. No new environment steps for the
  RL signal.
- Arm A (control): `bc_weight=1.0`, `w_policy=0`, `w_value=0`, 3000 updates,
  `seed=0`.
- Arm B (reward-driven): `bc_weight=1.0`, `w_policy=1.0`, `w_value=0.5`,
  `entropy_weight=1e-4` (library defaults for those knobs), otherwise byte-
  identical: same seed, same data, same 3000 updates, `imagine_horizon=4`.
- The imagined actor-critic is the existing `soul/imagine.py` roll-out from the
  last real step; the actor gradient still touches only the policy head.
- New flags on `scripts/experiment_minicraft_control.py`: `--w-policy`,
  `--w-value`, `--entropy-weight`. Defaults are `0`, so old commands reproduce
  the BC-only runs unchanged.
- Eval block: **`1300-1319` (fresh, 20 seeds)** for both arms, same safety
  filter, stop at first success.
- Primary gate: arm B vs arm A `T_wood` success, paired lower 95 `> 0`.
- Secondary: mean episode reward, same rule; `PARTIAL` if the primary ties but
  the secondary passes.
- Context only (not gating): each arm vs seeded random on the same block.
- Honest limits: single train seed; offline model-based RL (imagined returns,
  no exploration, no survival reward shaping); same easy-spawn benchmark. A
  pass means imagined returns help this benchmark, not autonomous control. On
  FAIL, close the reward-driven line for this observation contract and do not
  reuse `1300-1319`.

### Result: reward-driven actor on the same demos — no measurable change

Both arms: seed 0, identical demos, 3000 updates, fresh block `1300-1319`.

| arm (`1300-1319`) | success | reward | wood | success lower vs random |
|---|---:|---:|---:|---:|
| A: BC-only (`w_policy=0`) | 0.25 | -0.940 | 1.25 | +0.05 |
| B: BC + imagined AC (`w_policy=1`, `w_value=0.5`) | 0.25 | -0.935 | 1.25 | +0.05 |

Paired B vs A: success `0.00` (lower `-0.15`, one seed differs), reward
`+0.005` (lower `-0.475`), wood `0.00` (lower `-0.75`). The primary gate
**fails**. JSONs: `results/minicraft_bc_seed0_1300.json`,
`results/minicraft_rl_seed0_1300.json`,
`results/minicraft_rl_vs_bc_1300.json`.

Mechanism check (not a gate): on the MiniCraft config at initialisation, the
imagined actor gradient w.r.t. the policy head is `5.8e-4`, versus `1.74` for
the BC cross-entropy on the same random batch — a ratio of `3.3e-4`. All four
policy tensors do receive gradients, so the path works; the RL term is about
3000x weaker than BC per update. The run matches that: only 1 of 20 eval seeds
changed behaviour at all. With the library's default weights the imagined
actor cannot move a cloned policy measurably.

### Pre-registered: one scaled actor test (item I, phase 2b)

The phase 2 FAIL is explained by the measured signal ratio, not by the idea
being untestable at this scale. This tests that explanation once.

- Scale rule fixed from the gradient diagnostic (no eval data): `w_policy =
  1000`, i.e. about a third of the BC gradient at init. `w_value=0.5`,
  `entropy_weight=1e-4`, everything else as phase 2.
- Arms: BC-only control and scaled actor variant, both `seed=0`, same demos,
  3000 updates.
- Eval block: **`1320-1339` (fresh)**; primary and secondary identical to
  phase 2.
- If this fails, close the imagined-actor line for this observation contract;
  do not reuse `1320-1339` and do not sweep `w_policy` on eval blocks.

### Result: scaled actor (phase 2b) — worse, line closed

Fresh block `1320-1339`, seed 0, same demos, 3000 updates.

| arm | success | reward | wood | BC loss first20 → last20 |
|---|---:|---:|---:|---|
| A: BC-only | **0.20** | -1.205 | 1.00 | 2.06 → 0.33 |
| C: BC + actor `w_policy=1000` | 0.00 | -1.760 | 0.00 | 2.13 → **10.81** |

Paired C vs A: success `-0.20` (lower `-0.40`, 0/20 wins), reward `-0.555`
(lower `-1.16`), wood `-1.00` (lower `-2.00`). JSONs:
`results/minicraft_bc_seed0_1320.json`, `results/minicraft_rl1k_seed0_1320.json`,
`results/minicraft_rl1k_vs_bc_1320.json`.

The failure is not subtle at the loss level: the scaled actor term overwhelms
BC, BC loss rises 33x, and the deployed policy drops to 0/20. Combined with
phase 2 (no effect at `w_policy=1`), the imagined actor-critic carries no
usable signal for this benchmark at either scale: too weak to matter at the
default, destructive when amplified.

Decision: **close the imagined actor-critic line** for this observation
contract. Keep `w_policy=0`/`w_value=0` as the harness default. Do not sweep
`w_policy` on eval blocks and do not reuse `1300-1319`/`1320-1339`. The next
MiniCraft step must change the benchmark or the data (navigation, exploration
reward, longer horizons) and needs a new pre-registration.

### Pre-registered: cross-task check on `T_tools` and `T_iron`

Every measurement so far is `T_wood`, where the expert is a 5-9 tick harvest
reflex. `T_tools` (stone pickaxe) and `T_iron` (iron ore) require crafting and
longer sequences (expert 16-17 and 20-22 ticks on the seeds checked), so
cloning them tests whether the brain can follow a longer demonstration at all.

- Harness: `--task` added (default `T_wood` unchanged). Each episode now also
  records `target`, the inventory count of the task item
  (`wood` / `stone_pickaxe` / `iron`); `wood` stays for continuity.
- Task A: `T_tools`, eval block **`1340-1359` (fresh)**, `seed=0`, 3000
  updates, BC-only defaults (`bc_weight=1.0`, `w_policy=w_value=0`).
- Task B: `T_iron`, eval block **`1360-1379` (fresh)**, same settings.
- Data: privileged expert episodes, train seeds `0-399`, stop at first
  success, no padding; same as the imitation line.
- **Deviation recorded after the run:** both runs used the harness default
  `--train-seed-count 240`, not 400 (240 episodes, all usable, 3794 and 6085
  transitions — more data than the 175-episode `T_wood` runs). This can only
  weaken the brain, and the failure below is not data-starved.
- Primary gate per task: brain vs seeded random success lower 95 `> 0`.
- Secondary: mean reward and task-target count, same rule.
- Limits: single train seed, imitation, two blocks consumed by this check. A
  pass means the pipeline can clone longer demos, not autonomous control.

### Result: both longer tasks FAIL; imitation does not scale to longer demos

| block | arm | success | reward | target |
|---|---|---:|---:|---:|
| `1340-1359` `T_tools` | random | **0.20** | +1.045 | 0.20 |
| | brain | 0.00 | -0.175 | 0.00 |
| `1360-1379` `T_iron` | random | 0.00 | -0.205 | 0.00 |
| | brain | 0.00 | -1.045 | 0.00 |
| both | expert (ceiling) | 1.00 | 3.97 / 4.96 | 1.00 |

- `T_tools`: brain 0/20, random 4/20, paired success lower `-0.40`, reward
  lower `-2.115`. Gate FAIL.
- `T_iron`: success 0/20 both, so the primary is a tie (lower `0.00`, not
  `>0`); reward lower `-1.395`. Gate FAIL.
- Fitting failure is visible on the training data: BC loss falls only
  `2.15 -> 1.03` (`T_tools`) and `2.15 -> 1.13` (`T_iron`), versus `2.06 ->
  0.33` on `T_wood`. The model does not even reproduce the longer
  demonstrations, which is why deployment is at floor.
- Collection: 240 episodes each, 0 skipped, expert success 0.996 / 0.983.

Decision: the imitation line stays closed and its ceiling is now measured on
one short task and two longer ones. The bottleneck is the cloned policy's
ability to fit multi-step demos, not spawn luck. Next MiniCraft work needs a
different learner (sequence-level objective, reward-driven control with real
environment steps) or a benchmark designed for the observation contract, and a
new pre-registration. Blocks `1340-1359` and `1360-1379` are consumed.

### Pre-registered: is the `T_tools` fit limit optimisation or capacity?

`T_tools` BC loss stalls near `1.0` after 3000 updates while `T_wood` reaches
`0.33`. One variable changes: update budget.

- Run: `--task T_tools --updates 9000` (3x), everything else as the failed
  run (240 expert episodes, `seed=0`, BC-only), eval block **`1380-1399`
  (fresh)**.
- Primary gate unchanged: brain vs random success lower 95 `> 0`.
- Fixed reading (decided before launch):
  - BC last-20 `<= 0.6` and success `> 0`: the 3000-update budget was the
    limiter; imitation scales with compute.
  - BC last-20 `<= 0.6` and success `0`: fit without control — the failure is
    compounding error at deployment, not capacity.
  - BC last-20 `> 0.8`: the current model/head cannot fit the longer demos;
    more compute on this learner is not the answer.
- Limits: single train seed, one extra block consumed. Descriptive for the
  reading above, not a new method claim.

### Result: 3x updates does not fit `T_tools`; compute is not the limiter

| `T_tools`, block `1380-1399` | 3000 updates | 9000 updates |
|---|---:|---:|
| BC loss first20 → last20 | 2.147 → 1.03 | 2.147 → **0.86** |
| brain success vs random | 0/20 vs 4/20 | 1/20 vs 0/20 (lower `-0.15`) |
| brain reward | -0.175 | -0.76 |
| expert success | 1.00 | 1.00 |

Tripling the budget moves BC loss `1.03 -> 0.86`, still above the pre-set
`0.8` line and far from `T_wood`'s `0.33`. Per the pre-registered reading:
the current model/head does not fit the longer demonstrations, so more compute
on this learner is not the answer. The one success in 20 is not significant
(lower `-0.15`); the gate fails.

### Pre-registered: is the `T_tools` fit limit capacity?

The 3x-update run removed budget as the explanation. This tests the other
axis, model size, with the same fixed reading.

- Run: `--task T_tools --updates 9000 --hidden-dim 128 --latent-dim 32`,
  everything else as the 9000-update run (240 episodes, `seed=0`, BC-only),
  eval block **`1400-1419` (fresh)**.
- Primary gate unchanged: brain vs random success lower 95 `> 0`.
- Fixed reading (before launch): BC last-20 `<= 0.6` and success `> 0` →
  capacity was the limiter; `<= 0.6` and success `0` → fit without control;
  `> 0.8` → the learner/observation contract is the limit; close this line and
  do not keep scaling.
- Limits: single train seed, one block consumed, one capacity point only.

### Result: capacity helps the fit but not control; line closed

Fresh block `1400-1419`, `T_tools`, 9000 updates, hidden 128 / latent 32.

| `T_tools` | 3000 upd, 64/16 | 9000 upd, 64/16 | 9000 upd, 128/32 |
|---|---:|---:|---:|
| BC loss first20 → last20 | 2.147 → 1.03 | 2.147 → 0.86 | 2.088 → **0.673** |
| brain success | 0/20 | 1/20 | 0/20 |
| random success | 4/20 | 0/20 | **2/20** |
| brain reward (random) | -0.175 (+1.045) | -0.76 | +0.380 (+0.655) |
| gate lower 95 | -0.40 | -0.15 | -0.25 |

Honest note on the reading: the pre-registered bands were `<= 0.6` and
`> 0.8`; `0.673` fell in the undefined gap. The measured behaviour is
unambiguous anyway: capacity clearly improves the fit (`0.86 -> 0.673`) but
deployment is still 0/20 against a random baseline of 2/20. So it is "fit
without control" for this learner, not a capacity wall, and still far from
`T_wood`'s `0.33`.

Decision: close the MiniCraft imitation/control line for this learner and
observation contract. Compute (3x) and capacity (4x parameters) each improve
the training fit by a similar small amount and neither produces control.
Further work needs a real architectural/objective change (sequence-level
imitation, reward-driven control with environment steps) or a benchmark built
for the 7x7 observer, with a new pre-registration. Blocks `1340-1419` are
consumed; do not keep scaling this learner on new blocks.

### Pre-registered: curriculum BC T_wood -> T_tools (same learner)

`T_tools` requires harvesting wood before crafting. The brain got 0/20 on
`T_tools` but 5/20 on `T_wood`; this tests whether a wood-harvest prior
transfers when the same learner then sees T_tools demos.

- Harness: `--stage1-task T_wood --stage1-updates N` trains on stage-1 demos
  first, then adds stage-2 (`--task`) demos to the same replay and trains
  `--updates` more. Replay is mixed (stage-1 episodes remain); no env steps.
- Arm A (control): `--task T_tools --updates 3000`, seed 0, 240 train seeds.
- Arm B (curriculum): `--stage1-task T_wood --stage1-updates 3000
  --task T_tools --updates 3000`, same everything else.
- Model/eval: 64/16, BC-only, eval block **`1420-1439` (fresh)**, 20 episodes.
- Primary: B vs A success lower 95 > 0. Secondary: target/reward lower 95 > 0.
- Reading: pass = subskill transfer is real for this learner; fail = curriculum
  on this learner/objective does not transfer, close this variant.
- Limits: one seed, one block, mixed replay (not staged forgetting control).

### Result: curriculum T_wood -> T_tools - FAIL (no transfer)

Block 1420-1439, seed 0, 240 train seeds each stage.

| arm | stage1 BC | stage2 BC | success (random) | reward | target |
|---|---:|---:|---:|---:|---:|
| A control (T_tools only) | - | 2.147 -> 1.030 | 0/20 (2/20) | -0.590 | 0.00 |
| B curriculum (T_wood then T_tools) | 2.059 -> 0.329 | 2.869 -> 0.942 | 0/20 (2/20) | -1.160 | 0.00 |

Paired B vs A: success 0.00 (lower 0.00, 0 wins), reward -0.570
(lower -1.135), target 0.00. Wood count rose noisily (+11.45, lower
-19.95) - stage 1 did teach wood harvesting (BC 0.33) and left that reflex,
but it did not produce stone_pickaxe and made reward worse.

Decision: close this mixed-replay curriculum variant for this learner/objective.
Transfer of the wood subskill did not compose into T_tools control.

### Pre-registered: action-chunk BC (sequence objective, same observer)

Failure mode after capacity/curriculum: BC fits per-step labels but compounding
error breaks multi-step T_tools control (fit without control). Smallest
objective change: predict a short action chunk from the same latent state.

- Config/code (opt-in, default unchanged): bc_chunk (default 1 = current).
  When bc_chunk=k>1, policy head emits k discrete logit vectors from (h,z,goal)
  and BC loss averages cross-entropy over t+1..t+k; execution still applies argmax
  of the first step (no planner/env change). Continuous BC remains unsupported.
- Arms: A control bc_chunk=1; B bc_chunk=4 (covers the observed 4-step craft
  motif; short to limit exposure). Same data (T_tools, 240 seeds), same updates
  (3000), same 64/16 model, seed 0.
- Eval block: **1440-1459 (fresh)**. Smoke only 1086-1087.
- Primary: B vs A success lower 95 > 0. Secondary: reward/target lower 95 > 0.
- Reading: pass = chunking reduces compounding for this contract; fail = close
  chunked-BC variant on this observer/learner and move to env-step RL or a
  different observation contract. Do not sweep k on eval blocks.

## Result: action-chunk BC — FAIL (no control gain)

Block 1440-1459, seed 0, T_tools, 240 train seeds, 3000 updates, 64/16.

| arm | BC first20 -> last20 | success (random) | reward |
|---|---:|---:|---:|
| A chunk=1 | 2.147 -> 1.030 | 0/20 (2/20) | -0.46 |
| B chunk=4 | 2.146 -> 1.532 | 0/20 (2/20) | -1.43 |

Paired B vs A: success 0.00 (lower 0.00, 0 wins), reward -0.96
(lower -1.56), target 0.00. Chunking made BC fit worse, not better: the
multi-step targets are harder for the same state, and control stays 0/20.

Decision: close chunked BC on this observer/learner. Per-step compounding is
not the binding limit; the objective (imitating a privileged expert through a
7x7 observer) is. Next work must add real environment interaction (RL with env
steps) or change the observation contract, not reshape the BC target. Block
1440-1459 and smoke 1086-1087 are consumed.


---

## Result: two-hot reward/value heads FAILED (seed 2)

> **Correction (2026-12-14)**: this result is **not reproducible from the
> current tree**. No symlog/two-hot head was ever committed
> (`git log -S two_hot -- soul` is empty), so `experiment_two_hot.py` today
> trains two bit-identical arms, and the table below reports `kl`/`policy`
> differences a heads-only change cannot produce. The heads now exist and were
> retried below. The decision below still holds, but this run is not evidence
> for it.

Training: 100 episodes, paired shared-weights setup (base=0 bins, variant=255 bins), seed 2.

| metric | base (scalar) | variant (255 bins) | diff (var - base) |
|---|---:|---:|---:|
| train last-20 mean | -68.4 | -288.3 | **-219.9** (regression) |
| eval (planner w=0) mean | -62.5 | -343.1 | **-280.6** (lower -361.8) |
| eval (planner-free) mean | -36.3 | -334.9 | **-298.6** (lower -379.3) |

Gates:
- Primary (eval planner w=0 lower > 0): **FAIL** (lower -361.8)
- Reward R2 improvement: not measured (training already regressed)
- No train regression: **FAIL** (variant -288 vs base -68)

The two-hot heads **degraded** training significantly. The variant's value loss is
4× higher (81.9 vs 20.3), suggesting the categorical value head is harder to
optimise with the current architecture / data scale. The scalar Huber loss on
normalised rewards trains faster and produces a better critic for this
small-model regime.

**Decision**: Do not adopt two-hot heads. Keep `two_hot_bins=0` as default.
Further experiments on this item (different bin count, larger model, more
updates) would need a new pre-registration.

JSON: `results/two_hot_seed2.json`.

---

## Result: two-hot reward/value heads retry FAILED (item F, both seeds)

**Locked before the retry run.** The 2026-12-06 JSON above cannot be
reproduced: no symlog/two-hot head existed in the tree then, so its two arms
were identical. This is a real implementation, not a re-run of that block.

- Change (opt-in, default `0`): `ModelConfig.two_hot_bins`. When `N >= 2`,
  `RewardHead` and `ValueHead` become categorical heads over `N` bins spaced
  evenly on a symlog grid limited to `+/-20` (value space), trained with
  two-hot cross-entropy (soft target on the two neighbouring bins). `forward`
  still returns the decoded scalar, so planning and imagination are unchanged.
  Implementation and mechanics tests are in `soul/model.py`,
  `soul/trainer.py`, `soul/imagine.py`, `tests/test_regressions.py`.
- Arms: A control (bins `0`, scalar Huber/MSE), B bins `255`. Paired
  shared-weights, Pendulum, 100 episodes, `updates_per_batch=1`, everything
  else identical; script `scripts/experiment_two_hot.py` (`--train-seed 2`,
  then `--train-seed 3`). Both seeds must pass; one seed is not evidence.
- Eval block: **`11400-11419` (fresh, 20 episodes)**. Smoke: **`1094-1095`**,
  plumbing only, never scored. Do not reuse `11000-11019` (old F run),
  `11200-11219` (G) or `11300-11319` (M).
- Primary gate: paired bootstrap lower 95 (`rng=np.random.default_rng(7)`,
  2000 draws, sorted lower index `49`) on eval return with planner `w=0`,
  strictly `> 0`, plus no train last-20 regression against control.
- Secondary (same interval, lower `> 0`): mean eval episode reward; report the
  reward-head R2 from `soul/train.py::health` (recorded as `base_health` /
  `variant_health`) so the "categorical head is harder to optimize" hypothesis
  is measured, not assumed.
- Fixed reading: both seeds pass -> keep two-hot opt-in and pre-register a
  confirm block before changing any default; any seed fails -> keep
  `two_hot_bins=0`, close the item, no rerun on `11400-11419`.
- Limits: Pendulum only; bin count and range are not swept on eval blocks.
  This measures whether the head format helps at the current model scale, not
  whether two-hot works at Dreamer scale.

### Result (train seeds 2 and 3, eval block `11400-11419`): FAIL

| metric | seed 2 base -> variant | seed 3 base -> variant |
|---|---:|---:|
| train last-20 mean | -59.95 -> -61.19 | -69.78 -> -81.00 |
| eval planner w=0 mean | -32.31 -> -33.58 | -34.00 -> -33.57 |
| primary paired diff / lower 95 | -1.27 / **-4.51** | +0.43 / **-5.59** |
| planner-free paired diff / lower 95 | -4.07 / -8.61 | +3.98 / +2.00 |
| reward-head R2 (base / variant) | 99.50 / 98.91 | 98.41 / 98.96 |

Primary gate fails on **both** seeds (lower 95 strictly `> 0` required), and
train last-20 regresses on both. JSON: `results/two_hot_retry_seed2.json`,
`results/two_hot_retry_seed3.json`. The block `11400-11419` is consumed; no
rerun on it.

Decision: keep `two_hot_bins=0` default, close item F. The R2 numbers are high
for both head types, so the old "categorical head is harder to optimize"
explanation is **not** supported at this scale — the head learns, but the
policy does not benefit. Block count/range sweeps are not registered.

---

## Pre-registered: goal-conditioned reward/continue heads (item G)

**Locked before any A/B run.** Code only adds an option; the default stays off.

- Config: `ModelConfig.goal_conditioned_heads` (default `False`). `True` adds
  the `goal_dim` vector to the input of `RewardHead` and `ContinueHead`, so the
  reward and continuation predictions depend on the goal, as value already does.
- Base arm: `goal_conditioned_heads=False` (current behaviour).
- Variant arm: `goal_conditioned_heads=True`.
- Paired shared-weights training: every parameter except `reward_head.*` and
  `continue_head.*` is copied base -> variant; both arms train in lockstep.
- Train seeds: **2 and 3**, 100 episodes each, `scripts/experiment_goal_conditioned.py`.
- Eval block: **11200-11219** (20 episodes), fresh; not used by any smoke run.
  Smoke may only use 10800-10801.
- Primary metric: paired eval return under the default planner
  (`plan_value_weight=0`), bootstrap 95% lower bound **strictly > 0**
  (rng seed 7, 2000 resamples, sorted lower index 49).
- Guard: no train regression — variant last-20 train mean must be >= base.
- Secondary: deterministic policy return (reported, not gating).
- **Adopt only if BOTH seeds pass both the primary gate and the guard.** If any
  seed fails, keep `goal_conditioned_heads=False` and record the measured
  failure. No re-run on the same eval block.

### Item G result: FAILED on both seeds

`scripts/experiment_goal_conditioned.py`, 100 paired train episodes, eval
11200-11219, bootstrap seed 7.

| seed | train last-20 base → var | planner w=0 base → var | paired diff (lower 95) | deterministic diff (lower 95) |
|------|--------------------------|------------------------|------------------------|-------------------------------|
| 2 | -41.72 → -40.98 (guard pass) | -54.01 → -55.65 | **-1.64 (-3.50)** | -3.94 (-6.64) |
| 3 | -58.42 → -63.09 (guard **fail**, -4.67) | -61.16 → -66.07 | **-4.91 (-8.30)** | -2.49 (-4.03) |

Gates:
- Primary (planner w=0 lower > 0): **FAIL on both seeds** (seed 2 -3.50,
  seed 3 -8.30).
- No train regression: seed 2 passes (+0.74), seed 3 **fails** (-4.67).

Goal-conditioning the reward/continue heads did not help and slightly hurt
the default-planner rollout. **Decision**: keep `goal_conditioned_heads=False`.
The option and its tests stay in the code (opt-in), no default changed.
JSONs: `results/goal_conditioned_seed2.json`, `results/goal_conditioned_seed3.json`.

---

## Tier 1 / 2 (after the floor question)

Each of these gets its own pre-registered block and a doc section before any
code lands.

1. **Reward/value symlog + two-hot** (F): new head format, retrain Pendulum,
   gate on return and reward R².
2. **Goal-conditioned reward/continue** (G): checkpoint v2, multi-goal gate.
3. **Categorical latent** (M): remove variance inflation, gate on open-loop
   prediction at H=1..20 and policy return.
4. **Spatial MiniCraft encoder** (H) and **RSSM-driven MiniCraft control**
   (I): the actual product milestone. Gate on real MiniCraft return versus the
   hand-written skill, not on Pendulum.

## Pre-registered: categorical latent (item M)

**Locked before any A/B run.** Code only adds an option; the default stays
continuous. Item G failed, so this is the next brain item.

- Config: `ModelConfig.latent_kind` (`"gaussian"` default; `"categorical"`
  splits the latent into groups of categorical variables, sampled with the
  straight-through estimator; prior, posterior and dynamics share the layout).
- Base arm: `latent_kind="gaussian"`. Variant arm: `latent_kind="categorical"`.
- Train seeds: **2 and 3**, 100 episodes, paired shared-weights protocol as in
  item G (`scripts/experiment_categorical_latent.py`).
- Eval block: **11300-11319** (20 episodes), fresh; not used by any smoke run.
  Smoke may only use 10800-10801.
- Primary gate: open-loop reconstruction NLL improves at H=1 **and** does not
  worsen at H=20 (paired bootstrap lower bound > 0 at both horizons), on both
  seeds.
- Guard: no train regression — variant last-20 train mean must be >= base.
- Secondary: deterministic policy return (reported, not gating).
- **Adopt only if BOTH seeds pass both horizons and the guard.** If any seed
  fails, keep `latent_kind="gaussian"` and record it. No re-run on the same
  eval block.

Implementation note (recorded before any A/B run): the primary gate uses the
trainer's reconstruction loss (MSE on values + 0.5 BCE masks + 0.5 BCE texts),
measured after rolling the prior forward with the true actions from the same
fixed 20 random-action episodes for both arms. The repo has no separate
likelihood head, so this is the "reconstruction NLL" the protocol means. The
script rejects any full-run eval offset other than 11300 and any smoke offset
other than 10800.

## Measured: categorical latent (item M) — REJECTED

Ran the locked protocol on both train seeds, eval block 11300-11319. The
variant is far worse; the decision is to keep `latent_kind="gaussian"`.
JSONs: `results/categorical_seed2.json`, `results/categorical_seed3.json`.

| seed | train guard (base → variant) | H=1 recon (base → variant) | H=20 recon | bootstrap lower 95 (H=1 / H=20) |
|---:|---|---|---|---|
| 2 | -43.77 → -42.70 (pass) | 0.0027 → 0.2758 | 0.0162 → 0.1928 | -0.2893 / -0.2118 |
| 3 | -59.14 → **-265.20 (fail)** | 0.0010 → 0.3028 | 0.0215 → 0.2326 | -0.3135 / -0.2748 |

Policy return (secondary) was +2.82 on seed 2 (lower 95 -0.09) and -158.84 on
seed 3; seed 3 is unstable, not just a poor eval.

Diagnostic (smoke block, 8 episodes, not evidence): teacher-forced recon is on
par (H=1: 0.174 gaussian vs 0.157 categorical), so encoder/decoder are fine.
The failure is concentrated in the prior roll-out. One difference is that
training feeds straight-through one-hot samples into the GRU while inference
feeds the probability mean; the registered eval used the mean so that the
Gaussian and categorical arms are compared the same way. A variant that samples
the latent at inference is a different treatment and needs a new pre-registration
and a fresh eval block; do not re-run 11300-11319.

## Pre-registered: real-env-step REINFORCE on the cloned policy (item I, phase 3)

All imitation and offline-actor variants closed the same way: the policy fits
labels but does not turn a 7x7 view into T_tools control. The remaining
objective change allowed by the line is real environment interaction. Smallest
version: keep the encoder, RSSM and BC data fixed, and update only the policy
head from true MiniCraft returns.

- Config/code (opt-in, default unchanged): `--rl-episodes N` (default 0 = off),
  `--rl-max-steps 120`, `--rl-gamma 0.99`; `--policy-lr` unchanged (1e-3).
  After BC, roll the policy stochastically on train seeds (planner off, safety
  controller unchanged), record `(h, z, goal, applied_action, reward)`, and
  apply one REINFORCE update per episode with returns-to-go normalised per
  episode (mean 0, std 1 when non-zero). Encoder and dynamics are frozen; only
  `policy_head` parameters move. Evaluation is unchanged (argmax, no planner).
- Arms: A control, BC only (`--rl-episodes 0`); B BC + 4000 real-env episodes
  of RL on train seeds 0-239 (each seed revisited cyclically under the changing
  policy). Same T_tools data (240 seeds), same 3000 updates, 64/16 model,
  seed 0, `bc_chunk=1` for both arms.
- Budget: at the measured ~6578 env steps/s and at most 120 steps/episode,
  arm B is about 480k real env steps (roughly 1.5-2 min of rollout), a probe
  rather than a scaling run.
- Eval block: **1460-1479 (fresh)**. Smoke only 1088-1089.
- Primary: B vs A success lower 95 > 0 (paired, same block).
  Secondary: reward and target lower 95 > 0.
- Reading: pass = real rewards move the cloned policy on fresh seeds; fail =
  close this learner/observer for RL too, with the current 7x7 contract. Do not
  tune N, gamma, learning rate or entropy on new eval blocks; a different
  observation contract or a different learner needs its own pre-registration.

## Result: real-env-step REINFORCE — FAIL (wood, not control)

Block 1460-1479, seed 0, T_tools, 240 train seeds, 3000 BC updates, 64/16,
`bc_chunk=1`. Arm B added 4000 sampled real-env episodes (359,971 env steps,
gamma 0.99, 828 s of rollout).

| arm | BC first20 -> last20 | success (random) | reward | wood |
|---|---:|---:|---:|---:|
| A BC only | 2.147 -> 1.030 | 0/20 (0/20) | -0.68 | 17.7 |
| B BC + RL | 2.147 -> 1.030 | 0/20 (0/20) | -0.95 | 44.3 |

Paired B vs A: success 0.00 (lower 0.00, 0 wins), reward -0.27 (lower
-0.79), wood +26.6 (lower -2.25), target 0.00. The primary gate fails and
the secondary gets worse.

Diagnostics: the RL rollouts never reached a T_tools success in 4000
episodes, so return variance came only from the environment's per-step
reward. B learned to break wood (44.3 vs 17.7; 22.0 lower vs random) but not
to craft the pickaxe, and its mean eval reward fell. The expert still solves
the task 20/20 on the same block, so the environment is intact; the policy
head on the frozen 7x7-conditioned state cannot compose the wood subskill
into the ordered craft.

Decision: close real-env-step REINFORCE for this learner/observer, as the
pre-registration said. Do not tune episodes, gamma, learning rate or entropy
on new blocks. Blocks 1460-1479 and smoke 1088-1089 are consumed. The next
unused blocks for this line are eval `1480-1499` and smoke `1090-1091`; use
them only under a new pre-registration that changes the learner or the
observation contract.

## Pre-registered: spatial 7x7 patch encoder (opt-in conv branch)

The 7x7 observer is flattened into 49 independent MLP features, so the learner
never sees which cells are neighbours. Smallest observation-contract change: a
3x3 conv branch over the same cells, added to the encoder hidden state. The flat
features stay, so the data, environment and objective are unchanged; only the
representation gains the grid layout.

- Code (opt-in, default unchanged): `model.patch_conv` / `--patch-conv`. The
  encoder adds `Conv2d(1, 8, 3, padding=1) -> SiLU -> Linear(8*49, hidden)` to
  `h` before `to_mu`/`to_logvar`. The 49 flat slots are bound from the schema
  names `patch[r][c]` on the first encode after `freeze_schema`; nothing in the
  env, replay or eval changes.
- Arms: A control (default), B `--patch-conv`. Same `T_tools` data (240 train
  seeds), 3000 BC updates, 64/16 model, seed 0, `bc_chunk=1`, same flags.
- Eval block **1480-1499 (fresh)**, 20 episodes. Smoke only **1090-1091**.
- Primary: B vs A success lower 95 > 0 (paired, same block). Secondary:
  reward and target lower 95 > 0.
- Reading: pass = the grid layout is usable by this learner; keep the branch
  opt-in and pre-register any scaling. Fail = close the conv variant on this
  observer/learner; do not sweep kernel sizes or widths on new blocks. The next
  change must alter the observation or the objective.
- Budget: two 3000-update runs at roughly one minute of BC each plus eval.

### Result: FAIL, closed

Both arms were run on `1480-1499` (20 episodes, seed 0, 3000 updates,
control then `--patch-conv`; JSONs `results/minicraft_tools_ctrl_1480.json`,
`results/minicraft_tools_patch_1480.json`,
`results/minicraft_tools_patch_vs_ctrl_1480.json`). Smoke `1090-1091` was used
only to check both pipelines, not as evidence.

| metric | control | patch-conv | paired lower 95 |
|---|---|---|---|
| success | 0/20 | 0/20 | 0.00 |
| reward | -0.925 | -0.935 | -0.39 |
| wood | 19.05 | 23.85 | -18.0 |
| target | 0 | 0 | 0.00 |

The primary gate fails: no episode reached a T_tools success in either arm and
the paired lower bound is `0.00`, not `> 0`. The secondary metrics agree
(reward slightly worse, target flat); wood is the only mean that moves up
(19.05 to 23.85, wins 6/20) and its interval reaches `-18.0`, so it is not
evidence of transfer, only the same partial subskill as before.

Decision: close the conv variant on this 7x7 observer and learner. Do not
sweep kernel sizes, widths, channels or depth on fresh blocks; the code stays
opt-in (`model.patch_conv`, default off, four tests) because it is a working
default-off feature, not because it helped. Blocks `1480-1499` and smoke
`1090-1091` are consumed, as are `1500-1519` with smoke `1092-1093`
(policy_obs, closed below). Any further MiniCraft work must change the
observation contract or the objective and start a new pre-registration; it may
only claim a block that no result above has used (the next candidate is
`1520-1539` with smoke `1094-1095`, unclaimed until a pre-registration names it).

## Explicit do-not-do

- Do not chase position feedback on Pendulum; it is saturated.
- Do not enable `plan_distill_weight > 0` online; measured failure.
- Do not compare across blocks; do not open Confirm before the protocol locks.
- Do not remove dead config fields without a checkpoint-config migration.

## Pre-registered: spatial MiniCraft encoder (item H, observation contract)

**Locked before any code lands.** This is the next intelligence item for MiniCraft.
The previous MiniCraft line (BC/RL on the 7x7 flattened view) is closed: it learned
labels/wood reward but did not produce T_tools control. This item changes the
*observation contract*, not planner defaults.

- Observation contract (new, opt-in): keep existing flat `env.observe()` default.
  Add optional structured `obs_grid` (7x7x3: tile/player/mob) via
  `env.observe(include_grid=True)` / `--obs-grid`; model spatial branch uses existing
  `patch_conv` (default `false`).
- Code scope (default-off): `obs_grid` observation field + experiment wiring; existing
  `patch_conv` encoder consumes patch slots. No behavior change when flags are false.
  No new deps. No planner/reward-head default changes.
- Base arm: flat/legacy encoder (`patch_conv=false`, no `obs_grid`).
- Variant arm: `patch_conv=true` with `--obs-grid` (and `--policy-obs` as needed), same latent/action/reward heads.
- Train/eval protocol: same T_tools BC+eval harness as item I, paired seed 0 first,
  then seeds 0/1/2 only if seed 0 is not worse. Eval block **1520-1539** (fresh,
  20 episodes) for the first A/B; smoke may only use **1488-1489**. Do not reuse any
  consumed block (including 1200-1519, 1460-1479, 11000-11419).
- Primary metric: T_tools success lower 95% bound (paired bootstrap, rng seed 7, 2000
  draws, sorted lower index 49) strictly > 0 for B-A.
- Secondary: mean return lower 95% bound > 0. Report R2/health; no claim from health alone.
- Stop rule: if primary fails on seed 0, close this variant (record result) and do not
  sweep kernels/widths on the same eval block. Next change must be a different contract
  (e.g. ego-centric inventory+craft affordance channels) with a new pre-registration.

Status: pre-registered; default-off code landed (obs_grid contract + --obs-grid experiment wiring, test added). A/B ran on seed 0, eval block 1520-1539.

## Result: spatial MiniCraft encoder / obs_grid (item H, seed 0) - FAIL

Ran the locked T_tools BC+eval harness on Codespace, train seed 0, 240 train
seeds, 3000 updates, 64/16, bc_chunk=1, eval block **1520-1539**, smoke
1488-1489. Base = flat/legacy encoder. Variant = `--patch-conv --obs-grid
--policy-obs` (7x7x3 tile/player/mob grid, existing patch_conv spatial branch,
encoded obs into policy head). JSONs: `results/item_h_base_seed0_1520.json`,
`results/item_h_var_seed0_1520.json`.

- Base brain vs random: success lower95 **-0.15**, reward lower95 **-1.57**,
  verdict FAIL (expert reference passes: success lower95 +0.85).
- Variant brain vs random: success lower95 **-0.15**, reward lower95 **-2.24**,
  verdict FAIL. Variant - base paired lower95: success **0.0**, reward **0.0**,
  target **0.0** (same 2/20 successes; no measured gain).
- Decision per pre-registration: close this variant on seed 0; keep defaults
  (`patch_conv=false`, no `obs_grid`, `policy_obs=false`). No kernel/width sweep
  on this block. Eval block 1520-1539 consumed; do not rerun. Next MiniCraft
  move needs a new objective or observation contract and fresh pre-registration.
