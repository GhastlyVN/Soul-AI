"""First closed-loop check that the learned brain controls MiniCraft.

Pipeline: collect expert trajectories on train seeds (`--task` selects
T_wood, T_tools or T_iron), fit the Soul
encoder/RSSM and clone the expert into the discrete policy head, then let the
policy alone drive MiniCraft on fresh dev seeds. Optional DAgger rounds relabel
the states the current policy visits with the privileged expert, which targets
the covariate shift of pure behaviour cloning. The expert is privileged (full
map); the policy sees only the 7x7 observation, so this measures how much of
the expert behaviour survives the information loss. It is imitation, not
autonomous RL, and it is not a skill-promotion result.

The eval block must be passed explicitly with `--eval-seed-start`; there is no
default so a block cannot be silently reused after it has been seen.

Pre-registered gate (before the run):
  primary   success rate, brain vs seeded random, paired bootstrap lower > 0
  secondary mean episode reward, brain vs seeded random, lower > 0
The expert arm is a reference ceiling, not a gate. If the primary is tied but
the secondary is positive the report says PARTIAL, not PASS.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from minicraft import MiniCraftEnv, MiniCraftExpert, MiniCraftSafetyController
from soul.config import Config
from soul.memory import Episode
from soul.soul import Soul


TASK = "T_wood"
ACTIONS = 9
TARGET_ITEM = {"T_wood": "wood", "T_tools": "stone_pickaxe", "T_iron": "iron"}


def build_cfg(*, hidden_dim=64, latent_dim=16, seq_len=6, batch_size=16,
              bc_weight=1.0, bc_chunk=1, policy_lr=1e-3, seed=0, device="cpu",
              w_policy=0.0, w_value=0.0, entropy_weight=0.0,
              patch_conv=False, policy_obs=False) -> Config:
    cfg = Config(device=device)
    m = cfg.model
    m.hidden_dim, m.latent_dim = hidden_dim, latent_dim
    m.action_dim = m.discrete_dim = ACTIONS
    # Opt-in spatial patch branch; default run keeps the current learner.
    m.patch_conv = bool(patch_conv)
    # Opt-in direct observation path into the policy head; default off.
    m.policy_obs = bool(policy_obs)
    # The planner is not used for the cloned policy; keep it cheap and valid.
    m.plan_samples, m.plan_elite = 16, 4
    m.bc_weight = float(bc_weight)
    m.bc_chunk = int(bc_chunk)
    t = cfg.train
    # `Soul.__init__` re-seeds torch with `cfg.train.seed`, so the CLI seed
    # must land here; seeding torch before construction alone is not enough.
    t.seed = int(seed)
    t.seq_len, t.batch_size = seq_len, batch_size
    t.updates_per_batch = 1
    t.imagine_horizon = 4
    t.warmup_updates = 0
    t.policy_lr = float(policy_lr)
    # Defaults keep BC as the only policy signal. A non-zero `w_policy` turns
    # on the world-model actor-critic (imagined returns, no new env steps).
    t.w_policy = float(w_policy)
    t.w_value = float(w_value)
    t.entropy_weight = float(entropy_weight)
    return cfg


def collect_expert(soul: Soul, seeds, max_ticks=300,
                   task: str = TASK, *, include_grid: bool = False) -> list[dict]:
    """Run the privileged T_wood expert and return raw trajectories.

    Stops at the first T_wood success. Padding an episode with the expert's
    post-success noops would teach the policy to stand still; short episodes
    are instead skipped when replay is built. Every observation is encoded
    once to build the feature schema before episodes are added to replay.
    """
    expert = MiniCraftExpert(task)
    safety = MiniCraftSafetyController()
    trajectories = []
    for seed in seeds:
        env = MiniCraftEnv(seed=int(seed), max_ticks=max_ticks)
        obs = env.observe(include_grid=include_grid)
        rows = []
        success = False
        while not env.done:
            action = expert.expert_action(obs, env)
            decision = safety.filter(obs, action)
            applied = int(decision.applied_action)
            next_obs, reward, done, info = env.step(applied)
            # Encode every observation (including the terminal one) so the
            # feature schema is complete before replay is filled and frozen.
            soul.enc.encode(next_obs)
            rows.append({
                "obs": next_obs,
                "action": applied,
                "reward": float(reward),
                "done": bool(done),
                "blocked": bool(decision.blocked),
            })
            obs = next_obs
            success = bool(info["task_success"][task])
            if success:
                rows[-1]["done"] = True
                break
        trajectories.append({
            "seed": int(seed),
            "success": success,
            "steps": len(rows),
            "rows": rows,
        })
    return trajectories


def collect_dagger(soul: Soul, seeds, *, max_ticks=300,
                   max_steps=120, task: str = TASK, include_grid: bool = False) -> dict:
    """Roll the current policy and label every visited state with the expert.

    Replay convention kept from ``collect_expert``: ``rows[t]["obs"]`` is
    ``O_{t+1}`` and ``rows[t]["action"]`` is the expert action at ``O_t``.
    The trainer's one-step shift then pairs ``h(O_{t+1})`` with the expert
    action at ``O_{t+1}``, which is ``rows[t + 1]["action"]``.
    """
    expert = MiniCraftExpert(task)
    safety = MiniCraftSafetyController()
    trajectories = []
    label_counts = [0] * ACTIONS
    for seed in seeds:
        env = MiniCraftEnv(seed=int(seed), max_ticks=max_ticks)
        obs = env.observe(include_grid=include_grid)
        soul.reset_state()
        soul.set_goal(np.zeros(soul.cfg.model.goal_dim, np.float32))
        rows = []
        success = False
        steps = 0
        while not env.done and steps < max_steps:
            label = int(safety.filter(
                obs, expert.expert_action(obs, env)).applied_action)
            action = int(np.argmax(soul.act(obs, deterministic=True)))
            decision = safety.filter(obs, action)
            applied = int(decision.applied_action)
            next_obs, reward, done, info = env.step(applied)
            steps += 1
            label_counts[label] += 1
            soul.enc.encode(next_obs)
            truncated = steps >= max_steps
            rows.append({
                "obs": next_obs,
                "action": label,
                "reward": float(reward),
                "done": bool(done or truncated),
                "blocked": bool(decision.blocked),
            })
            onehot = np.eye(ACTIONS, dtype=np.float32)[applied]
            soul.observe(next_obs, onehot, float(reward),
                         bool(done or truncated), record=False)
            obs = next_obs
            success = bool(info["task_success"][task])
            if success:
                rows[-1]["done"] = True
                break
        trajectories.append({
            "seed": int(seed),
            "success": success,
            "steps": len(rows),
            "rows": rows,
        })
    return {"trajectories": trajectories, "label_counts": label_counts}


def episodes_from_trajectories(soul: Soul, trajectories) -> tuple[int, int]:
    goal = np.zeros(soul.cfg.model.goal_dim, np.float32)
    added = skipped = 0
    for traj in trajectories:
        if len(traj["rows"]) < soul.cfg.train.seq_len + 1:
            skipped += 1
            continue
        ep = Episode()
        for row in traj["rows"]:
            enc = soul.enc.encode(row["obs"])
            action = np.eye(ACTIONS, dtype=np.float32)[row["action"]]
            ep.append(enc, action, row["reward"],
                      0.0 if row["done"] else 1.0, goal, None)
        soul.replay.add_episode(ep)
        added += 1
    return added, skipped


def train(soul: Soul, updates: int) -> dict:
    history = []
    started = time.perf_counter()
    for index in range(updates):
        loss = soul.learn(force=True)
        if loss is None:
            raise RuntimeError(f"update {index} returned no loss")
        if not np.isfinite(loss["total"]):
            raise RuntimeError(f"non-finite update at step {index}: {loss}")
        history.append(loss)
        if index % 200 == 0 or index == updates - 1:
            print(f"[train] {index + 1}/{updates} "
                  f"total={loss['total']:.3f} bc={loss['bc']:.4f} "
                  f"{time.perf_counter() - started:.0f}s", flush=True)
    windows = [h["bc"] for h in history[:20]]
    tail = [h["bc"] for h in history[-20:]]
    return {
        "updates": len(history),
        "wall_seconds": time.perf_counter() - started,
        "bc_first20_mean": float(np.mean(windows)),
        "bc_last20_mean": float(np.mean(tail)),
        "total_last20_mean": float(np.mean([h["total"] for h in history[-20:]])),
        "final": history[-1],
    }


def train_real_rl(soul: Soul, seeds, *, episodes: int, max_ticks: int,
                  max_steps: int, task: str = TASK,
                  gamma: float = 0.99, include_grid: bool = False) -> dict:
    """REINFORCE on real env steps, policy head only.

    Rollouts sample from the cloned policy (the world-model planner is off);
    each update re-scores the applied action from the stored (h, z, goal) with
    the real discounted return. Encoder and dynamics stay frozen, so this
    isolates "do real env rewards move the policy" from representation drift.
    """
    if episodes < 1:
        raise ValueError("episodes must be positive")
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    if int(getattr(soul.model.policy_head, "bc_chunk", 1)) > 1:
        raise ValueError("bc_chunk must be 1: REINFORCE re-scores one "
                         "action per step, not a chunk")
    optimizer = torch.optim.Adam(soul.model.policy_head.parameters(),
                                 lr=float(soul.cfg.train.policy_lr))
    saved_plan_samples = soul.cfg.model.plan_samples
    soul.cfg.model.plan_samples = 0  # sample from the policy; do not plan
    safety = MiniCraftSafetyController()
    history = []
    successes = steps_total = 0
    started = time.perf_counter()
    try:
        for index in range(episodes):
            seed = int(seeds[index % len(seeds)])
            env = MiniCraftEnv(seed=seed, max_ticks=max_ticks)
            obs = env.observe(include_grid=include_grid)
            soul.reset_state()
            soul.set_goal(np.zeros(soul.cfg.model.goal_dim, np.float32))
            rows = []
            steps = 0
            success = False
            while not env.done and steps < max_steps:
                # The observation vector is only needed when the head reads it;
                # encoding it once matches what `act` feeds the head.
                row_obs = None
                if soul.model.policy_head.obs_dim:
                    enc = soul._encode_observation(obs)
                    row_obs = np.concatenate(
                        [enc["values"], enc["mask"], enc["text"]], axis=0)
                action = int(np.argmax(soul.act(obs, deterministic=False)))
                # `act` runs under no_grad; keep the exact state it used.
                h = soul._h.detach()
                z = soul._z.detach()
                goal = torch.as_tensor(soul._goal, device=soul.device)
                decision = safety.filter(obs, action)
                applied = int(decision.applied_action)
                next_obs, reward, done, info = env.step(applied)
                steps += 1
                rows.append((h, z, goal, applied, float(reward), row_obs))
                onehot = np.eye(ACTIONS, dtype=np.float32)[applied]
                soul.observe(next_obs, onehot, float(reward), bool(done),
                             applied_action=onehot, record=False)
                obs = next_obs
                success = bool(info.get("task_success", {}).get(task, False))
                if success:
                    break
            if not rows:  # env can already be done at t=0
                continue
            returns = []
            running = 0.0
            for _, _, _, _, reward, _ in reversed(rows):
                running = reward + gamma * running
                returns.append(running)
            returns.reverse()
            ret = np.asarray(returns, dtype=np.float64)
            advantage = ret - ret.mean()
            scale = ret.std()
            if scale > 1e-8:
                advantage = advantage / scale
            optimizer.zero_grad(set_to_none=True)
            h_all = torch.cat([row[0] for row in rows], dim=0)
            z_all = torch.cat([row[1] for row in rows], dim=0)
            goal_all = torch.cat([row[2] for row in rows], dim=0)
            acts = torch.as_tensor([row[3] for row in rows], device=soul.device)
            obs_all = None
            if soul.model.policy_head.obs_dim:
                obs_all = torch.as_tensor(
                    np.stack([row[5] for row in rows]), device=soul.device)
            _, _, logits = soul.model.policy_head(h_all, z_all, goal_all,
                                                  obs_all)
            logp = -torch.nn.functional.cross_entropy(
                logits, acts, reduction="none")
            loss = -(logp * torch.as_tensor(
                advantage, dtype=torch.float32, device=soul.device)).mean()
            loss.backward()
            optimizer.step()
            history.append(float(loss.item()))
            steps_total += steps
            successes += int(success)
            if index % 100 == 0 or index == episodes - 1:
                print(f"[rl] {index + 1}/{episodes} steps={steps_total} "
                      f"success={successes} loss={history[-1]:.3f} "
                      f"{time.perf_counter() - started:.0f}s", flush=True)
    finally:
        soul.cfg.model.plan_samples = saved_plan_samples
    return {
        "episodes": episodes,
        "steps": steps_total,
        "policy_success": successes / episodes,
        "loss_first20_mean": float(np.mean(history[:20])) if history else float("nan"),
        "loss_last20_mean": float(np.mean(history[-20:])) if history else float("nan"),
        "gamma": gamma,
        "wall_seconds": time.perf_counter() - started,
    }


def run_episode(soul, arm: str, seed: int, max_ticks: int,
                expert=None, task: str = TASK, include_grid: bool = False) -> dict:
    env = MiniCraftEnv(seed=int(seed), max_ticks=max_ticks)
    safety = MiniCraftSafetyController()
    rng = np.random.default_rng(int(seed) * 7919 + 17)
    obs = env.observe(include_grid=include_grid)
    if arm == "brain":
        soul.reset_state()
        soul.set_goal(np.zeros(soul.cfg.model.goal_dim, np.float32))
    total_reward = 0.0
    blocks = 0
    steps = 0
    success = False
    info = {}
    while not env.done:
        if arm == "random":
            action = int(rng.integers(0, ACTIONS))
        elif arm == "expert":
            action = int(expert.expert_action(obs, env))
        elif arm == "brain":
            vector = soul.act(obs, deterministic=True)
            action = int(np.argmax(vector))
        else:
            raise ValueError(f"unknown arm: {arm}")
        decision = safety.filter(obs, action)
        applied = int(decision.applied_action)
        blocks += int(decision.blocked)
        next_obs, reward, done, info = env.step(applied)
        total_reward += float(reward)
        steps += 1
        success = bool(info.get("task_success", {}).get(task, False))
        if arm == "brain":
            onehot = np.eye(ACTIONS, dtype=np.float32)[applied]
            soul.observe(next_obs, onehot, float(reward), done,
                         record=False)
        obs = next_obs
        # All arms stop at the first success so the reward comparison covers
        # the same pre-success window instead of post-task wandering.
        if success:
            break
    return {
        "seed": int(seed),
        "success": success,
        "reward": total_reward,
        "wood": int(env.inventory["wood"]),
        "target": int(env.inventory[TARGET_ITEM[task]]),
        "steps": steps,
        "death": bool(info.get("death", False)),
        "safety_blocks": blocks,
    }


def bootstrap_lower(diff, draws: int = 2000) -> float:
    """Paired bootstrap 95% lower bound, fixed project recipe."""
    diff = np.asarray(diff, dtype=np.float64)
    rng = np.random.default_rng(7)
    idx = rng.integers(0, diff.size, size=(draws, diff.size))
    means = diff[idx].mean(axis=1)
    means.sort()
    return float(means[49])


def compare(name: str, base: list[dict], variant: list[dict]) -> dict:
    out = {"name": name}
    for key in ("success", "reward", "wood", "target"):
        # Older evidence files predate the task-specific `target` field.
        if key not in base[0] or key not in variant[0]:
            continue
        a = np.asarray([row[key] for row in base], dtype=np.float64)
        b = np.asarray([row[key] for row in variant], dtype=np.float64)
        diff = b - a
        out[key] = {
            "base_mean": float(a.mean()),
            "variant_mean": float(b.mean()),
            "paired_mean_diff": float(diff.mean()),
            "bootstrap_lower_95": bootstrap_lower(diff),
            "wins": int((diff > 0).sum()),
            "n": int(diff.size),
        }
    out["base"] = base
    out["variant"] = variant
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-seed-start", type=int, default=0)
    ap.add_argument("--train-seed-count", type=int, default=240)
    ap.add_argument("--task", default=TASK, choices=sorted(TARGET_ITEM),
                    help="MiniCraft benchmark task (default T_wood)")
    ap.add_argument("--eval-seed-start", type=int, required=True,
                    help="fresh, pre-registered dev block start (1000..1999)")
    ap.add_argument("--eval-seed-count", type=int, default=20)
    ap.add_argument("--updates", type=int, default=3000)
    ap.add_argument("--dagger-rounds", type=int, default=0)
    ap.add_argument("--dagger-episodes", type=int, default=150)
    ap.add_argument("--dagger-max-steps", type=int, default=120)
    ap.add_argument("--dagger-seed-start", type=int, default=400)
    ap.add_argument("--dagger-updates", type=int, default=1500)
    ap.add_argument("--stage1-task", default=None, choices=sorted(TARGET_ITEM),
                    help="optional curriculum stage before --task (e.g. T_wood)")
    ap.add_argument("--stage1-updates", type=int, default=0,
                    help="updates for stage1 (default 0 = skip)")
    ap.add_argument("--max-ticks", type=int, default=300)
    ap.add_argument("--seq-len", type=int, default=6)
    ap.add_argument("--hidden-dim", type=int, default=64)
    ap.add_argument("--latent-dim", type=int, default=16)
    ap.add_argument("--bc-weight", type=float, default=1.0)
    ap.add_argument("--bc-chunk", type=int, default=1)
    ap.add_argument("--w-policy", type=float, default=0.0)
    ap.add_argument("--w-value", type=float, default=0.0)
    ap.add_argument("--entropy-weight", type=float, default=0.0)
    ap.add_argument("--patch-conv", action="store_true",
                    help="add a 3x3 spatial conv branch over the 7x7 patch "
                         "(opt-in; default off)")
    ap.add_argument("--policy-obs", action="store_true",
                    help="give the policy head the encoded observation too")
    ap.add_argument("--obs-grid", action="store_true",
                    help="opt-in: add 7x7x3 structured obs_grid to observations")
    ap.add_argument("--policy-lr", type=float, default=1e-3)
    ap.add_argument("--rl-episodes", type=int, default=0,
                    help="real-env REINFORCE episodes after BC (0 = off)")
    ap.add_argument("--rl-max-steps", type=int, default=120)
    ap.add_argument("--rl-gamma", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="results/minicraft_brain_control.json")
    args = ap.parse_args()

    if not 0 <= args.train_seed_start + args.train_seed_count - 1 <= 999:
        ap.error("train seeds must stay in 0..999")
    if not 1000 <= args.eval_seed_start + args.eval_seed_count - 1 <= 1999:
        ap.error("eval seeds must stay in 1000..1999 (dev range)")
    if args.eval_seed_count < 2:
        ap.error("eval count must be at least 2 for a paired bootstrap")
    if args.seq_len < 1:
        ap.error("seq-len must be positive")
    if args.dagger_rounds < 0:
        ap.error("dagger-rounds must be non-negative")
    if args.dagger_rounds and args.dagger_episodes < 1:
        ap.error("dagger-episodes must be positive when dagger is on")
    if args.dagger_rounds and args.dagger_updates < 1:
        ap.error("dagger-updates must be positive when dagger is on")
    if args.dagger_rounds and args.dagger_max_steps < 1:
        ap.error("dagger-max-steps must be positive when dagger is on")
    dagger_last = (args.dagger_seed_start + args.dagger_rounds
                   * args.dagger_episodes - 1)
    if args.dagger_rounds and not 0 <= dagger_last <= 999:
        ap.error("dagger seeds must stay in 0..999")
    if (args.stage1_task is None) != (args.stage1_updates == 0):
        ap.error("set both --stage1-task and --stage1-updates, or neither")
    if args.stage1_updates < 0:
        ap.error("stage1-updates must be non-negative")
    if args.stage1_task == args.task:
        ap.error("stage1-task must differ from --task")
    if args.rl_episodes < 0:
        ap.error("rl-episodes must be non-negative")
    if args.rl_episodes and args.rl_max_steps < 1:
        ap.error("rl-max-steps must be positive when rl-episodes is on")
    if not 0.0 < args.rl_gamma <= 1.0:
        ap.error("rl-gamma must be in (0, 1]")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = build_cfg(hidden_dim=args.hidden_dim, latent_dim=args.latent_dim,
                    seq_len=args.seq_len, seed=args.seed,
                    bc_weight=args.bc_weight, bc_chunk=args.bc_chunk,
                    policy_lr=args.policy_lr,
                    w_policy=args.w_policy, w_value=args.w_value,
                    entropy_weight=args.entropy_weight,
                    device=args.device,
                    patch_conv=args.patch_conv,
                    policy_obs=args.policy_obs)
    soul = Soul(cfg)

    train_seeds = list(range(args.train_seed_start,
                             args.train_seed_start + args.train_seed_count))
    eval_seeds = list(range(args.eval_seed_start,
                            args.eval_seed_start + args.eval_seed_count))

    started = time.perf_counter()
    stage1 = None
    if args.stage1_task:
        s1_traj = collect_expert(soul, train_seeds, max_ticks=args.max_ticks,
                                 task=args.stage1_task, include_grid=args.obs_grid)
        s1_collected = sum(len(t["rows"]) for t in s1_traj)
        s1_success = float(np.mean([t["success"] for t in s1_traj]))
        print(f"[collect stage1 {args.stage1_task}] {len(s1_traj)} episodes, "
              f"{s1_collected} transitions, expert success {s1_success:.2f}",
              flush=True)
    else:
        s1_traj = []

    trajectories = collect_expert(soul, train_seeds, max_ticks=args.max_ticks,
                                  task=args.task, include_grid=args.obs_grid)
    collected = sum(len(t["rows"]) for t in trajectories)
    expert_train_success = float(np.mean([t["success"] for t in trajectories]))
    print(f"[collect {args.task}] {len(trajectories)} episodes, {collected} transitions, "
          f"expert success {expert_train_success:.2f}", flush=True)

    soul.enc.freeze_schema()
    if s1_traj:
        s1_added, s1_skipped = episodes_from_trajectories(soul, s1_traj)
        if s1_added < cfg.train.batch_size:
            cfg.train.batch_size = max(1, s1_added)
        print(f"[replay stage1] {s1_added} episodes (skipped {s1_skipped})",
              flush=True)
        stage1_train = train(soul, args.stage1_updates)
        stage1 = {
            "task": args.stage1_task,
            "episodes": len(s1_traj),
            "transitions": s1_collected,
            "expert_train_success": s1_success,
            "episodes_added": s1_added,
            "episodes_skipped": s1_skipped,
            "updates": args.stage1_updates,
            "training": stage1_train,
        }
    added, skipped = episodes_from_trajectories(soul, trajectories)
    expert_added, expert_skipped = added, skipped
    if not added:
        raise RuntimeError("no collected episode is long enough for a window")
    if added < cfg.train.batch_size:
        # Tiny smoke runs can have fewer usable episodes than the batch. Keep
        # the run valid instead of silently returning None from `learn`.
        cfg.train.batch_size = max(1, added)
    print(f"[replay] {added} episodes (skipped {skipped})", flush=True)

    trained = train(soul, args.updates)

    rl = None
    if args.rl_episodes:
        rl = train_real_rl(soul, train_seeds, episodes=args.rl_episodes,
                           max_ticks=args.max_ticks,
                           max_steps=args.rl_max_steps, task=args.task,
                           gamma=args.rl_gamma, include_grid=args.obs_grid)
        print(f"[rl] {rl['episodes']} episodes, {rl['steps']} real env steps, "
              f"policy success {rl['policy_success']:.2f}", flush=True)

    dagger_rounds = []
    dagger_action_counts = [0] * ACTIONS
    for round_index in range(args.dagger_rounds):
        start = args.dagger_seed_start + round_index * args.dagger_episodes
        seeds = range(start, start + args.dagger_episodes)
        rolled = collect_dagger(soul, seeds, max_ticks=args.max_ticks,
                                max_steps=args.dagger_max_steps,
                                task=args.task, include_grid=args.obs_grid)
        added, skipped = episodes_from_trajectories(
            soul, rolled["trajectories"])
        for action, count in enumerate(rolled["label_counts"]):
            dagger_action_counts[action] += int(count)
        round_train = train(soul, args.dagger_updates)
        row = {
            "round": round_index + 1,
            "seeds": [int(seeds[0]), int(seeds[-1])],
            "episodes": len(rolled["trajectories"]),
            "transitions": sum(len(t["rows"])
                               for t in rolled["trajectories"]),
            "policy_success": float(np.mean(
                [t["success"] for t in rolled["trajectories"]])),
            "episodes_added": added,
            "episodes_skipped": skipped,
            "expert_label_counts": [int(c) for c in
                                    rolled["label_counts"]],
            "training": round_train,
        }
        dagger_rounds.append(row)
        print(f"[dagger] round {round_index + 1}: {row['transitions']} "
              f"labelled transitions, added {added} (skipped {skipped}), "
              f"bc {round_train['bc_last20_mean']:.3f}", flush=True)

    expert = MiniCraftExpert(args.task)
    arms = {"random": [], "expert": [], "brain": []}
    for seed in eval_seeds:
        for arm in arms:
            arms[arm].append(run_episode(
                soul, arm, seed, args.max_ticks, expert=expert,
                task=args.task, include_grid=args.obs_grid))
        last = arms["brain"][-1]
        print(f"[eval] seed {seed}: brain success={last['success']} "
              f"reward={last['reward']:.2f} wood={last['wood']} "
              f"target={last['target']}", flush=True)

    brain_vs_random = compare("brain_vs_random", arms["random"], arms["brain"])
    expert_vs_random = compare("expert_vs_random", arms["random"], arms["expert"])
    brain_vs_expert = compare("brain_vs_expert", arms["expert"], arms["brain"])
    primary = brain_vs_random["success"]
    secondary = brain_vs_random["reward"]
    if primary["bootstrap_lower_95"] > 0:
        verdict = "PASS"
    elif secondary["bootstrap_lower_95"] > 0:
        verdict = "PARTIAL"
    else:
        verdict = "FAIL"

    report = {
        "schema_version": 1,
        "kind": "minicraft_brain_control",
        "status": "EXPLORATORY_SINGLE_TRAIN_SEED",
        "verdict": verdict,
        "protocol": {
            "task": args.task,
            "target_item": TARGET_ITEM[args.task],
            "train_seeds": train_seeds,
            "eval_seeds": eval_seeds,
            "stage1_task": args.stage1_task,
            "stage1_updates": args.stage1_updates,
            "max_ticks": args.max_ticks,
            "seq_len": args.seq_len,
            "updates": args.updates,
            "bc_weight": args.bc_weight,
            "bc_chunk": args.bc_chunk,
            "policy_obs": bool(args.policy_obs),
            "policy_obs_input": ("encoded obs (values+mask+text) concatenated "
                                 "to (h, z, goal); imagined steps use zeros"
                                 if args.policy_obs else "off"),
            "obs_grid": bool(args.obs_grid),
            "obs_grid_note": ("7x7x3 structured local grid (tile/player/mob) added to obs; opt-in"
                              if args.obs_grid else "off"),
            "w_policy": args.w_policy,
            "w_value": args.w_value,
            "entropy_weight": args.entropy_weight,
            "policy_lr": args.policy_lr,
            "rl_episodes": args.rl_episodes,
            "rl_max_steps": args.rl_max_steps,
            "rl_gamma": args.rl_gamma,
            "rl_policy": "on-policy REINFORCE on real env steps after BC; "
                         "policy head only, frozen encoder/dynamics, sampling",
            "control": "policy argmax, deterministic, no planner",
            "data_policy": "privileged %s expert, stop at first success, "
                           "no padding" % args.task,
            "eval_policy": "all arms stop at first success",
            "bootstrap": "rng=7, 2000 draws, sorted lower index 49",
            "primary_gate": "brain_vs_random success lower > 0",
            "key_secondary": "dagger brain vs BC-only brain on the same block, "
                             "success lower > 0 (paired offline from both JSONs)",
            "dagger_rounds": args.dagger_rounds,
            "dagger_episodes": args.dagger_episodes,
            "dagger_max_steps": args.dagger_max_steps,
            "dagger_seed_start": args.dagger_seed_start,
            "dagger_updates": args.dagger_updates,
        },
        "collection": {
            "episodes": len(trajectories),
            "transitions": collected,
            "expert_train_success": expert_train_success,
            "episodes_added": expert_added,
            "episodes_skipped": expert_skipped,
        },
        "stage1": stage1,
        "training": trained,
        "rl": rl,
        "dagger": {
            "rounds": dagger_rounds,
            "expert_label_action_counts": dagger_action_counts,
        },
        "comparisons": {
            "brain_vs_random": brain_vs_random,
            "expert_vs_random": expert_vs_random,
            "brain_vs_expert": brain_vs_expert,
        },
        "wall_seconds": time.perf_counter() - started,
        "config": cfg.to_dict(),
        "limits": [
            "Imitation of a privileged full-map expert by a local 7x7 observer.",
            "Single training seed; dev seeds become seen after this run.",
            ("BC-only baseline; not autonomous RL."
             if not args.rl_episodes else
             "Policy-head-only REINFORCE on real steps; not an autonomy claim."),
            "Not a skill-promotion or compute claim.",
        ] + ([
            "DAgger labels come from the same privileged expert; the policy "
            "still only observes a 7x7 patch and has no map memory.",
        ] if args.dagger_rounds else []) + ([
            "Real-env REINFORCE updates only the policy head on true returns; "
            "encoder and dynamics stay frozen, exploration is single-seed, "
            "and the reward is the env's sparse task reward.",
        ] if args.rl_episodes else []),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False,
                              allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "verdict": verdict,
        "brain_vs_random": {
            key: brain_vs_random[key] for key in ("success", "reward", "wood")
        },
    }, indent=2), flush=True)
    print(f"[done] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
