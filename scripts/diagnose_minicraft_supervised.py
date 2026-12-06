"""Is T_wood learnable from the 7x7 view by a Markov policy at all?

Diagnostic only: no Soul model, no default change. A small MLP is trained on
the same privileged expert labels used by the behaviour-cloning experiment,
with two state sources:

* expert demonstrations (seeds 0-399, short and always near a tree);
* expert-labelled random-walk states (seeds 400-799, capped at --walk-steps),
  which cover states far from a tree.

This separates two explanations for the weak Soul policy:

* if the MLP reaches a clearly positive success rate on a fresh block, the
  information and data are sufficient and the bottleneck is Soul's
  BC/window/recurrent pipeline;
* if it does not, a 7x7 Markov policy is insufficient and the task needs
  memory or exploration, not more cloning of the same observations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from minicraft import MiniCraftEnv, MiniCraftExpert, MiniCraftSafetyController

TASK = "T_wood"
ACTIONS = 9


def features(obs) -> np.ndarray:
    patch = np.asarray(obs["patch"], dtype=np.float32).reshape(-1) / 6.0
    facing = np.zeros(4, np.float32)
    facing[int(obs["self"]["facing"])] = 1.0
    extra = np.array([
        obs["inv"]["wood"] / 5.0,
        obs["self"]["food"] / 10.0,
        obs["self"]["health"] / 10.0,
    ], np.float32)
    return np.concatenate([patch, facing, extra])


def collect_labels(policy: str, seeds, max_steps: int, cap_steps: int):
    expert = MiniCraftExpert(TASK)
    safety = MiniCraftSafetyController()
    xs, ys = [], []
    for seed in seeds:
        env = MiniCraftEnv(seed=int(seed))
        obs = env.observe()
        rng = np.random.default_rng(int(seed) * 7919 + 17)
        for step in range(max_steps):
            label = int(safety.filter(
                obs, expert.expert_action(obs, env)).applied_action)
            xs.append(features(obs))
            ys.append(label)
            if policy == "expert":
                action = label
            elif policy == "random":
                action = int(rng.integers(0, ACTIONS))
            else:
                raise ValueError(policy)
            obs, _reward, done, info = env.step(action)
            if done or info["task_success"][TASK] or step + 1 >= cap_steps:
                break
    return np.stack(xs), np.asarray(ys, dtype=np.int64)


def train_mlp(x, y, *, hidden=128, steps=1500, batch=256, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(x.shape[1], hidden), nn.ReLU(),
                          nn.Linear(hidden, ACTIONS))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    x_t = torch.as_tensor(x)
    y_t = torch.as_tensor(y)
    rng = np.random.default_rng(seed)
    loss = None
    for _ in range(steps):
        idx = torch.as_tensor(rng.integers(0, len(x), size=batch))
        loss = nn.functional.cross_entropy(model(x_t[idx]), y_t[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model, float(loss)


def accuracy(model, x, y) -> float:
    with torch.no_grad():
        pred = model(torch.as_tensor(x)).argmax(1).numpy()
    return float((pred == y).mean())


def run_episode(model, seed: int, *, random_arm: bool, max_ticks=300) -> dict:
    env = MiniCraftEnv(seed=int(seed), max_ticks=max_ticks)
    safety = MiniCraftSafetyController()
    rng = np.random.default_rng(int(seed) * 7919 + 17)
    obs = env.observe()
    total = 0.0
    steps = 0
    success = False
    info = {}
    while not env.done:
        if random_arm:
            action = int(rng.integers(0, ACTIONS))
        else:
            with torch.no_grad():
                action = int(model(torch.as_tensor(features(obs))[None])
                             .argmax(1).item())
        applied = int(safety.filter(obs, action).applied_action)
        obs, reward, done, info = env.step(applied)
        total += float(reward)
        steps += 1
        success = bool(info["task_success"][TASK])
        if success:
            break
    return {"seed": int(seed), "success": success, "reward": total,
            "wood": int(env.inventory["wood"]), "steps": steps,
            "death": bool(info.get("death", False))}


def bootstrap_lower(diff, draws=2000) -> float:
    diff = np.asarray(diff, np.float64)
    rng = np.random.default_rng(7)
    idx = rng.integers(0, diff.size, size=(draws, diff.size))
    return float(np.sort(diff[idx].mean(1))[49])


def compare(name, base, variant):
    out = {"name": name}
    for key in ("success", "reward", "wood"):
        a = np.asarray([r[key] for r in base], np.float64)
        b = np.asarray([r[key] for r in variant], np.float64)
        diff = b - a
        out[key] = {"base_mean": float(a.mean()),
                    "variant_mean": float(b.mean()),
                    "paired_mean_diff": float(diff.mean()),
                    "bootstrap_lower_95": bootstrap_lower(diff),
                    "wins": int((diff > 0).sum()), "n": int(diff.size)}
    out["base"] = base
    out["variant"] = variant
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--expert-seed-count", type=int, default=400)
    ap.add_argument("--walk-seed-start", type=int, default=400)
    ap.add_argument("--walk-seed-count", type=int, default=400)
    ap.add_argument("--walk-steps", type=int, default=40)
    ap.add_argument("--eval-seed-start", type=int, default=1280)
    ap.add_argument("--eval-seed-count", type=int, default=20)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/minicraft_supervised_ceiling.json")
    args = ap.parse_args()
    if not 1000 <= args.eval_seed_start + args.eval_seed_count - 1 <= 1999:
        ap.error("eval seeds must stay in 1000..1999 (dev range)")

    expert_x, expert_y = collect_labels(
        "expert", range(args.expert_seed_count), args.walk_steps + 40,
        args.walk_steps + 40)
    walk_x, walk_y = collect_labels(
        "random", range(args.walk_seed_start,
                        args.walk_seed_start + args.walk_seed_count),
        args.walk_steps, args.walk_steps)
    x = np.concatenate([expert_x, walk_x])
    y = np.concatenate([expert_y, walk_y])
    print(f"[data] expert {len(expert_x)} + walk {len(walk_x)} = {len(x)}",
          flush=True)
    print("[data] label counts", np.bincount(y, minlength=ACTIONS).tolist(),
          flush=True)

    model, loss = train_mlp(x, y, hidden=args.hidden, steps=args.steps,
                            seed=args.seed)
    held_x, held_y = collect_labels("expert", range(900, 1000), 60, 60)
    walk_held_x, walk_held_y = collect_labels(
        "random", range(900, 1000), args.walk_steps, args.walk_steps)
    print(f"[train] final loss {loss:.3f} | expert-state accuracy "
          f"{accuracy(model, held_x, held_y):.3f} | walk-state accuracy "
          f"{accuracy(model, walk_held_x, walk_held_y):.3f}", flush=True)

    seeds = range(args.eval_seed_start,
                  args.eval_seed_start + args.eval_seed_count)
    random_rows = [run_episode(model, s, random_arm=True) for s in seeds]
    mlp_rows = [run_episode(model, s, random_arm=False) for s in seeds]
    for row in mlp_rows:
        print(f"[eval] seed {row['seed']}: success={row['success']} "
              f"reward={row['reward']:.2f} wood={row['wood']}", flush=True)

    report = {
        "kind": "minicraft_supervised_ceiling",
        "task": TASK,
        "status": "DIAGNOSTIC_ONLY",
        "protocol": {
            "data": "expert demos (0-399) + expert-labelled random walk "
                    f"({args.walk_seed_start}-{args.walk_seed_start + args.walk_seed_count - 1}, "
                    f"cap {args.walk_steps})",
            "model": f"MLP {args.hidden} ReLU, {args.steps} Adam steps",
            "eval_seeds": list(seeds),
            "control": "policy argmax, no planner, safety filter on all arms",
            "bootstrap": "rng=7, 2000 draws, sorted lower index 49",
        },
        "data": {"train_states": int(len(x)),
                 "label_counts": np.bincount(y, minlength=ACTIONS).tolist()},
        "train": {"final_loss": loss},
        "accuracy": {
            "expert_states": accuracy(model, held_x, held_y),
            "walk_states": accuracy(model, walk_held_x, walk_held_y),
            "majority_baseline": float(np.bincount(y).max() / len(y)),
        },
        "comparisons": {
            "mlp_vs_random": compare("mlp_vs_random", random_rows, mlp_rows)},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report["comparisons"]["mlp_vs_random"][k]
                      for k in ("success", "reward", "wood")}, indent=2),
          flush=True)
    print(f"[done] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
