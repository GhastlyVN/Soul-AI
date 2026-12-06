"""How much of the T_wood expert action is determined by the 7x7 view?

No model is trained. The privileged expert labels states, and the script groups
states by what a local policy can actually observe (the 7x7 patch, facing, and
wood count). Within a group the best a patch-only policy can do is the majority
action, so the grouped majority rate is an empirical ceiling for that input.

Two state distributions are measured:

* ``expert``: states visited by the expert itself (the behaviour-cloning data,
  short and always near a tree).
* ``random``: states visited by a seeded random walk, capped at
  ``--max-steps``. This is closer to the states a weak policy reaches.

If the ``random`` ceiling is far below 1.0, the limit is missing information
(off-screen trees), not DAgger data volume or model capacity: a patch-only
policy cannot recover the expert action there even in principle.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from minicraft import MiniCraftEnv, MiniCraftExpert, MiniCraftSafetyController
from minicraft.env import TREE

TASK = "T_wood"


def nearest_tree_distance(env) -> int | None:
    ys, xs = np.where(env.grid == TREE)
    if not len(xs):
        return None
    return int(np.min(np.abs(xs - env.x) + np.abs(ys - env.y)))


def collect(policy: str, seeds, max_steps: int) -> list[dict]:
    expert = MiniCraftExpert(TASK)
    safety = MiniCraftSafetyController()
    rows = []
    for seed in seeds:
        env = MiniCraftEnv(seed=int(seed))
        obs = env.observe()
        rng = np.random.default_rng(int(seed) * 7919 + 17)
        for _ in range(max_steps):
            patch = np.asarray(obs["patch"], dtype=np.int64)
            wood = int(obs["inv"]["wood"])
            label = int(safety.filter(
                obs, expert.expert_action(obs, env)).applied_action)
            rows.append({
                "seed": int(seed),
                "patch": patch.tobytes(),
                "facing": int(obs["self"]["facing"]),
                "wood": min(wood, 5),
                "visible_tree": bool((patch == TREE).any()),
                "nearest_tree_distance": nearest_tree_distance(env),
                "action": label,
            })
            if policy == "expert":
                action = label
            elif policy == "random":
                action = int(rng.integers(0, 9))
            else:
                raise ValueError(f"unknown policy: {policy}")
            obs, _reward, done, info = env.step(action)
            if done or info["task_success"][TASK]:
                break
    return rows


def ceiling(rows: list[dict], with_context: bool) -> dict:
    groups: dict[tuple, Counter] = {}
    for row in rows:
        key = (row["patch"],)
        if with_context:
            key = (row["patch"], row["facing"], row["wood"])
        groups.setdefault(key, Counter())[row["action"]] += 1
    total = sum(sum(c.values()) for c in groups.values())
    majority = sum(max(c.values()) for c in groups.values())
    return {
        "inputs": "patch+facing+wood" if with_context else "patch",
        "group_count": len(groups),
        "majority_accuracy": majority / total if total else 0.0,
        "singleton_groups": sum(1 for c in groups.values()
                                if sum(c.values()) == 1),
    }


def summarize(rows: list[dict]) -> dict:
    actions = Counter(row["action"] for row in rows)
    visible = [row for row in rows if row["visible_tree"]]
    hidden = [row for row in rows if not row["visible_tree"]]
    hidden_moves = sum(1 for row in hidden if 1 <= row["action"] <= 4)
    distances = [row["nearest_tree_distance"] for row in hidden
                 if row["nearest_tree_distance"] is not None]
    return {
        "states": len(rows),
        "episodes": len({row["seed"] for row in rows}),
        "action_counts": {str(k): int(v) for k, v in sorted(actions.items())},
        "visible_tree_fraction": len(visible) / len(rows) if rows else 0.0,
        "hidden_tree_states": len(hidden),
        "hidden_tree_expert_moves": hidden_moves,
        "hidden_tree_move_fraction": (
            hidden_moves / len(hidden) if hidden else 0.0),
        "hidden_tree_distance_median": (
            float(np.median(distances)) if distances else None),
        "hidden_tree_distance_max": (
            int(max(distances)) if distances else None),
        "ceiling": [ceiling(rows, False), ceiling(rows, True)],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--seed-count", type=int, default=400)
    ap.add_argument("--max-steps", type=int, default=120)
    ap.add_argument("--out", default="results/minicraft_information.json")
    args = ap.parse_args()
    if not 0 <= args.seed_start + args.seed_count - 1 <= 999:
        ap.error("seeds must stay in 0..999")
    seeds = range(args.seed_start, args.seed_start + args.seed_count)

    report = {"kind": "minicraft_information_ceiling", "task": TASK,
              "seed_start": args.seed_start, "seed_count": args.seed_count,
              "max_steps": args.max_steps, "distributions": {}}
    for policy in ("expert", "random"):
        rows = collect(policy, seeds, args.max_steps)
        report["distributions"][policy] = summarize(rows)
        print(f"[{policy}] {report['distributions'][policy]}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[done] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
