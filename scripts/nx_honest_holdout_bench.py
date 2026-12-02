import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from minicraft.env import MiniCraftEnv
from soul.config import Config
from soul.soul import Soul


def emit(obj):
    line = json.dumps(obj)
    print(line, flush=True)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as stream:
            stream.write("```json\n" + line + "\n```\n")


def make_cfg(overrides):
    cfg = Config(device="cpu")
    cfg.model.action_dim = 9
    cfg.model.discrete_dim = 9
    cfg.model.hidden_dim = 32
    cfg.model.latent_dim = 8
    cfg.model.goal_dim = 4
    cfg.model.plan_samples = 9
    cfg.model.action_repeat_penalty = 0.3
    cfg.train.batch_size = 4
    cfg.train.seq_len = 8
    cfg.train.updates_per_batch = 2
    cfg.train.lr = 3e-4
    cfg.train.seed = 0
    for section, values in overrides.items():
        target = getattr(cfg, section)
        for key, value in values.items():
            setattr(target, key, value)
    return cfg


def rollout(soul, seed_start, seed_end, learn):
    totals = []
    for seed in range(seed_start, seed_end):
        env = MiniCraftEnv(seed=seed, max_ticks=100)
        obs = env.observe()
        total = 0.0
        for _ in range(100):
            action = int(np.argmax(soul.act(obs)))
            obs, reward, done, _info = env.step(action)
            total += reward
            soul.observe(obs, np.eye(9, dtype=np.float32)[action], reward, done,
                         record=learn)
            if learn:
                soul.learn()
            if done:
                break
        totals.append(total)
    return [round(float(v), 2) for v in totals]


def arm(variant, settings):
    learner = Soul(make_cfg(settings))
    train = rollout(learner, 0, 30, learn=True)
    learner.reset_state()
    holdout = rollout(learner, 30, 60, learn=False)
    emit({"phase": "train", "variant": variant, "mean_reward": round(float(np.mean(train)), 3), "returns": train})
    emit({"phase": "holdout", "variant": variant, "mean_reward": round(float(np.mean(holdout)), 3), "returns": holdout})


def main():
    raw = os.environ.get("NX_BENCH_ALTS")
    if raw:
        alts = json.loads(raw)
    else:
        alts = [{"name": os.environ.get("NX_BENCH_ALT_NAME", "alt"),
                 "settings": json.loads(os.environ.get("NX_BENCH_ALT_SETTINGS", "{}"))}]
    arm("base", {})
    for entry in alts:
        arm(entry["name"], entry["settings"])


main()
