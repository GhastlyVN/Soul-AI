"""Paired A/B: categorical latent (roadmap item M).

Base arm:    ``latent_kind="gaussian"``   (default, unchanged)
Variant arm: ``latent_kind="categorical"`` (grouped straight-through latent)

Both souls share identical weights (every parameter has the same shape), so the
only difference is how the latent is sampled and how the KL is measured.

Pre-registered protocol (docs/SOUL_ROADMAP.md):
  train seeds 2 and 3, 100 episodes, eval block 11300-11319.
  Primary gate: open-loop reconstruction loss improves at H=1 and does not
  worsen at H=20 (paired bootstrap 95% lower bound > 0 at both horizons).
  Guard: no train regression (last-20 train mean).
  Adopt only if BOTH seeds pass both horizons and the guard.

The gate metric is the trainer's own reconstruction loss (MSE on values +
0.5 BCE masks + 0.5 BCE texts), measured after rolling the prior forward with
the true actions. That is the codebase's "reconstruction NLL"; there is no
separate likelihood head.

Bootstrap uses the project recipe (rng seed 7, 2000 resamples, sorted 95%
lower index 49).

Eval seeds are pre-registered; pass --eval-seed-offset 11300 explicitly.
Smoke runs (2 episodes) may only use 10800-10801.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from soul.config import Config
from soul.demo import PendulumEnv
from soul.model import latent_mean
from soul.soul import Soul

from scripts.experiment_goal_conditioned import (
    bootstrap_lower_95, compare, evaluate as eval_policy, loss_means,
    train_pair)

RESERVED_EVAL_OFFSET = 11300
SMOKE_EVAL_OFFSET = 10800
HORIZONS = (1, 20)


def build_cfg(seed=0):
    # Identical to item G / soul/demo.py so results stay comparable.
    cfg = Config()
    cfg.model.hidden_dim = 64
    cfg.model.latent_dim = 16
    cfg.model.cat_classes = 4
    cfg.model.action_dim = 1
    cfg.model.discrete_dim = 0
    cfg.model.goal_dim = 4
    cfg.model.use_goal = True
    cfg.train.batch_size = 4
    cfg.train.seq_len = 16
    cfg.train.updates_per_batch = 1
    cfg.train.lr = 3e-4
    cfg.train.w_recon = 1.0
    cfg.train.w_kl = 0.5
    cfg.train.w_reward = 1.0
    cfg.train.w_policy = 0.5
    cfg.train.w_value = 0.5
    cfg.train.seed = seed
    cfg.device = 'cpu'
    return cfg


def make_souls(seed):
    """Base and variant with IDENTICAL weights; only latent_kind differs."""
    torch.manual_seed(seed)
    cfg_base = build_cfg(seed)
    cfg_base.model.latent_kind = 'gaussian'
    base = Soul(cfg_base)

    torch.manual_seed(seed)
    cfg_var = build_cfg(seed)
    cfg_var.model.latent_kind = 'categorical'
    variant = Soul(cfg_var)

    # Every parameter has the same shape/name, so the whole state can be shared.
    variant.model.load_state_dict(base.model.state_dict())
    for (name, a), (_, b) in zip(base.model.named_parameters(),
                                 variant.model.named_parameters()):
        assert torch.equal(a.data, b.data), name
    assert variant.model.latent_kind == 'categorical'
    assert base.model.latent_kind == 'gaussian'
    return base, variant


def build_eval_batch(soul, seeds, steps=40):
    """Fixed random-action episodes. Both arms score the exact same tensors."""
    values, masks, texts, actions = [], [], [], []
    for seed in seeds:
        env = PendulumEnv(seed=seed)
        rng = np.random.default_rng(seed)
        env.reset(rng)
        obs = env._obs()
        v, m, x, a = [], [], [], [np.zeros(soul.cfg.model.action_dim, np.float32)]
        for t in range(steps + 1):
            enc = soul._encode_observation(obs)
            v.append(enc['values'])
            m.append(enc['mask'])
            x.append(enc['text'])
            if t == steps:
                break
            act = rng.uniform(-1.0, 1.0,
                              size=(soul.cfg.model.action_dim,)).astype(np.float32)
            obs, _reward, _done, _info = env.step(act)
            a.append(act)
        values.append(np.stack(v))
        masks.append(np.stack(m))
        texts.append(np.stack(x))
        actions.append(np.stack(a))
    return {
        'values': np.stack(values), 'masks': np.stack(masks),
        'texts': np.stack(texts), 'actions': np.stack(actions),
        'valid': np.ones((len(seeds), steps), np.float32),
    }


@torch.no_grad()
def open_loop_recon(soul, batch, horizon):
    """Per-episode reconstruction loss after `horizon` prior steps."""
    dev = soul.device
    t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)
    values, masks, texts = t(batch['values']), t(batch['masks']), t(batch['texts'])
    actions = t(batch['actions'])
    obs_in = torch.cat([values, masks, texts], dim=-1)
    # Same per-feature weight the trainer uses.
    w = masks.mean(dim=(0, 1)).clamp(min=1.0 / max(1, masks.shape[-1]))

    q_mu, _ = soul.model.encoder(obs_in[:, 0])
    h, z = soul.model.dynamics.initial_state(values.shape[0], dev)
    h, _, _ = soul.model.dynamics.step(
        h, z, torch.zeros_like(actions[:, 0]))
    z = latent_mean(q_mu, soul.model.latent_kind, soul.model.cat_classes)
    for k in range(1, horizon + 1):
        h, mu, _ = soul.model.dynamics.step(h, z, actions[:, k])
        z = latent_mean(mu, soul.model.latent_kind, soul.model.cat_classes)

    dec = soul.model.decoder(h, z)
    num = (F.mse_loss(dec['obs'], values[:, horizon], reduction='none')
           * w).sum(-1)
    bce_mask = (F.binary_cross_entropy_with_logits(
        dec['mask_logits'], masks[:, horizon], reduction='none') * w).sum(-1)
    bce_text = F.binary_cross_entropy_with_logits(
        dec['text_logits'], texts[:, horizon], reduction='none').mean(-1)
    return (num + 0.5 * bce_mask + 0.5 * bce_text).cpu().numpy().tolist()


def compare_loss(name, baseline, variant):
    """Positive diff means the variant has the lower (better) loss."""
    diffs = np.asarray(baseline) - np.asarray(variant)
    return {
        'name': name,
        'base_mean': float(np.mean(baseline)),
        'variant_mean': float(np.mean(variant)),
        'paired_mean_improvement': float(diffs.mean()),
        'bootstrap_lower_95': bootstrap_lower_95(diffs),
        'paired_diff': diffs.tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-seed', type=int, required=True)
    ap.add_argument('--train-episodes', type=int, default=100)
    ap.add_argument('--eval-episodes', type=int, default=20)
    ap.add_argument('--eval-seed-offset', type=int, required=True)
    ap.add_argument('--checkpoint-dir', type=str, default='')
    ap.add_argument('--out', type=str, default='')
    args = ap.parse_args()

    if (args.eval_episodes > 2
            and args.eval_seed_offset != RESERVED_EVAL_OFFSET):
        raise SystemExit(
            f'item M eval block is locked to {RESERVED_EVAL_OFFSET}; '
            f'got offset {args.eval_seed_offset}')
    if args.eval_episodes <= 2 and args.eval_seed_offset != SMOKE_EVAL_OFFSET:
        raise SystemExit(
            f'smoke runs may only use the {SMOKE_EVAL_OFFSET} offset')

    t0 = time.time()
    seeds = [args.eval_seed_offset + i for i in range(args.eval_episodes)]

    print(f'[setup] paired categorical latent seed={args.train_seed} '
          f'eval={seeds[0]}..{seeds[-1]}', flush=True)
    base, variant = make_souls(args.train_seed)

    print('[train] Starting paired training...', flush=True)
    base_train, variant_train, base_losses, variant_losses = train_pair(
        (base, variant), args.train_episodes)

    batch = build_eval_batch(base, seeds, steps=max(HORIZONS) + 1)
    recon = {'base': {}, 'variant': {}, 'comparisons': []}
    for horizon in HORIZONS:
        b = open_loop_recon(base, batch, horizon)
        v = open_loop_recon(variant, batch, horizon)
        recon['base'][str(horizon)] = b
        recon['variant'][str(horizon)] = v
        recon['comparisons'].append(
            compare_loss(f'open-loop recon H={horizon} (base -> variant)',
                         b, v))
    for comp in recon['comparisons']:
        comp['gate_passed'] = comp['bootstrap_lower_95'] > 0

    print('[eval] Evaluating base policy...', flush=True)
    base_policy = eval_policy(base, seeds, deterministic=True)
    print('[eval] Evaluating variant policy...', flush=True)
    variant_policy = eval_policy(variant, seeds, deterministic=True)
    policy = compare('deterministic policy (base -> variant)',
                     base_policy, variant_policy)

    base_checkpoint = variant_checkpoint = ''
    if args.checkpoint_dir:
        out_dir = Path(args.checkpoint_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        base_checkpoint = str(
            out_dir / f'categorical_train{args.train_seed}_gaussian.pt')
        variant_checkpoint = str(
            out_dir / f'categorical_train{args.train_seed}_categorical.pt')
        base.save(base_checkpoint)
        variant.save(variant_checkpoint)
        print(f'[saved] {base_checkpoint} {variant_checkpoint}', flush=True)

    base_train_last20 = float(np.mean(base_train[-20:]))
    variant_train_last20 = float(np.mean(variant_train[-20:]))
    guard_ok = variant_train_last20 >= base_train_last20
    primary_passed = guard_ok and all(
        comp['gate_passed'] for comp in recon['comparisons'])

    payload = {
        'experiment': 'categorical_latent',
        'train_seed': args.train_seed,
        'latent_kind_variant': 'categorical',
        'latent_kind_base': 'gaussian',
        'cat_classes': build_cfg().model.cat_classes,
        'checkpoints': {'base': base_checkpoint,
                        'variant': variant_checkpoint},
        'train_episodes': args.train_episodes,
        'eval_episodes': args.eval_episodes,
        'eval_seed_offset': args.eval_seed_offset,
        'eval_seeds': seeds,
        'base_train_last20_mean': base_train_last20,
        'variant_train_last20_mean': variant_train_last20,
        'train_regression': variant_train_last20 - base_train_last20,
        'train_guard_passed': guard_ok,
        'base_train_last20_losses': loss_means(base_losses),
        'variant_train_last20_losses': loss_means(variant_losses),
        'open_loop': recon,
        'policy_comparison': policy,
        'primary_passed': primary_passed,
        'base_policy': base_policy,
        'variant_policy': variant_policy,
        'wall_seconds': round(time.time() - t0, 1),
    }
    print(json.dumps(payload, indent=2))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
