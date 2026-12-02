"""Score MiniCraft world-model predictions on dev seeds.

Uses a train-only checkpoint whose encoder schema was frozen during training.
Reports reality-anchored and open-loop multi-step prediction errors, persistence,
and an action-shuffle diagnostic. No threshold is applied and uncertainty is
explicitly unavailable.
"""

import argparse
import hashlib
import json
import os
import platform
import stat
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from minicraft import MiniCraftEnv, MiniCraftSafetyController
from soul.config import Config
from soul.safe_io import open_output
from soul.soul import Soul
from wm_api.soul_adapter import SoulAdapter


DEV_MIN, DEV_MAX = 1000, 1999
HORIZONS = (1, 5, 20, 100)


MAX_CHECKPOINT_BYTES = 256 * 1024 * 1024


def _checkpoint_identity(metadata):
    identity = (metadata.st_dev, metadata.st_ino, metadata.st_size, metadata.st_mtime_ns)
    if os.name == "nt":
        return identity
    return (*identity, metadata.st_ctime_ns)


def _checkpoint_is_link(metadata):
    reparse = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return stat.S_ISLNK(metadata.st_mode) or bool(getattr(metadata, "st_file_attributes", 0) & reparse)


def checkpoint_snapshot(path, expected_sha256):
    """Hash a bounded no-follow snapshot before the checkpoint is deserialized."""
    if not isinstance(expected_sha256, str):
        raise ValueError("expected checkpoint SHA-256 must be a string")
    expected = expected_sha256.strip().lower()
    if len(expected) != 64 or any(char not in "0123456789abcdef" for char in expected):
        raise ValueError("expected checkpoint SHA-256 must be 64 hexadecimal characters")
    path = Path(path)
    try:
        before = path.lstat()
    except OSError as error:
        raise ValueError(f"checkpoint is unavailable: {path}") from error
    if _checkpoint_is_link(before) or not stat.S_ISREG(before.st_mode):
        raise ValueError(f"checkpoint must be a regular non-symlink file: {path}")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise ValueError(f"checkpoint could not be opened safely: {path}: {error}") from error
    snapshot_path = None
    digest = hashlib.sha256()
    total = 0
    try:
        with os.fdopen(descriptor, "rb") as source:
            descriptor = None
            opened = os.fstat(source.fileno())
            if (_checkpoint_is_link(opened) or not stat.S_ISREG(opened.st_mode)
                    or _checkpoint_identity(opened) != _checkpoint_identity(before)):
                raise ValueError("checkpoint changed while it was being opened")
            after_open = path.lstat()
            if (_checkpoint_is_link(after_open) or not stat.S_ISREG(after_open.st_mode)
                    or _checkpoint_identity(after_open) != _checkpoint_identity(opened)):
                raise ValueError("checkpoint changed while it was being opened")
            if before.st_size <= 0 or before.st_size > MAX_CHECKPOINT_BYTES:
                raise ValueError(f"checkpoint exceeds the size limit ({MAX_CHECKPOINT_BYTES} bytes)")
            with tempfile.NamedTemporaryFile(mode="wb", prefix="soul-phase0-", suffix=".pt", delete=False) as snapshot:
                snapshot_path = Path(snapshot.name)
                while True:
                    chunk = source.read(min(1024 * 1024, MAX_CHECKPOINT_BYTES - total + 1))
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_CHECKPOINT_BYTES:
                        raise ValueError("checkpoint exceeds the size limit")
                    digest.update(chunk)
                    snapshot.write(chunk)
            after = os.fstat(source.fileno())
            path_after = path.lstat()
            if (total != before.st_size
                    or _checkpoint_identity(before) != _checkpoint_identity(after)
                    or _checkpoint_identity(after) != _checkpoint_identity(path_after)
                    or _checkpoint_is_link(path_after)
                    or not stat.S_ISREG(path_after.st_mode)):
                raise ValueError("checkpoint changed while its snapshot was created")
        actual = digest.hexdigest()
        if actual != expected:
            raise ValueError("checkpoint SHA-256 does not match the expected digest")
        return snapshot_path, actual
    except Exception:
        if snapshot_path is not None:
            snapshot_path.unlink(missing_ok=True)
        raise
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _feature_group(name: str) -> str:
    """Map a frozen observation path to its top-level MiniCraft feature group."""
    if name.startswith('self.'):
        return 'self'
    if name.startswith('inv.'):
        return 'inventory'
    if name.startswith('patch['):
        return 'local_map'
    if name.startswith('mobs['):
        return 'mobs'
    if name.startswith('events.'):
        return 'events'
    return 'other'


def _mean_present(values):
    present = [float(value) for value in values if value is not None]
    return float(np.mean(present)) if present else None


def score(checkpoint: str | Path, output: str | Path, seeds: list[int],
          episodes_per_seed: int = 1, max_ticks: int = 100,
          shuffle_repeats: int = 5,
          raw_output: str | Path = 'results/phase0_dev_predictions.jsonl',
          *, expected_checkpoint_sha256: str) -> dict:
    if not seeds or any(isinstance(seed, bool) or not isinstance(seed, (int, np.integer))
                        or not DEV_MIN <= int(seed) <= DEV_MAX
                        for seed in seeds):
        raise ValueError('Phase 0 scorer accepts dev seeds 1000..1999 only')
    if len(set(map(int, seeds))) != len(seeds):
        raise ValueError('dev seed list must not contain duplicates')
    if episodes_per_seed < 1 or max_ticks < 2 or shuffle_repeats < 1:
        raise ValueError('episodes/repeats must be positive and max_ticks >= 2')
    if max(int(seed) + episodes_per_seed - 1 for seed in seeds) > DEV_MAX:
        raise ValueError('derived episode seeds must remain in the dev range 1000..1999')
    environment_seeds = [int(seed) + episode_index
                         for seed in seeds
                         for episode_index in range(episodes_per_seed)]
    if len(set(environment_seeds)) != len(environment_seeds):
        raise ValueError('derived episode seeds overlap; choose non-overlapping seed ranges')

    snapshot, checkpoint_sha256 = checkpoint_snapshot(
        checkpoint, expected_checkpoint_sha256)
    try:
        saved = torch.load(snapshot, map_location='cpu', weights_only=False)
        provenance = saved.get('phase0_provenance')
        if not isinstance(provenance, dict) or provenance.get('schema_version') != 1:
            raise ValueError('checkpoint lacks Phase 0 train provenance')
        if provenance.get('status') != 'TRAIN_ONLY' or provenance.get('split') != 'train':
            raise ValueError('checkpoint provenance is not train-only')
        for key in ('collection_seeds', 'fit_seeds'):
            values = provenance.get(key)
            if (not isinstance(values, list) or not values
                    or any(isinstance(value, bool) or not isinstance(value, int)
                           or not 0 <= value <= 999 for value in values)
                    or values != sorted(set(values))):
                raise ValueError(f'checkpoint has invalid train-only {key} provenance')
        if not set(provenance['fit_seeds']).issubset(provenance['collection_seeds']):
            raise ValueError('checkpoint fit seeds are absent from collection seeds')
        for key in ('data_sha256', 'protocol_config_sha256'):
            value = provenance.get(key)
            if (not isinstance(value, str) or len(value) != 64
                    or any(char not in '0123456789abcdef' for char in value)):
                raise ValueError(f'checkpoint has invalid {key} provenance')
        cfg = Config.from_dict(saved['config'])
        if cfg.model.action_dim != 9 or cfg.model.discrete_dim != 9:
            raise ValueError('checkpoint must use MiniCraft nine-way discrete actions')
        cfg.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        soul = Soul(cfg, checkpoint=str(snapshot), trusted_checkpoint=True)
    
    finally:
        snapshot.unlink(missing_ok=True)
    adapter = SoulAdapter(soul)
    soul.model.eval()
    if not soul.enc.schema:
        raise ValueError('checkpoint encoder schema is empty; train checkpoint first')
    soul.enc.freeze_schema()

    feature_schema = sorted(soul.enc.schema.items(), key=lambda item: item[1])
    feature_names = {slot: name for name, slot in feature_schema
                     if slot < soul.cfg.obs.max_features}
    schema_hash = hashlib.sha256(
        json.dumps(feature_schema, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    ).hexdigest()
    numeric_indices: list[int] | None = None
    episodes = []
    raw_rows = []
    action_counts = np.zeros(9, dtype=np.int64)
    candidate_action_counts = np.zeros(9, dtype=np.int64)
    safety_block_count = 0
    safety = MiniCraftSafetyController()

    for seed in seeds:
        for episode_index in range(episodes_per_seed):
            env_seed = int(seed) + episode_index
            env = MiniCraftEnv(seed=env_seed,
                               max_ticks=max_ticks)
            obs = env.observe()
            targets, target_masks, target_texts, current_values, masks = [], [], [], [], []
            actions, candidate_actions, safety_decisions = [], [], []
            contexts = []
            local_feature_indices: list[int] | None = None
            live_h, live_z = soul.model.dynamics.initial_state(1, soul.device)
            previous_action = None
            action_rng = np.random.default_rng(env_seed)
            for _ in range(max_ticks):
                current = soul.enc.encode(obs)
                current_vec = np.concatenate(
                    [current['values'], current['mask'], current['text']]).astype(np.float32)
                if numeric_indices is None:
                    numeric_indices = sorted(
                        slot for slot in soul.enc.schema.values()
                        if slot < soul.cfg.obs.max_features)
                    local_feature_indices = numeric_indices
                candidate_action = int(action_rng.integers(0, 9))
                decision = safety.filter(obs, candidate_action)
                action = decision.applied_action
                candidate_action_counts[candidate_action] += 1
                action_counts[action] += 1
                safety_block_count += int(decision.blocked)
                next_obs, _, done, _ = env.step(action)
                next_encoded = soul.enc.encode(next_obs)
                target_vec = next_encoded['values'].astype(np.float32, copy=True)

                action_input = torch.as_tensor(
                    adapter._encode_action(action), device=soul.device
                ).unsqueeze(0)
                with torch.no_grad():
                    q_mu, _ = soul.model.encoder(torch.as_tensor(
                        current_vec, device=soul.device).unsqueeze(0))
                    if previous_action is not None:
                        live_h, _, _ = soul.model.dynamics.step(
                            live_h, live_z, previous_action)
                    live_z = q_mu
                    contexts.append((live_h.detach().clone(), live_z.detach().clone()))

                if local_feature_indices is None:
                    local_feature_indices = sorted(
                        slot for slot in soul.enc.schema.values()
                        if slot < soul.cfg.obs.max_features)
                targets.append(target_vec[:soul.cfg.obs.max_features])
                target_masks.append(next_encoded['mask'].copy())
                target_texts.append(next_encoded['text'].copy())
                current_values.append(current['values'].copy())
                masks.append(next_encoded['mask'].copy())
                actions.append(action)
                candidate_actions.append(candidate_action)
                safety_decisions.append(decision)
                previous_action = action_input
                obs = next_obs
                if done:
                    break

            target = np.asarray(targets, dtype=np.float32)
            target_mask = np.asarray(target_masks, dtype=np.float32)
            target_text = np.asarray(target_texts, dtype=np.float32)
            current_values = np.asarray(current_values, dtype=np.float32)
            mask = np.asarray(masks, dtype=np.float32)
            if numeric_indices is None:
                raise RuntimeError('no numeric observation fields found')
            idx = np.asarray([i for i in (local_feature_indices or [])
                              if i < target.shape[1]], dtype=np.int64)
            if idx.size == 0:
                raise ValueError('train-frozen encoder schema has no numeric fields')
            horizon_metrics = {}
            groups = {}
            for position, slot in enumerate(idx):
                name = feature_names.get(int(slot), f'feature_{slot}')
                groups.setdefault(_feature_group(name), []).append(position)
            for horizon in HORIZONS:
                model_errors, open_loop_errors, persistence_errors = [], [], []
                group_errors = {}
                feature_model_sum = np.zeros(len(idx), dtype=np.float64)
                feature_open_loop_sum = np.zeros(len(idx), dtype=np.float64)
                feature_persistence_sum = np.zeros(len(idx), dtype=np.float64)
                feature_counts = np.zeros(len(idx), dtype=np.int64)
                for start in range(max(0, len(actions) - horizon + 1)):
                    h_roll, z_roll = (contexts[start][0].clone(),
                                      contexts[start][1].clone())
                    open_loop_prediction = None
                    with torch.no_grad():
                        for offset in range(horizon):
                            action_input = torch.as_tensor(
                                adapter._encode_action(actions[start + offset]),
                                device=soul.device).unsqueeze(0)
                            h_roll, z_roll, _ = soul.model.dynamics.step(
                                h_roll, z_roll, action_input)
                            open_loop_prediction = soul.model.decoder(
                                h_roll, z_roll)['obs']
                    open_loop_prediction = open_loop_prediction.squeeze(0).cpu().numpy()
                    target_index = start + horizon - 1
                    weights = mask[target_index, idx]
                    denom = float(weights.sum())
                    if denom <= 0:
                        continue

                    # Reality-anchored rollout: after each intermediate real
                    # observation, update the latent with its posterior before
                    # applying the next action. The final observation remains
                    # held out as the prediction target.
                    h_anchor = contexts[start][0].clone()
                    z_anchor = contexts[start][1].clone()
                    anchored_prediction = None
                    with torch.no_grad():
                        for offset in range(horizon):
                            action_input = torch.as_tensor(
                                adapter._encode_action(actions[start + offset]),
                                device=soul.device).unsqueeze(0)
                            h_anchor, prior_mu, _ = soul.model.dynamics.step(
                                h_anchor, z_anchor, action_input)
                            if offset < horizon - 1:
                                observed = torch.as_tensor(
                                    np.concatenate([
                                        target[start + offset],
                                        target_mask[start + offset],
                                        target_text[start + offset],
                                    ]), dtype=torch.float32, device=soul.device
                                ).unsqueeze(0)
                                z_anchor, _ = soul.model.encoder(observed)
                            else:
                                anchored_prediction = soul.model.decoder(
                                    h_anchor, prior_mu)['obs']
                    anchored_prediction = anchored_prediction.squeeze(0).cpu().numpy()

                    model_errors.append(float(
                        (((anchored_prediction[idx] - target[target_index, idx]) ** 2)
                         * weights).sum() / denom))
                    open_loop_errors.append(float(
                        (((open_loop_prediction[idx] - target[target_index, idx]) ** 2)
                         * weights).sum() / denom))
                    persistence_errors.append(float(
                        (((current_values[start, idx] - target[target_index, idx]) ** 2)
                         * weights).sum() / denom))
                    feature_model_sum += ((anchored_prediction[idx] - target[target_index, idx]) ** 2) * weights
                    feature_open_loop_sum += ((open_loop_prediction[idx] - target[target_index, idx]) ** 2) * weights
                    feature_persistence_sum += np.square(
                        current_values[start, idx] - target[target_index, idx]) * weights
                    feature_counts += weights.astype(np.int64)
                    for group, positions in groups.items():
                        group_idx = np.asarray(positions, dtype=np.int64)
                        group_mask = weights[group_idx]
                        group_denom = float(group_mask.sum())
                        if group_denom <= 0:
                            continue
                        group_errors.setdefault(group, {
                            'anchored': [], 'open_loop': [], 'persistence': []})
                        group_errors[group]['anchored'].append(float(
                            (((anchored_prediction[idx[group_idx]] -
                               target[target_index, idx[group_idx]]) ** 2) *
                             group_mask).sum() / group_denom))
                        group_errors[group]['open_loop'].append(float(
                            (((open_loop_prediction[idx[group_idx]] -
                               target[target_index, idx[group_idx]]) ** 2) *
                             group_mask).sum() / group_denom))
                        group_errors[group]['persistence'].append(float(
                            (((current_values[start, idx[group_idx]] -
                               target[target_index, idx[group_idx]]) ** 2) *
                             group_mask).sum() / group_denom))
                    raw_rows.append({
                        'schema_version': 2, 'split': 'dev',
                        'seed': int(seed), 'environment_seed': env_seed,
                        'episode': episode_index, 'start_tick': start,
                        'horizon': horizon,
                        'metric_mode': 'reality_anchored_and_open_loop',
                        'actions': actions[start:start + horizon],
                        'candidate_actions': candidate_actions[start:start + horizon],
                        'feature_names': [feature_names.get(int(slot), f'feature_{slot}')
                                          for slot in idx],
                        'prediction': anchored_prediction[idx].astype(float).tolist(),
                        'open_loop_prediction': open_loop_prediction[idx].astype(float).tolist(),
                        'target': target[target_index, idx].astype(float).tolist(),
                        'persistence': current_values[start, idx].astype(float).tolist(),
                        'observed_mask': weights.astype(int).tolist(),
                    })
                horizon_metrics[str(horizon)] = {
                    'origins': len(model_errors),
                    'origins_without_observed_numeric_features': max(
                        0, max(0, len(actions) - horizon + 1) - len(model_errors)),
                    'model_mse': float(np.mean(model_errors)) if model_errors else None,
                    'anchored_model_mse': float(np.mean(model_errors)) if model_errors else None,
                    'open_loop_model_mse': float(np.mean(open_loop_errors)) if open_loop_errors else None,
                    'persistence_mse': (float(np.mean(persistence_errors))
                                        if persistence_errors else None),
                    'per_feature_group': {
                        group: {
                            'anchored_model_mse': float(np.mean(values['anchored'])),
                            'open_loop_model_mse': float(np.mean(values['open_loop'])),
                            'persistence_mse': float(np.mean(values['persistence'])),
                            'origins': len(values['anchored']),
                        }
                        for group, values in sorted(group_errors.items())
                    },
                    'per_feature': {
                        feature_names.get(int(slot), f'feature_{slot}'): {
                            'model_mse': (float(feature_model_sum[position] /
                                                feature_counts[position])
                                          if feature_counts[position] else None),
                            'anchored_model_mse': (float(feature_model_sum[position] /
                                                         feature_counts[position])
                                                   if feature_counts[position] else None),
                            'open_loop_model_mse': (float(feature_open_loop_sum[position] /
                                                          feature_counts[position])
                                                    if feature_counts[position] else None),
                            'persistence_mse': (float(feature_persistence_sum[position] /
                                                      feature_counts[position])
                                                if feature_counts[position] else None),
                            'observations': int(feature_counts[position]),
                        }
                        for position, slot in enumerate(idx)
                    },
                }
            weights = mask[:, idx]
            denom = weights.sum(axis=1)
            valid_rows = denom > 0
            safe_denom = np.where(valid_rows, denom, 1.0)
            rng = np.random.default_rng(int(seed) * 1009 + episode_index)
            shuffle_errors = []
            shuffled_actions = np.asarray(actions, dtype=np.int64)
            for _ in range(shuffle_repeats):
                permuted = shuffled_actions.copy()
                rng.shuffle(permuted)
                # Action-shuffle diagnostic is reported as a paired randomized
                # intervention in the same initial states, not as a baseline.
                alt_predictions = []
                for t, shuffled_action in enumerate(permuted):
                    act = torch.as_tensor(adapter._encode_action(int(shuffled_action)),
                                          device=soul.device).unsqueeze(0)
                    with torch.no_grad():
                        context_h, context_z = contexts[t]
                        h1, mu, _ = soul.model.dynamics.step(context_h, context_z, act)
                        alt_predictions.append(
                            soul.model.decoder(h1, mu)['obs'].squeeze(0).cpu().numpy())
                alt = np.asarray(alt_predictions, dtype=np.float32)
                per_step = (((alt[:, idx] - target[:, idx]) ** 2) * weights).sum(axis=1) / safe_denom
                if np.any(valid_rows):
                    shuffle_errors.append(float(per_step[valid_rows].mean()))

            episodes.append({
                'seed': int(seed), 'episode': episode_index,
                'environment_seed': env_seed,
                'transitions': int(len(target)),
                'horizons': horizon_metrics,
                'action_shuffle_mse_mean': (float(np.mean(shuffle_errors))
                                            if shuffle_errors else None),
                'action_shuffle_delta_vs_true': float(
                    np.mean(shuffle_errors) - horizon_metrics['1']['model_mse'])
                    if shuffle_errors and horizon_metrics['1']['model_mse'] is not None
                    else None,
                'action_shuffle_mse_samples': shuffle_errors,
                'candidate_action_counts': np.bincount(
                    candidate_actions, minlength=9).tolist(),
                'applied_action_counts': np.bincount(
                    actions, minlength=9).tolist(),
                'safety_blocks': int(sum(decision.blocked
                                         for decision in safety_decisions)),
            })

    git_revision = subprocess.run(
        ['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
        check=False).stdout.strip() or None
    git_status = subprocess.run(
        ['git', 'status', '--porcelain'], capture_output=True, text=True,
        check=False).stdout.strip()
    report = {
        'schema_version': 2,
        'kind': 'phase0_dev_score',
        'status': 'EXPLORATORY_NO_THRESHOLDS_LOCKED',
        'checkpoint': str(checkpoint),
        'checkpoint_sha256': checkpoint_sha256,
        'feature_schema_sha256': schema_hash,
        'unseen_feature_overflow': int(soul.enc.overflow),
        'unseen_feature_overflow_by_path': dict(sorted(
            soul.enc.overflow_by_path.items())),
        'split': 'dev', 'seeds': [int(seed) for seed in seeds],
        'code_revision': git_revision,
        'working_tree_dirty': bool(git_status),
        'working_tree_status_sha256': hashlib.sha256(
            git_status.encode('utf-8')).hexdigest() if git_status else None,
        'protocol_config_sha256': hashlib.sha256(
            Path('configs/phase0_protocol_draft.yaml').read_bytes()).hexdigest(),
        'environment_seeds': environment_seeds,
        'run_config': {
            'episodes_per_seed': episodes_per_seed,
            'max_ticks': max_ticks,
            'shuffle_repeats': shuffle_repeats,
            'horizons': list(HORIZONS),
            'candidate_policy': 'numpy.default_rng(environment_seed).integers(0, 9)',
            'safety_filter': 'MiniCraftSafetyController',
            'metric_aggregation': 'observed_features_then_origins_then_equal_episodes',
        },
        'source_sha256': {
            name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
            for name in ('scripts/phase0_score.py', 'soul/obs.py',
                         'soul/model.py', 'minicraft/env.py',
                         'minicraft/safety.py',
                         'configs/phase0_protocol_draft.yaml')
        },
        'runtime': {
            'python': platform.python_version(), 'torch': torch.__version__,
            'numpy': np.__version__, 'device': str(soul.device),
            'torch_threads': torch.get_num_threads(),
        },
        'action_counts': action_counts.tolist(),
        'candidate_action_counts': candidate_action_counts.tolist(),
        'applied_action_counts': action_counts.tolist(),
        'safety_blocks': safety_block_count,
        'raw_predictions_path': str(raw_output),
        'episodes': episodes,
        'equal_episode_mean': {
            'horizons': {
                horizon: {
                    metric: (float(np.mean([ep['horizons'][horizon][metric]
                                            for ep in episodes
                                            if ep['horizons'][horizon][metric] is not None]))
                             if any(ep['horizons'][horizon][metric] is not None
                                    for ep in episodes) else None)
                    for metric in ('model_mse', 'anchored_model_mse',
                                   'open_loop_model_mse', 'persistence_mse')
                }
                for horizon in map(str, HORIZONS)
            },
            'feature_groups': {
                horizon: {
                    group: {
                        metric: _mean_present(
                            ep['horizons'][horizon]['per_feature_group']
                            .get(group, {}).get(metric)
                            for ep in episodes)
                        for metric in ('anchored_model_mse',
                                       'open_loop_model_mse', 'persistence_mse')
                    }
                    for group in sorted({
                        group
                        for ep in episodes
                        for group in ep['horizons'][horizon]['per_feature_group']
                    })
                }
                for horizon in map(str, HORIZONS)
            },
            'action_shuffle_mse_mean': _mean_present(
                ep['action_shuffle_mse_mean'] for ep in episodes),
            'action_shuffle_delta_vs_true': _mean_present(
                ep['action_shuffle_delta_vs_true'] for ep in episodes),
        },
        'uncertainty': 'NOT_IMPLEMENTED',
        'limits': [
            'Structured-state prototype only; not pixel input or Dreamer 4.',
            'Anchored and open-loop prediction metrics are diagnostics and do not establish adaptive-compute gains.',
            'Action-shuffle is diagnostic and has not been independently calibrated.',
        ],
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = Path(raw_output)
    if raw_path.resolve() == path.resolve():
        raise ValueError('summary and raw prediction outputs must be different files')
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with open_output(raw_path, append=False) as raw_file:
        for row in raw_rows:
            raw_file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    report['raw_predictions_sha256'] = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    with open_output(path, append=False) as report_file:
        report_file.write(json.dumps(report, indent=2, ensure_ascii=False,
                                     allow_nan=False) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--checkpoint-sha256', required=True,
                        help='SHA-256 allowlist entry for --checkpoint')
    parser.add_argument('--output', default='results/phase0_dev_score.json')
    parser.add_argument('--raw-output', default='results/phase0_dev_predictions.jsonl')
    parser.add_argument('--seed-start', type=int, default=1000)
    parser.add_argument('--seed-count', type=int, default=10)
    parser.add_argument('--episodes-per-seed', type=int, default=1)
    parser.add_argument('--max-ticks', type=int, default=100)
    args = parser.parse_args()
    if args.seed_count < 1:
        parser.error('--seed-count must be positive')
    try:
        result = score(args.checkpoint, args.output,
                       list(range(args.seed_start, args.seed_start + args.seed_count)),
                       args.episodes_per_seed, args.max_ticks,
                       raw_output=args.raw_output,
                       expected_checkpoint_sha256=args.checkpoint_sha256)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result['equal_episode_mean'], indent=2))


if __name__ == '__main__':
    main()
