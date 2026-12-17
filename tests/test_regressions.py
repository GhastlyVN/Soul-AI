import csv
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from soul.config import Config, ModelConfig
from soul.demo import PendulumEnv
from soul.obs import ObsEncoder
from soul.soul import Soul


class SoulRegressionTests(unittest.TestCase):
    def test_plan_elite_must_be_positive(self):
        # topk(..., 0) yields an empty elite set and silently poisons CEM with NaN.
        with self.assertRaisesRegex(ValueError, 'plan_elite'):
            ModelConfig(plan_elite=0)

    def test_observation_budgets_must_be_positive(self):
        from soul.config import ObsConfig

        with self.assertRaisesRegex(ValueError, 'max_features'):
            ObsConfig(max_features=0)
        with self.assertRaisesRegex(ValueError, 'max_features'):
            ObsConfig(max_features=1.5)
        with self.assertRaisesRegex(ValueError, 'text_buckets'):
            ObsConfig(text_buckets=0)
        with self.assertRaisesRegex(ValueError, 'text_buckets'):
            ObsConfig(text_buckets=True)

    def test_model_dimensions_and_planner_controls_are_validated(self):
        with self.assertRaisesRegex(ValueError, 'hidden_dim'):
            ModelConfig(hidden_dim=0)
        with self.assertRaisesRegex(ValueError, 'goal_dim'):
            ModelConfig(goal_dim=-1)
        with self.assertRaisesRegex(ValueError, 'goal_dim'):
            ModelConfig(goal_dim=1.5)
        with self.assertRaisesRegex(ValueError, 'goal_dim'):
            ModelConfig(goal_dim=True)
        with self.assertRaisesRegex(ValueError, 'use_goal'):
            ModelConfig(use_goal=1)
        with self.assertRaisesRegex(ValueError, 'plan_horizon'):
            ModelConfig(plan_horizon=0)
        with self.assertRaisesRegex(ValueError, 'plan_iters'):
            ModelConfig(plan_iters=-1)
        with self.assertRaisesRegex(ValueError, 'action_repeat_penalty'):
            ModelConfig(action_repeat_penalty=-0.1)
        with self.assertRaisesRegex(ValueError, 'action_repeat_penalty'):
            ModelConfig(action_repeat_penalty=float('nan'))
        with self.assertRaisesRegex(ValueError, 'action_dim'):
            ModelConfig(action_dim=1.5)
        with self.assertRaisesRegex(ValueError, 'latent_dim'):
            ModelConfig(latent_dim=2.5)
        with self.assertRaisesRegex(ValueError, 'discrete_dim'):
            ModelConfig(discrete_dim=0.5)
        with self.assertRaisesRegex(ValueError, 'plan_elite'):
            ModelConfig(plan_elite=True)

    def test_training_schedule_values_are_validated(self):
        from soul.config import TrainConfig

        with self.assertRaisesRegex(ValueError, 'batch_size'):
            TrainConfig(batch_size=0)
        with self.assertRaisesRegex(ValueError, 'seq_len'):
            TrainConfig(seq_len=0)
        with self.assertRaisesRegex(ValueError, 'updates_per_batch'):
            TrainConfig(updates_per_batch=0)
        with self.assertRaisesRegex(ValueError, 'imagine_horizon'):
            TrainConfig(imagine_horizon=0)
        with self.assertRaisesRegex(ValueError, 'warmup_updates'):
            TrainConfig(warmup_updates=-1)
        with self.assertRaisesRegex(ValueError, 'slow_posterior_updates'):
            TrainConfig(slow_posterior_updates=-1)
        with self.assertRaisesRegex(ValueError, 'seed'):
            TrainConfig(seed=-1)
        with self.assertRaisesRegex(ValueError, 'seed'):
            TrainConfig(seed=1.5)
        with self.assertRaisesRegex(ValueError, 'seed'):
            TrainConfig(seed=True)
        with self.assertRaisesRegex(ValueError, 'gamma'):
            TrainConfig(gamma=1.5)
        with self.assertRaisesRegex(ValueError, 'entropy_weight'):
            TrainConfig(entropy_weight=float('nan'))
        with self.assertRaisesRegex(ValueError, 'weight_decay'):
            TrainConfig(weight_decay=-0.1)
        with self.assertRaisesRegex(ValueError, 'grad_clip'):
            TrainConfig(grad_clip=0)

    def test_optimizer_and_loss_weights_are_validated(self):
        from soul.config import TrainConfig

        for name in ('lr', 'head_lr', 'policy_lr', 'latent_std_max'):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, name):
                    TrainConfig(**{name: 0.0})
        for name in ('w_recon', 'w_kl', 'kl_prior_weight', 'kl_post_weight',
                     'free_nats', 'w_reward', 'w_continue', 'w_action_effect',
                     'w_policy', 'w_value'):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, name):
                    TrainConfig(**{name: -0.1})
        with self.assertRaisesRegex(ValueError, 'posterior_mix'):
            TrainConfig(posterior_mix=1.1)
        with self.assertRaisesRegex(ValueError, 'posterior_mix'):
            TrainConfig(posterior_mix=float('nan'))
        with self.assertRaisesRegex(ValueError, 'normalize_advantage'):
            TrainConfig(normalize_advantage=1)
        with self.assertRaisesRegex(ValueError, 'replay_capacity'):
            TrainConfig(replay_capacity=0)

    def test_action_columns_keep_their_own_dimension(self):
        from soul.dataset import _to_action

        action = _to_action({'a1': '0.75'}, action_dim=3)
        np.testing.assert_allclose(
            action, np.array([0.0, 0.75, 0.0], dtype=np.float32))

    def test_time_feature_keeps_information_across_long_horizon(self):
        enc = ObsEncoder()
        t0 = enc.encode({'time': 0})['values'][enc._schema['time']]
        t50 = enc.encode({'time': 50})['values'][enc._schema['time']]
        t200 = enc.encode({'time': 200})['values'][enc._schema['time']]

        self.assertGreater(t50 - t0, 0.20)
        self.assertGreater(t200 - t50, 0.20)

    def test_pendulum_env_clips_action_to_safe_range(self):
        env_clipped = PendulumEnv(seed=7)
        env_raw = PendulumEnv(seed=7)
        env_clipped.reset()
        env_raw.reset()

        _, _, _, _ = env_clipped.step(np.array([3.0], dtype=np.float32))
        _, _, _, _ = env_raw.step(np.array([1.0], dtype=np.float32))

        self.assertAlmostEqual(env_clipped.x, env_raw.x, places=5)
        self.assertAlmostEqual(env_clipped.v, env_raw.v, places=5)

    def test_demo_records_applied_action(self):
        from soul.demo import run_episode

        class FakeEnv:
            def reset(self, rng=None):
                return self._obs()

            def _obs(self):
                return {'state': {'position': 0.0, 'velocity': 0.0}, 'time': 0}

            def step(self, action):
                applied = np.clip(action, -1.0, 1.0)
                return self._obs(), 0.0, True, {'applied_action': applied}

            def goal_vec(self):
                return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        class RecordingSoul:
            def __init__(self):
                self.actions = []

            def set_goal(self, goal):
                pass

            def act(self, obs, deterministic=False):
                return np.array([2.0], dtype=np.float32)

            def observe(self, obs, action, reward, done, applied_action=None):
                self.actions.append(
                    np.asarray(action if applied_action is None else applied_action))

        soul = RecordingSoul()
        run_episode(soul, FakeEnv(), None, train=False)
        np.testing.assert_allclose(soul.actions[0], [1.0])

    def test_demo_planner_eval_keeps_planner_on(self):
        from soul.demo import run_episode

        class FakeEnv:
            def reset(self, rng=None):
                return {'x': 0.0}

            def _obs(self):
                return {'x': 0.0}

            def step(self, action):
                return {'x': 0.0}, 0.0, True, {'applied_action': action}

            def goal_vec(self):
                return np.zeros(4, dtype=np.float32)

        class RecordingSoul:
            def __init__(self):
                self.deterministic = []

            def set_goal(self, goal):
                pass

            def act(self, obs, deterministic=False):
                self.deterministic.append(deterministic)
                return np.zeros(1, dtype=np.float32)

            def observe(self, *args, **kwargs):
                pass

        soul = RecordingSoul()
        run_episode(soul, FakeEnv(), None, train=False, use_planner=True)
        self.assertEqual(soul.deterministic, [False])

    def test_demo_eval_only_loads_checkpoint(self):
        import torch
        from soul.demo import build_soul

        cfg = Config()
        cfg.obs.max_features = 4
        cfg.obs.text_buckets = 4
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.model.goal_dim = 2
        cfg.device = 'cpu'
        torch.manual_seed(0)
        source = Soul(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'brain.pt')
            source.save(path)
            loaded = build_soul(cfg, eval_only=True, checkpoint=path)
            for a, b in zip(source.model.parameters(),
                            loaded.model.parameters()):
                torch.testing.assert_close(a, b)
            with self.assertRaises(SystemExit):
                build_soul(cfg, eval_only=True, checkpoint=path + '.missing')

    def test_reward_stats_stay_finite_for_one_row_batch(self):
        cfg = Config()
        cfg.obs.max_features = 4
        cfg.obs.text_buckets = 4
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.model.goal_dim = 2
        cfg.train.imagine_horizon = 2
        cfg.train.seq_len = 1
        soul = Soul(cfg)

        batch = {
            'values': np.zeros((1, 2, cfg.obs.max_features), np.float32),
            'masks': np.ones((1, 2, cfg.obs.max_features), np.float32),
            'texts': np.zeros((1, 2, cfg.obs.text_buckets), np.float32),
            'actions': np.zeros((1, 1, cfg.model.action_dim), np.float32),
            'rewards': np.full((1, 1), -0.5, np.float32),
            'continues': np.ones((1, 1), np.float32),
            'goals': np.zeros((1, 1, cfg.model.goal_dim), np.float32),
            'valid': np.ones((1, 1), np.float32),
        }

        losses = soul.trainer.update(batch)

        self.assertTrue(np.isfinite(losses['reward']))
        self.assertTrue(np.isfinite(soul.trainer._reward_stats['std']))

    def test_action_effect_predictor_is_available(self):
        cfg = Config()
        cfg.model.hidden_dim = 32
        cfg.model.latent_dim = 8
        cfg.train.batch_size = 2
        cfg.train.seq_len = 4
        soul = Soul(cfg)

        obs = {'time': 0.0, 'x': 0.0, 'y': 0.0}
        action = np.array([0.25], dtype=np.float32)
        pred = soul.predict_action_effect(obs, action)

        self.assertEqual(pred.shape, (cfg.model.latent_dim,))
        self.assertTrue(np.all(np.isfinite(pred)))

    def test_planned_action_uses_prediction(self):
        cfg = Config()
        cfg.model.hidden_dim = 32
        cfg.model.latent_dim = 8
        cfg.model.plan_samples = 8
        cfg.train.batch_size = 2
        cfg.train.seq_len = 4
        soul = Soul(cfg)

        obs = {'time': 0.0, 'x': 0.0, 'y': 0.0}
        action = soul.plan_action(obs, n_samples=8)

        self.assertEqual(action.shape, (cfg.model.action_dim,))
        self.assertTrue(np.all(np.isfinite(action)))
        self.assertTrue(np.all(np.abs(action) <= 4.0))

    def test_brain_has_cognition_modules(self):
        cfg = Config()
        cfg.model.hidden_dim = 32
        cfg.model.latent_dim = 8
        cfg.train.batch_size = 2
        cfg.train.seq_len = 4
        soul = Soul(cfg)

        obs = {'time': 0.0, 'x': 0.0, 'y': 0.0}
        brain = soul.brain

        state = brain.perceive(obs)
        pred = brain.predict(obs, np.array([0.25], dtype=np.float32))
        action = brain.plan(obs, n_samples=4)

        self.assertEqual(state.shape[0], soul.enc.input_dim)
        self.assertEqual(pred.shape, (cfg.model.latent_dim,))
        self.assertEqual(action.shape, (cfg.model.action_dim,))
        self.assertTrue(np.all(np.isfinite(state)))
        self.assertTrue(np.all(np.isfinite(pred)))
        self.assertTrue(np.all(np.isfinite(action)))

    def test_skill_memory_extracts_and_recalls(self):
        from soul.memory import MemoryManager

        mgr = MemoryManager()
        event = {
            'time': 12,
            'reward': 0.8,
            'done': False,
            'action': np.array([0.5], dtype=np.float32),
            'context': {'goal': 'forward', 'risk': 'low'},
        }

        skill = mgr.extract_skill_from_event(event)
        self.assertIsNotNone(skill)
        self.assertTrue(skill['name'])
        self.assertGreater(len(mgr.skills.best()), 0)
        self.assertGreater(len(mgr.recall_skills({'goal': 'forward'})), 0)

    def test_archive_memory_can_persist_to_disk(self):
        from soul.memory import MemoryManager

        mgr = MemoryManager()
        event = {
            'time': 21,
            'reward': -0.3,
            'done': False,
            'action': np.array([0.2], dtype=np.float32),
            'context': {'goal': 'forward', 'risk': 'medium'},
        }
        mgr.record_event(event, important=True)
        mgr.extract_skill_from_event(event)

        fd, path = tempfile.mkstemp(suffix='.json')
        os.close(fd)
        try:
            mgr.archive.save(path)
            restored = MemoryManager()
            restored.archive.load(path)
            self.assertGreater(len(restored.archive.events), 0)
            self.assertGreater(len(restored.archive.skills), 0)
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_memory_load_respects_capacity(self):
        from soul.memory import MemoryManager

        mgr = MemoryManager()
        mgr.archive.max_events = 2
        mgr.archive.max_skills = 2
        mgr.skills.maxlen = 2
        payload = {
            'archive': {
                'events': [{'time': i} for i in range(5)],
                'skills': [{'name': f'a{i}', 'confidence': 1.0}
                           for i in range(5)],
            },
            'skills': [{'name': f's{i}', 'confidence': 1.0}
                       for i in range(5)],
        }

        mgr.from_dict(payload)

        self.assertEqual([e['time'] for e in mgr.archive.events], [3, 4])
        self.assertEqual([s['name'] for s in mgr.archive.skills], ['a3', 'a4'])
        self.assertEqual([s['name'] for s in mgr.skills.skills], ['s3', 's4'])

    def test_skill_confidence_decays_over_time(self):
        from soul.memory import MemoryManager

        mgr = MemoryManager()
        event = {
            'time': 5,
            'reward': 0.9,
            'done': False,
            'action': np.array([0.6], dtype=np.float32),
            'context': {'goal': 'forward', 'risk': 'low'},
        }
        skill = mgr.extract_skill_from_event(event)
        self.assertGreater(skill['confidence'], 0.5)

        mgr.skills.skills[0]['last_seen'] = 0
        mgr.refresh_skills(current_time=50, decay=0.08)
        self.assertLess(mgr.skills.skills[0]['confidence'], 0.9)

    def test_archive_summary_creates_reusable_skill(self):
        from soul.memory import MemoryManager

        mgr = MemoryManager()
        for i in range(3):
            event = {
                'time': i,
                'reward': 0.7 + 0.1 * i,
                'done': False,
                'action': np.array([0.5 + 0.2 * i], dtype=np.float32),
                'context': {'goal': 'forward', 'risk': 'low'},
            }
            mgr.record_event(event, important=True)
            mgr.extract_skill_from_event(event)

        skills = mgr.summarize_archive_to_skills(min_events=2, max_skills=4)
        self.assertTrue(skills)
        self.assertTrue(any(skill.get('context', {}).get('goal') == 'forward' for skill in skills))

    def test_soul_archive_can_persist_and_restore(self):
        cfg = Config()
        soul = Soul(cfg)
        event = {
            'time': 7,
            'reward': 0.8,
            'done': False,
            'action': np.array([0.25], dtype=np.float32),
            'context': {'goal': 'forward'},
        }
        soul.memory_manager.record_event(event, important=True)
        soul.memory_manager.extract_skill_from_event(event)

        fd, path = tempfile.mkstemp(suffix='.json')
        os.close(fd)
        try:
            soul.save_archive(path)
            restored = Soul(cfg)
            restored.load_archive(path)
            self.assertGreater(len(restored.memory_manager.archive.events), 0)
            self.assertGreater(len(restored.memory_manager.skills.skills), 0)
        finally:
            if os.path.exists(path):
                os.remove(path)


    def test_checkpoint_load_requires_explicit_trust(self):
        cfg = Config()
        with self.assertRaisesRegex(ValueError, 'trusted=True'):
            Soul(cfg).load('untrusted.pt')
        with self.assertRaisesRegex(ValueError, 'trusted=True'):
            Soul(cfg, checkpoint='untrusted.pt')

    def test_checkpoint_cannot_select_an_archive_to_load(self):
        import torch

        cfg = Config()
        fd, path = tempfile.mkstemp(suffix='.pt')
        os.close(fd)
        try:
            Soul(cfg).save(path)
            ckpt = torch.load(path, map_location='cpu', weights_only=False)
            ckpt['archive_path'] = path
            torch.save(ckpt, path)
            # The embedded 'memory' is authoritative; a checkpoint must not
            # name an arbitrary JSON file to load on top of it.
            with patch.object(
                Soul, 'load_archive',
                side_effect=AssertionError('checkpoint-controlled archive path followed'),
            ):
                restored = Soul(cfg)
                restored.load(path, trusted=True)
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_read_npz_rejects_wrong_action_width(self):
        from soul.dataset import read_npz

        fd, path = tempfile.mkstemp(suffix='.npz')
        os.close(fd)
        try:
            np.savez(path, action=np.zeros((2, 2), np.float32),
                     reward=np.zeros(2, np.float32))
            with self.assertRaisesRegex(ValueError, 'action table'):
                read_npz(path, action_dim=3, goal_dim=1)
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_read_npz_rejects_short_observation_field(self):
        from soul.dataset import read_npz

        fd, path = tempfile.mkstemp(suffix='.npz')
        os.close(fd)
        try:
            np.savez(path, action=np.zeros((2, 3), np.float32),
                     obs__x=np.zeros(1, np.float32))
            with self.assertRaisesRegex(ValueError, 'obs__x'):
                read_npz(path, action_dim=3, goal_dim=1)
        finally:
            if os.path.exists(path):
                os.remove(path)
    def test_train_resume_requires_allowlisted_digest(self):
        from soul import train

        with patch('sys.argv', ['train', '--resume', 'untrusted.pt']):
            with self.assertRaisesRegex(SystemExit, '--resume requires --resume-sha256'):
                train.main()

    def test_plan_existing_checkpoint_requires_allowlisted_digest(self):
        from soul import plan

        fd, path = tempfile.mkstemp(suffix='.ckpt')
        os.close(fd)
        try:
            with patch('sys.argv', ['plan', '--ckpt', path]):
                with self.assertRaisesRegex(SystemExit, 'requires --ckpt-sha256'):
                    plan.main()
        finally:
            os.remove(path)

    def test_read_npz_accepts_empty_action_table(self):
        from soul.dataset import read_npz

        fd, path = tempfile.mkstemp(suffix='.npz')
        os.close(fd)
        try:
            np.savez(path, action=np.zeros((0, 3), np.float32))
            self.assertEqual(read_npz(path, action_dim=3, goal_dim=1), [])
        finally:
            os.remove(path)

    def test_read_npz_rejects_multidimensional_observation_field(self):
        from soul.dataset import read_npz

        fd, path = tempfile.mkstemp(suffix='.npz')
        os.close(fd)
        try:
            np.savez(path, action=np.zeros((2, 3), np.float32),
                     obs__x=np.zeros((2, 2), np.float32))
            with self.assertRaisesRegex(ValueError, 'one-dimensional'):
                read_npz(path, action_dim=3, goal_dim=1)
        finally:
            os.remove(path)

    def test_import_helpers_enforce_byte_and_row_caps(self):
        import soul.dataset as dataset

        fd, path = tempfile.mkstemp(suffix='.csv')
        os.close(fd)
        try:
            with open(path, 'w', newline='', encoding='utf-8') as handle:
                writer = csv.writer(handle)
                writer.writerow(['ep', 'done', 'reward', 'a0', 'x'])
                for i in range(6):
                    writer.writerow([0, i == 5, 0.0, 0.1, float(i)])

            with patch.object(dataset, 'MAX_IMPORT_BYTES', 4):
                with patch('builtins.open', side_effect=AssertionError('must not open')):
                    with self.assertRaisesRegex(ValueError, 'byte limit'):
                        dataset.read_csv(path, action_dim=1, goal_dim=0)
            with patch.object(dataset, 'MAX_IMPORT_ROWS', 3):
                with self.assertRaisesRegex(ValueError, 'row limit'):
                    dataset.read_csv(path, action_dim=1, goal_dim=0)
        finally:
            os.remove(path)

        fd, path = tempfile.mkstemp(suffix='.npz')
        os.close(fd)
        try:
            np.savez(path, action=np.zeros((6, 1), np.float32),
                     reward=np.zeros(6, np.float32),
                     done=np.zeros(6, np.int64), ep=np.zeros(6, np.int64))
            with patch.object(dataset, 'MAX_IMPORT_BYTES', 4):
                with patch.object(dataset.np, 'load',
                                  side_effect=AssertionError('must not load')):
                    with self.assertRaisesRegex(ValueError, 'byte limit'):
                        dataset.read_npz(path, action_dim=1, goal_dim=0)
            with patch.object(dataset, 'MAX_IMPORT_ROWS', 3):
                with self.assertRaisesRegex(ValueError, 'row limit'):
                    dataset.read_npz(path, action_dim=1, goal_dim=0)
        finally:
            os.remove(path)

    def test_csv_import_caps_bytes_even_when_size_is_misreported(self):
        import soul.dataset as dataset

        fd, path = tempfile.mkstemp(suffix='.csv')
        os.close(fd)
        try:
            with open(path, 'w', newline='', encoding='utf-8') as handle:
                handle.write('ep,done,reward,a0,x' + chr(10))
                handle.write('0,0,0.0,0.1,' + 'y' * 200 + chr(10))
            with patch.object(dataset, 'MAX_IMPORT_BYTES', 32), patch.object(dataset.os.path, 'getsize', return_value=0):
                with self.assertRaisesRegex(ValueError, 'byte limit'):
                    dataset.read_csv(path, action_dim=1, goal_dim=0)
        finally:
            os.remove(path)

    def test_csv_import_refuses_linked_file(self):
        import soul.dataset as dataset

        with tempfile.TemporaryDirectory() as dirname:
            victim = os.path.join(dirname, 'victim.csv')
            with open(victim, 'w', newline='', encoding='utf-8') as handle:
                handle.write('ep,done,reward,a0' + chr(10) + '0,0,0.0,0.1' + chr(10))
            alias = os.path.join(dirname, 'alias.csv')
            try:
                os.symlink(victim, alias)
            except OSError as error:
                self.skipTest(f'symlink creation is unavailable: {error}')
            with self.assertRaisesRegex(ValueError, 'regular|opened safely'):
                dataset.read_csv(alias, action_dim=1, goal_dim=0)
            with open(victim, encoding='utf-8') as handle:
                self.assertEqual(handle.read(), 'ep,done,reward,a0' + chr(10) + '0,0,0.0,0.1' + chr(10))
    def test_checkpoint_load_caps_bytes_and_refuses_links(self):
        import soul.soul as soul_module

        with tempfile.TemporaryDirectory() as dirname:
            path = os.path.join(dirname, 'big.pt')
            with open(path, 'wb') as handle:
                handle.write(b'x' * 64)
            with patch.object(soul_module, 'MAX_CHECKPOINT_BYTES', 8):
                with self.assertRaisesRegex(ValueError, 'byte limit'):
                    Soul(Config()).load(path, trusted=True)
            alias = os.path.join(dirname, 'alias.pt')
            try:
                os.symlink(path, alias)
            except OSError as error:
                self.skipTest(f'symlink creation is unavailable: {error}')
            with self.assertRaisesRegex(ValueError, 'regular|opened safely'):
                Soul(Config()).load(alias, trusted=True)
    def test_bounded_reader_keeps_binary_bytes_on_windows(self):
        from soul.safe_io import read_regular_bytes

        fd, path = tempfile.mkstemp(suffix='.bin')
        os.close(fd)
        try:
            payload = b'abc' + bytes([0x1A]) + b'def' + b'\r\n' + b'ghi'
            with open(path, 'wb') as handle:
                handle.write(payload)
            self.assertEqual(read_regular_bytes(path, max_bytes=64, label='blob'), payload)
        finally:
            os.remove(path)
    def test_memory_archive_load_caps_bytes_and_refuses_links(self):
        import soul.memory as memory_module
        from soul.memory import ArchiveMemory

        with tempfile.TemporaryDirectory() as dirname:
            path = os.path.join(dirname, 'archive.json')
            with open(path, 'wb') as handle:
                handle.write(b'x' * 64)
            with patch.object(memory_module, 'MAX_ARCHIVE_BYTES', 8):
                with self.assertRaisesRegex(ValueError, 'byte limit'):
                    ArchiveMemory().load(path)
            alias = os.path.join(dirname, 'alias.json')
            try:
                os.symlink(path, alias)
            except OSError as error:
                self.skipTest(f'symlink creation is unavailable: {error}')
            with self.assertRaisesRegex(ValueError, 'regular|opened safely'):
                ArchiveMemory().load(alias)
if __name__ == '__main__':
    unittest.main()


class ActionEffectTrainingTests(unittest.TestCase):
    def test_action_effect_head_is_trained(self):
        cfg = Config()
        cfg.obs.max_features = 4
        cfg.obs.text_buckets = 4
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.model.goal_dim = 2
        cfg.train.imagine_horizon = 2
        cfg.train.seq_len = 3
        soul = Soul(cfg)
        rng = np.random.default_rng(7)
        seq = cfg.train.seq_len
        batch = {
            'values': rng.normal(size=(2, seq + 1, cfg.obs.max_features)).astype(np.float32),
            'masks': np.ones((2, seq + 1, cfg.obs.max_features), np.float32),
            'texts': np.zeros((2, seq + 1, cfg.obs.text_buckets), np.float32),
            'actions': rng.normal(size=(2, seq, cfg.model.action_dim)).astype(np.float32),
            'rewards': rng.normal(size=(2, seq)).astype(np.float32),
            'continues': np.ones((2, seq), np.float32),
            'goals': np.zeros((2, seq, cfg.model.goal_dim), np.float32),
            'valid': np.ones((2, seq), np.float32),
        }

        losses = soul.trainer.update(batch)

        self.assertTrue(np.isfinite(losses['action_effect']))
        head = soul.model.action_effect_head
        self.assertTrue(any(p.grad is not None for p in head.parameters()))
        norm = sum(float(p.grad.norm()) for p in head.parameters() if p.grad is not None)
        self.assertGreater(norm, 0.0)


class PlanningRewardAlignmentTests(unittest.TestCase):
    def test_planner_scores_with_hidden_after_action(self):
        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.model.plan_samples = 3
        cfg.train.batch_size = 2
        cfg.train.seq_len = 4
        soul = Soul(cfg)
        obs = {'time': 0.0, 'x': 0.0, 'y': 0.0}

        seen_effect, seen_scores = [], []
        original_effect = soul.model.action_effect_head.forward
        original_reward = soul.model.reward_head.forward

        def effect_spy(hidden, latent, action):
            seen_effect.append(hidden.detach().cpu().numpy().copy())
            return original_effect(hidden, latent, action)

        def reward_spy(hidden, latent):
            seen_scores.append(hidden.detach().cpu().numpy().copy())
            return original_reward(hidden, latent)

        soul.model.action_effect_head.forward = effect_spy
        soul.model.reward_head.forward = reward_spy
        soul.plan_action(obs, n_samples=3)

        self.assertEqual(len(seen_effect), len(seen_scores))
        self.assertGreater(len(seen_scores), 0)
        for effect_h, scored in zip(seen_effect, seen_scores):
            np.testing.assert_allclose(scored, effect_h, rtol=1e-6, atol=1e-6)

    def test_all_candidates_share_one_encoder_pass(self):
        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.model.plan_samples = 5
        cfg.train.batch_size = 2
        cfg.train.seq_len = 4
        soul = Soul(cfg)
        obs = {'time': 0.0, 'x': 0.0, 'y': 0.0}

        calls = []
        original_encoder = soul.model.encoder.forward

        def encoder_spy(obs_vec):
            calls.append(1)
            return original_encoder(obs_vec)

        soul.model.encoder.forward = encoder_spy
        soul.plan_action(obs, n_samples=5)

        self.assertEqual(len(calls), 1)

    def test_discrete_planner_scores_every_action_once(self):
        import torch

        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 3
        cfg.model.discrete_dim = 3
        cfg.model.plan_samples = 6
        cfg.train.batch_size = 2
        cfg.train.seq_len = 4
        soul = Soul(cfg)

        seen = []
        original_effect = soul.model.action_effect_head.forward

        def effect_spy(hidden, latent, action):
            seen.append(action.detach().cpu().clone())
            return original_effect(hidden, latent, action)

        soul.model.action_effect_head.forward = effect_spy
        action = soul.plan_action(
            {'time': 0.0, 'x': 0.0, 'y': 0.0}, n_samples=6)

        self.assertEqual(len(seen), 1)
        candidates = seen[0]
        self.assertEqual(tuple(candidates.shape), (3, 3))
        expected = torch.eye(3)
        actual = torch.stack(sorted(candidates.unbind(0), key=lambda row: int(row.argmax())))
        torch.testing.assert_close(actual, expected)
        self.assertEqual(action.shape, (3,))
        self.assertTrue(bool(np.isclose(action.sum(), 1.0)))

    def test_recent_actions_break_exhaustive_planner_ties(self):
        import torch

        from soul.memory import Episode

        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 3
        cfg.model.discrete_dim = 3
        cfg.model.plan_samples = 3
        cfg.model.plan_value_weight = 0.0  # isolate the recency tie-breaker
        cfg.train.batch_size = 2
        cfg.train.seq_len = 4
        soul = Soul(cfg)
        obs = {'time': 0.0, 'x': 0.0, 'y': 0.0}
        soul.recall_skill_action = lambda observation: None
        soul.model.reward_head.forward = lambda h, z: torch.zeros(h.shape[0])
        soul.model.action_effect_head.forward = lambda h, z, a: torch.zeros_like(z)
        enc = soul.enc.encode(obs)

        def pick(repeated):
            soul._cur_ep = Episode()
            action = np.eye(3, dtype=np.float32)[repeated]
            for _ in range(8):
                soul._cur_ep.append(enc, action, 0.0, 1.0,
                                    np.zeros(cfg.model.goal_dim, dtype=np.float32))
            soul._h = soul._z = soul._prev_action = None
            return int(np.argmax(soul.plan_action(obs, n_samples=3)))

        self.assertEqual(pick(0), 1)
        self.assertEqual(pick(1), 0)


    def test_repeat_penalty_survives_observe_without_record(self):
        import torch

        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 3
        cfg.model.discrete_dim = 3
        cfg.model.plan_samples = 3
        cfg.model.plan_value_weight = 0.0  # isolate the recency tie-breaker
        cfg.train.batch_size = 2
        cfg.train.seq_len = 4
        soul = Soul(cfg)
        obs = {'time': 0.0, 'x': 0.0, 'y': 0.0}
        soul.recall_skill_action = lambda observation: None
        soul.model.reward_head.forward = lambda h, z: torch.zeros(h.shape[0])
        soul.model.action_effect_head.forward = lambda h, z, a: torch.zeros_like(z)

        def pick(repeated):
            soul.reset_state()
            action = np.eye(3, dtype=np.float32)[repeated]
            for _ in range(8):
                # Eval ghi nhận đúng kiểu này: không ghi replay/memory.
                soul.observe(obs, action, 0.0, False, record=False)
            return int(np.argmax(soul.plan_action(obs, n_samples=3)))

        self.assertEqual(pick(0), 1)
        self.assertEqual(pick(1), 0)

    def test_eval_repeat_ban_only_applies_without_recording(self):
        import torch

        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 3
        cfg.model.discrete_dim = 3
        cfg.model.plan_samples = 3
        cfg.model.action_repeat_penalty = 0.0
        cfg.model.plan_value_weight = 0.0  # isolate the recency tie-breaker
        cfg.train.batch_size = 2
        cfg.train.seq_len = 4
        soul = Soul(cfg)
        soul.recall_skill_action = lambda observation: None
        soul.model.reward_head.forward = lambda h, z: torch.zeros(h.shape[0])
        soul.model.action_effect_head.forward = lambda h, z, a: torch.zeros_like(z)
        obs = {'time': 0.0, 'x': 0.0, 'y': 0.0}
        action = np.eye(3, dtype=np.float32)[0]

        soul.observe(obs, action, 0.0, False, record=False)
        self.assertEqual(int(np.argmax(soul.plan_action(obs, n_samples=3))), 1)

        soul.reset_state()
        soul.observe(obs, action, 0.0, False, record=True)
        self.assertEqual(int(np.argmax(soul.plan_action(obs, n_samples=3))), 0)

    def test_reset_state_clears_runtime_action_history(self):
        import torch

        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 3
        cfg.model.discrete_dim = 3
        cfg.model.plan_samples = 3
        cfg.train.batch_size = 2
        cfg.train.seq_len = 4
        soul = Soul(cfg)
        soul.model.reward_head.forward = lambda h, z: torch.zeros(h.shape[0])
        soul.model.action_effect_head.forward = lambda h, z, a: torch.zeros_like(z)
        obs = {'time': 0.0, 'x': 0.0, 'y': 0.0}
        soul.observe(obs, np.eye(3, dtype=np.float32)[0], 0.0, False,
                     record=False)
        self.assertEqual(len(soul._recent_actions), 1)
        soul.reset_state()
        self.assertEqual(soul._recent_actions, [])

    def test_observe_done_clears_runtime_state_without_explicit_reset(self):
        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 3
        cfg.model.discrete_dim = 3
        cfg.train.batch_size = 2
        cfg.train.seq_len = 4
        soul = Soul(cfg)
        soul.recall_skill_action = lambda observation: None
        obs = {'time': 0.0, 'x': 0.0, 'y': 0.0}
        soul.act(obs, deterministic=True)
        soul.observe(obs, np.eye(3, dtype=np.float32)[0], 0.0, False,
                     record=False)
        self.assertIsNotNone(soul._h)
        self.assertIsNotNone(soul._z)
        self.assertIsNotNone(soul._prev_action)
        self.assertEqual(len(soul._recent_actions), 1)

        soul.observe(obs, np.eye(3, dtype=np.float32)[1], 0.0, True,
                     record=False)

        self.assertIsNone(soul._h)
        self.assertIsNone(soul._z)
        self.assertIsNone(soul._prev_action)
        self.assertEqual(soul._recent_actions, [])

    def test_default_repeat_penalty_is_point_three(self):
        self.assertAlmostEqual(Config().model.action_repeat_penalty, 0.3)


class TrainingScheduleTests(unittest.TestCase):
    def test_each_batch_runs_two_updates(self):
        cfg = Config()
        self.assertEqual(cfg.train.updates_per_batch, 2)
        soul = Soul(cfg)

        calls = []
        soul.replay.sample = lambda *args, **kwargs: {}
        soul.trainer.update = lambda batch: calls.append(1) or {}

        self.assertIsNotNone(soul.learn(force=True))
        self.assertEqual(len(calls), 2)


class HealthDiscreteActionTests(unittest.TestCase):
    def test_health_works_with_discrete_only_actions(self):
        from soul.memory import Episode
        from soul.train import health

        cfg = Config()
        cfg.obs.max_features = 4
        cfg.obs.text_buckets = 4
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 3
        cfg.model.discrete_dim = 3
        cfg.model.goal_dim = 2
        cfg.train.batch_size = 2
        cfg.train.seq_len = 2
        cfg.train.imagine_horizon = 2
        soul = Soul(cfg)

        for _ in range(2):
            ep = Episode()
            for _step in range(3):
                enc = soul.enc.encode({'time': 0.0, 'x': 0.0, 'y': 0.0})
                ep.append(enc, np.eye(3, dtype=np.float32)[0], 1.0, 1.0,
                          np.zeros(cfg.model.goal_dim, dtype=np.float32))
            soul.replay.add_episode(ep)

        report = health(soul, n_batches=1)

        self.assertIsNotNone(report)
        self.assertIn('action_effect_mse', report)
        for value in report.values():
            self.assertTrue(np.isfinite(value), msg=value)


class PlanningRuntimeStateTests(unittest.TestCase):
    def test_planning_advances_the_recurrent_state(self):
        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.model.plan_samples = 3
        cfg.train.batch_size = 2
        cfg.train.seq_len = 4
        soul = Soul(cfg)

        obs = {'time': 0.0, 'x': 0.1, 'y': 0.0}
        soul.plan_action(obs, n_samples=3)
        h1 = soul._h.detach().cpu().numpy().copy()

        self.assertTrue(np.any(np.abs(h1) > 1e-6),
                        'planning left the hidden state at its initial zeros')

        obs2 = {'time': 1.0, 'x': 0.6, 'y': 0.2}
        soul.plan_action(obs2, n_samples=3)
        h2 = soul._h.detach().cpu().numpy().copy()
        self.assertFalse(np.allclose(h1, h2, atol=1e-6),
                         'planning did not advance the hidden state on the next step')


class ResetStateTests(unittest.TestCase):
    def test_reset_clears_episode_metrics(self):
        soul = Soul(Config())

        soul.ep_reward = 12.5
        soul.ep_len = 7
        soul.reset_state()

        self.assertEqual(soul.ep_reward, 0.0)
        self.assertEqual(soul.ep_len, 0)
        self.assertEqual(soul._cur_ep.length, 0)


class PlanningSkillTests(unittest.TestCase):
    def test_planner_biases_the_chosen_action_with_a_recalled_skill(self):
        import torch

        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.model.plan_samples = 3
        cfg.train.batch_size = 2
        cfg.train.seq_len = 4
        soul = Soul(cfg)
        obs = {'time': 0.0, 'x': 0.0, 'y': 0.0}

        soul.recall_skill_action = lambda observation: None
        soul._h = soul._z = soul._prev_action = None
        torch.manual_seed(123)
        base = soul.plan_action(obs, n_samples=3).copy()

        soul.recall_skill_action = lambda observation: np.array([1.0], dtype=np.float32)
        soul._h = soul._z = soul._prev_action = None
        torch.manual_seed(123)
        blended = soul.plan_action(obs, n_samples=3)

        np.testing.assert_allclose(
            blended, 0.7 * base + 0.3 * np.ones(1, dtype=np.float32), rtol=1e-6)
        np.testing.assert_allclose(soul._prev_action, blended, rtol=1e-6)


class ImagineContinueAlignmentTests(unittest.TestCase):
    def test_continue_gate_uses_the_post_action_state(self):
        import torch
        from soul.imagine import imagine_actor_critic

        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.model.discrete_dim = 0
        cfg.model.goal_dim = 2
        cfg.train.imagine_horizon = 3
        soul = Soul(cfg)
        h0 = torch.zeros(1, cfg.model.hidden_dim)
        z0 = torch.zeros(1, cfg.model.latent_dim)
        goal = torch.zeros(1, cfg.model.goal_dim)

        seen_r, seen_c = [], []
        orig_r = soul.model.reward_head.forward
        orig_c = soul.model.continue_head.forward

        def spy_r(hidden, latent):
            seen_r.append(hidden.detach().clone())
            return orig_r(hidden, latent)

        def spy_c(hidden, latent):
            seen_c.append(hidden.detach().clone())
            return orig_c(hidden, latent)

        soul.model.reward_head.forward = spy_r
        soul.model.continue_head.forward = spy_c
        imagine_actor_critic(
            soul.model, h0, z0, goal, soul.model.reward_head,
            soul.model.continue_head, soul.model.value_head,
            soul.model.policy_head, soul.cfg.train.gamma,
            getattr(soul.cfg.train, 'lam', 0.95), soul.cfg.train.imagine_horizon)

        self.assertEqual(len(seen_r), len(seen_c))
        self.assertGreater(len(seen_r), 0)
        for reward_h, cont_h in zip(seen_r, seen_c):
            np.testing.assert_allclose(reward_h.numpy(), cont_h.numpy(), rtol=1e-6)
class CemActionEffectTests(unittest.TestCase):
    def test_cem_scores_the_action_effect_state(self):
        import torch
        from soul.plan import cem_first_action

        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.model.discrete_dim = 0
        cfg.train.batch_size = 2
        cfg.train.seq_len = 4
        soul = Soul(cfg)

        h = torch.zeros(1, cfg.model.hidden_dim)
        z = torch.zeros(1, cfg.model.latent_dim)
        seen = []
        original = soul.model.action_effect_head.forward

        def spy(hidden, latent, action):
            seen.append(tuple(x.shape for x in (hidden, latent, action)))
            return original(hidden, latent, action)

        soul.model.action_effect_head.forward = spy
        action = cem_first_action(
            soul, h, z, horizon=2, iters=1, pop=4, elite=2,
            act_lo=-1.0, act_hi=1.0)

        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0], ((4, 8), (4, 4), (4, 1)))
        self.assertEqual(tuple(action.shape), (1, 1))
class RewardLossTests(unittest.TestCase):
    def test_reward_head_uses_huber_loss(self):
        import numpy as np
        import torch.nn.functional as F

        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.model.discrete_dim = 0
        cfg.model.goal_dim = 2
        cfg.train.batch_size = 2
        cfg.train.seq_len = 4
        cfg.train.imagine_horizon = 2
        soul = Soul(cfg)

        enc = soul.enc.encode({'time': 0.0, 'x': 0.0})
        ep = soul._cur_ep
        for _ in range(6):
            ep.append(enc, np.zeros(1, np.float32), 0.0, 1.0,
                      np.zeros(cfg.model.goal_dim, np.float32))
        batch = soul.replay.sample(1, np.random.default_rng(0))
        if batch is None:
            soul.replay.add_episode(ep)
            batch = soul.replay.sample(1, np.random.default_rng(0))

        seen = []
        original = F.huber_loss

        def spy(*args, **kwargs):
            seen.append(kwargs.get('delta'))
            return original(*args, **kwargs)

        F.huber_loss = spy
        try:
            soul.trainer.update(batch)
        finally:
            F.huber_loss = original

        self.assertIn(1.0, seen)


class TwoHotBinsTests(unittest.TestCase):
    def test_bins_are_validated_and_round_trip(self):
        self.assertEqual(ModelConfig().two_hot_bins, 0)
        for bad in (-1, True, 1):
            with self.assertRaisesRegex(ValueError, 'two_hot_bins'):
                ModelConfig(two_hot_bins=bad)
        cfg = Config()
        cfg.obs.max_features = 4
        cfg.obs.text_buckets = 4
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.model.discrete_dim = 0
        cfg.model.two_hot_bins = 255
        self.assertEqual(Config.from_dict(cfg.to_dict()).model.two_hot_bins, 255)
        soul = Soul(cfg)
        self.assertEqual(soul.model.reward_head.bins, 255)
        self.assertEqual(soul.model.value_head.bins, 255)

    def test_two_hot_encodes_and_learns_a_scalar(self):
        import torch
        from soul.model import TwoHotHead

        torch.manual_seed(0)
        head = TwoHotHead(1, 32, bins=41)
        x = torch.randn(256, 1)
        target = 3.0 * torch.tanh(x[:, 0])
        lo, hi, w_lo, w_hi = head.encode(target)
        self.assertTrue(torch.all((hi == lo + 1)))
        self.assertTrue(torch.allclose(w_lo + w_hi, torch.ones_like(w_lo)))
        opt = torch.optim.Adam(head.parameters(), lr=1e-2)
        first = None
        for _ in range(300):
            loss = head.loss_from_logits(head.logits(x), target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if first is None:
                first = float(loss)
        self.assertLess(float(loss), first)
        self.assertLess(float((head(x) - target).abs().mean()), 0.5)

    def test_trainer_update_runs_with_two_hot_heads(self):
        import numpy as np

        cfg = Config()
        cfg.obs.max_features = 4
        cfg.obs.text_buckets = 4
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.model.discrete_dim = 0
        cfg.model.goal_dim = 4
        cfg.model.two_hot_bins = 17
        cfg.train.batch_size = 2
        cfg.train.seq_len = 3
        cfg.train.imagine_horizon = 2
        soul = Soul(cfg)
        rng = np.random.default_rng(7)
        seq = cfg.train.seq_len
        batch = {
            'values': rng.normal(size=(2, seq + 1, cfg.obs.max_features)).astype(np.float32),
            'masks': np.ones((2, seq + 1, cfg.obs.max_features), np.float32),
            'texts': np.zeros((2, seq + 1, cfg.obs.text_buckets), np.float32),
            'actions': rng.normal(size=(2, seq, cfg.model.action_dim)).astype(np.float32),
            'rewards': rng.normal(size=(2, seq)).astype(np.float32),
            'continues': np.ones((2, seq), np.float32),
            'goals': rng.normal(size=(2, seq, cfg.model.goal_dim)).astype(np.float32),
            'valid': np.ones((2, seq), np.float32),
        }
        losses = soul.trainer.update(batch)
        for key in ('reward', 'value', 'total'):
            self.assertTrue(np.isfinite(losses[key]))


class GoalConditionedHeadsTests(unittest.TestCase):
    def _cfg(self, enabled):
        cfg = Config()
        cfg.obs.max_features = 4
        cfg.obs.text_buckets = 4
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.model.discrete_dim = 0
        cfg.model.goal_dim = 4
        cfg.model.goal_conditioned_heads = enabled
        cfg.train.batch_size = 2
        cfg.train.seq_len = 3
        return cfg

    def test_default_is_off_and_round_trips(self):
        self.assertFalse(ModelConfig().goal_conditioned_heads)
        with self.assertRaisesRegex(ValueError, 'goal_conditioned_heads'):
            ModelConfig(goal_conditioned_heads='yes')
        cfg = self._cfg(True)
        restored = Config.from_dict(cfg.to_dict())
        self.assertTrue(restored.model.goal_conditioned_heads)
        self.assertEqual(Soul(cfg).model.reward_head.goal_dim, 4)

    def test_goal_changes_output_and_is_required(self):
        import torch

        cfg = self._cfg(True)
        soul = Soul(cfg)
        h = torch.zeros(1, cfg.model.hidden_dim)
        z = torch.zeros(1, cfg.model.latent_dim)
        with self.assertRaisesRegex(ValueError, 'goal required'):
            soul.model.reward_head(h, z)
        with self.assertRaisesRegex(ValueError, 'goal required'):
            soul.model.continue_head(h, z)
        a = soul.model.reward_head(h, z, torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
        b = soul.model.reward_head(h, z, torch.tensor([[0.0, 1.0, 0.0, 0.0]]))
        self.assertEqual(a.shape, (1,))
        self.assertNotEqual(float(a), float(b))

    def test_trainer_passes_goal_when_enabled(self):
        import numpy as np

        cfg = self._cfg(True)
        soul = Soul(cfg)
        rng = np.random.default_rng(7)
        seq = cfg.train.seq_len
        batch = {
            'values': rng.normal(size=(2, seq + 1, cfg.obs.max_features)).astype(np.float32),
            'masks': np.ones((2, seq + 1, cfg.obs.max_features), np.float32),
            'texts': np.zeros((2, seq + 1, cfg.obs.text_buckets), np.float32),
            'actions': rng.normal(size=(2, seq, cfg.model.action_dim)).astype(np.float32),
            'rewards': rng.normal(size=(2, seq)).astype(np.float32),
            'continues': np.ones((2, seq), np.float32),
            'goals': rng.normal(size=(2, seq, cfg.model.goal_dim)).astype(np.float32),
            'valid': np.ones((2, seq), np.float32),
        }
        losses = soul.trainer.update(batch)
        self.assertTrue(np.isfinite(losses['reward']))
        self.assertTrue(np.isfinite(losses['continue']))


class RewardStatsGuardTests(unittest.TestCase):
    def test_collapsed_reward_scale_does_not_explode_the_target(self):
        import numpy as np
        from soul.memory import Episode

        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.model.discrete_dim = 0
        cfg.model.goal_dim = 2
        cfg.train.batch_size = 2
        cfg.train.seq_len = 4
        cfg.train.imagine_horizon = 2
        soul = Soul(cfg)

        enc = soul.enc.encode({'time': 0.0, 'x': 0.0})
        ep = Episode()
        for _ in range(6):
            ep.append(enc, np.zeros(1, np.float32), 1.0, 1.0,
                      np.zeros(cfg.model.goal_dim, np.float32))
        soul.replay.add_episode(ep)
        batch = soul.replay.sample(1, np.random.default_rng(0))
        soul.trainer._reward_stats['std'] = 1e-6

        losses = soul.trainer.update(batch)
        self.assertLess(losses['reward'], 20.0)
        self.assertTrue(np.isfinite(losses['total']))
class CemActionShapeTests(unittest.TestCase):
    def test_cem_handles_discrete_and_mixed_actions(self):
        import torch
        from soul.plan import cem_first_action

        for action_dim, discrete_dim in ((3, 3), (4, 2)):
            with self.subTest(action_dim=action_dim, discrete_dim=discrete_dim):
                cfg = Config()
                cfg.model.hidden_dim = 8
                cfg.model.latent_dim = 4
                cfg.model.action_dim = action_dim
                cfg.model.discrete_dim = discrete_dim
                cfg.train.batch_size = 2
                cfg.train.seq_len = 2
                soul = Soul(cfg)

                action = cem_first_action(
                    soul,
                    torch.zeros(1, cfg.model.hidden_dim),
                    torch.zeros(1, cfg.model.latent_dim),
                    horizon=2, iters=1, pop=4, elite=2,
                    act_lo=-1.0, act_hi=1.0)

                self.assertEqual(tuple(action.shape), (1, action_dim))
                self.assertTrue(bool(torch.isfinite(action).all()))
    def test_cem_samples_each_action_dimension_independently(self):
        import torch
        from soul.plan import cem_first_action

        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 4
        cfg.model.discrete_dim = 0
        cfg.train.batch_size = 2
        cfg.train.seq_len = 2
        soul = Soul(cfg)

        seen = []
        original = soul.model.action_effect_head.forward

        def spy(hidden, latent, action):
            if not seen:
                seen.append(action.detach().cpu().clone())
            return original(hidden, latent, action)

        soul.model.action_effect_head.forward = spy
        torch.manual_seed(0)
        cem_first_action(
            soul,
            torch.zeros(1, cfg.model.hidden_dim),
            torch.zeros(1, cfg.model.latent_dim),
            horizon=1, iters=1, pop=4, elite=2,
            act_lo=-1.0, act_hi=1.0)

        candidates = seen[0]
        self.assertEqual(tuple(candidates.shape), (4, 4))
        self.assertGreater(
            float((candidates - candidates[:, :1]).abs().mean()), 1e-3)

class DatasetIngestTests(unittest.TestCase):
    def test_ingest_sample_csv_builds_replay_episodes(self):
        import tempfile
        from pathlib import Path

        from soul.dataset import ingest, make_sample_csv

        path = Path(tempfile.mkdtemp()) / 'sample.csv'
        make_sample_csv(str(path), n_ep=2, length=6)
        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.model.discrete_dim = 0
        cfg.train.batch_size = 2
        cfg.train.seq_len = 4
        soul = Soul(cfg)

        self.assertEqual(ingest(soul, str(path)), 2)
        self.assertEqual(len(soul.replay.episodes), 2)
        self.assertIn('position', soul.obs_norm)

    def test_ingest_rejects_actions_outside_applied_bounds(self):
        from soul.dataset import to_episodes

        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 3
        cfg.model.discrete_dim = 2
        cfg.model.goal_dim = 2
        cfg.train.batch_size = 2
        cfg.train.seq_len = 2
        soul = Soul(cfg)
        eps = [{
            'obs': [{'x': 0.1}],
            'act': [np.array([0.5, 1.0, 0.0], np.float32)],
            'rew': [0.0],
            'done': [True],
        }]
        self.assertEqual(len(to_episodes(soul, eps, 2)), 1)

        eps[0]['act'][0][0] = 1.5
        with self.assertRaises(ValueError):
            to_episodes(soul, eps, 2)

    def test_set_goal_validates_dimension(self):
        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.model.goal_dim = 2
        soul = Soul(cfg)

        # Valid goal
        soul.set_goal(np.array([0.5, -0.2], np.float32))
        self.assertEqual(soul._goal.shape, (1, 2))

        # Invalid goal dimension
        with self.assertRaisesRegex(ValueError, 'goal dimension'):
            soul.set_goal(np.array([0.1, 0.2, 0.3], np.float32))

    def test_observe_validates_goal_dimension(self):
        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.model.goal_dim = 2
        soul = Soul(cfg)

        # Valid goal in observe
        soul.observe({'x': 0.1}, np.zeros(1, np.float32), 0.0, False,
                     goal=np.array([0.5, -0.2], np.float32))

        # Invalid goal dimension in observe
        with self.assertRaisesRegex(ValueError, 'goal dimension'):
            soul.observe({'x': 0.1}, np.zeros(1, np.float32), 0.0, False,
                         goal=np.array([0.1, 0.2, 0.3], np.float32))

    def test_ingest_rejects_nonfinite_rewards(self):
        from soul.dataset import to_episodes

        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.train.seq_len = 2
        soul = Soul(cfg)
        eps = [{
            'obs': [{'x': 0.1}],
            'act': [np.zeros(1, np.float32)],
            'rew': [0.0],
            'done': [True],
        }]
        for reward in (float('nan'), float('inf'), float('-inf')):
            with self.subTest(reward=reward):
                eps[0]['rew'][0] = reward
                with self.assertRaisesRegex(ValueError, 'rewards'):
                    to_episodes(soul, eps, 0)

class ObservationNormRuntimeTests(unittest.TestCase):
    def _make_soul(self):
        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.model.discrete_dim = 0
        cfg.model.goal_dim = 2
        cfg.train.batch_size = 2
        cfg.train.seq_len = 4
        return Soul(cfg)

    def test_planning_and_observing_use_dataset_normalization(self):
        soul = self._make_soul()
        soul.obs_norm = {'temperature': {'mean': 20.0, 'std': 0.5}}
        seen = []
        original = soul.enc.encode

        def spy(observation):
            seen.append(observation)
            return original(observation)

        soul.enc.encode = spy
        soul.plan_action({'temperature': 21.0}, n_samples=2)
        soul.observe({'temperature': 22.0}, np.zeros(1, np.float32),
                     0.0, False, record=False)

        temps = sorted(round(float(o['temperature']), 6) for o in seen)
        self.assertEqual(temps, [2.0, 2.0, 4.0])

    def test_checkpoint_preserves_runtime_normalization(self):
        import tempfile
        from pathlib import Path

        soul = self._make_soul()
        soul.obs_norm = {'temperature': {'mean': 20.0, 'std': 0.5}}
        path = Path(tempfile.mkdtemp()) / 'soul.pt'
        soul.save(str(path))

        loaded = self._make_soul()
        loaded.load(str(path), trusted=True)
        seen = []
        original = loaded.enc.encode

        def spy(observation):
            seen.append(observation)
            return original(observation)

        loaded.enc.encode = spy
        loaded.plan_action({'temperature': 21.0}, n_samples=2)

        self.assertTrue(seen)
        self.assertAlmostEqual(seen[0]['temperature'], 2.0)

class SafeWeightsCheckpointTests(unittest.TestCase):
    def test_safe_weights_round_trip_for_inference(self):
        from pathlib import Path
        import tempfile
        import torch

        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.model.discrete_dim = 0
        soul = Soul(cfg)
        soul._encode_observation({'temperature': 20.0})
        soul.obs_norm = {'temperature': {'mean': 20.0, 'std': 0.5}}
        path = Path(tempfile.mkdtemp()) / 'safe-weights.pt'

        soul.save_safe_weights(str(path))
        loaded = Soul.from_safe_weights(str(path))

        self.assertEqual(loaded.enc.schema, soul.enc.schema)
        self.assertEqual(loaded.obs_norm, soul.obs_norm)
        self.assertEqual(loaded.replay.size, 0)
        for key, value in soul.model.state_dict().items():
            self.assertTrue(torch.equal(loaded.model.state_dict()[key], value))

    def test_safe_weights_rejects_malformed_normalization(self):
        from pathlib import Path
        import tempfile
        import torch

        soul = Soul(Config())
        path = Path(tempfile.mkdtemp()) / 'safe-weights.pt'
        soul.save_safe_weights(str(path))
        payload = torch.load(path, weights_only=True)

        for stats in ({}, {'mean': 0.0, 'std': 0.0},
                      {'mean': float('nan'), 'std': 1.0}):
            payload['obs_norm'] = {'temperature': stats}
            torch.save(payload, path)
            with self.subTest(stats=stats):
                with self.assertRaisesRegex(ValueError, 'normalization'):
                    Soul.from_safe_weights(str(path))

    def test_encoder_schema_rejects_invalid_slots(self):
        from soul.obs import ObsEncoder

        enc = ObsEncoder()
        for schema in ({'a': 0, 'b': 0}, {'a': 999999}, {'a': '0'}, []):
            with self.subTest(schema=schema):
                with self.assertRaisesRegex(ValueError, 'schema'):
                    enc.load_schema(schema)

    def test_safe_weights_rejects_duplicate_schema_slots(self):
        from pathlib import Path
        import tempfile
        import torch

        soul = Soul(Config())
        path = Path(tempfile.mkdtemp()) / 'safe-weights.pt'
        soul.save_safe_weights(str(path))
        payload = torch.load(path, weights_only=True)
        payload['enc_schema'] = {'temperature': 0, 'pressure': 0}
        torch.save(payload, path)

        with self.assertRaisesRegex(ValueError, 'schema'):
            Soul.from_safe_weights(str(path))

    def test_safe_weights_refuses_legacy_pickle_checkpoint(self):
        from pathlib import Path
        import tempfile

        soul = Soul(Config())
        path = Path(tempfile.mkdtemp()) / 'legacy.pt'
        soul.save(str(path))

        with self.assertRaisesRegex(ValueError, 'invalid safe-weights file'):
            Soul.from_safe_weights(str(path))


class CheckpointReplayStateTests(unittest.TestCase):
    def test_checkpoint_restores_replay_size_and_open_episode(self):
        from pathlib import Path

        from soul.memory import Episode

        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.model.discrete_dim = 0
        cfg.model.goal_dim = 2
        cfg.train.batch_size = 2
        cfg.train.seq_len = 2
        cfg.train.replay_capacity = 10
        soul = Soul(cfg)

        def episode(length):
            ep = Episode()
            enc = soul.enc.encode({'x': 0.0})
            for _ in range(length):
                ep.append(enc, np.zeros(1, np.float32), 0.0, 1.0,
                          np.zeros(cfg.model.goal_dim, np.float32))
            return ep

        soul.replay.add_episode(episode(3))
        soul.replay.add_episode(episode(3))
        soul._cur_ep = episode(2)

        path = Path(tempfile.mkdtemp()) / 'soul.pt'
        soul.save(str(path))
        loaded = Soul(cfg, checkpoint=str(path), trusted_checkpoint=True)

        self.assertEqual(loaded.replay.size, 6)
        self.assertEqual(len(loaded._cur_ep), 2)
        loaded.replay.add_episode(episode(5))
        self.assertEqual(len(loaded.replay.episodes), 2)
        self.assertEqual(loaded.replay.size, 8)

class EvalStateTests(unittest.TestCase):
    def test_evaluation_does_not_advance_the_global_step_counter(self):
        from soul.eval import _evaluate_soul

        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.model.discrete_dim = 0
        cfg.model.goal_dim = 4
        cfg.model.plan_samples = 0
        cfg.train.batch_size = 2
        cfg.train.seq_len = 2
        soul = Soul(cfg)
        soul.steps = 7

        result = _evaluate_soul(soul, seed=0, episodes=1, steps=3)

        self.assertIn('deterministic', result)
        self.assertEqual(soul.steps, 7)

    def test_evaluation_restores_runtime_action_history(self):
        from soul.eval import _evaluate_soul

        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.model.discrete_dim = 0
        cfg.model.goal_dim = 4
        cfg.model.plan_samples = 0
        cfg.train.batch_size = 2
        cfg.train.seq_len = 2
        soul = Soul(cfg)
        seeded = np.array([0.25], dtype=np.float32)
        soul._recent_actions = [seeded]

        _evaluate_soul(soul, seed=0, episodes=1, steps=3)

        self.assertEqual(len(soul._recent_actions), 1)
        np.testing.assert_array_equal(soul._recent_actions[0], seeded)

class DiscreteSkillBlendTests(unittest.TestCase):
    def test_conflicting_skill_does_not_override_discrete_policy_choice(self):
        import torch

        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 3
        cfg.model.discrete_dim = 3
        cfg.model.goal_dim = 2
        cfg.model.plan_samples = 0
        cfg.train.batch_size = 2
        cfg.train.seq_len = 2
        soul = Soul(cfg)
        soul.model.policy_head.sample = (
            lambda mean, logstd, logits, deterministic=False:
            torch.tensor([[0.0, 1.0, 0.0]]))
        # A real categorical skill that conflicts with the policy must not be
        # blended as if its one-hot vector were a calibrated probability prior.
        soul.recall_skill_action = (
            lambda observation: np.array([1.0, 0.0, 0.0], np.float32))

        action = soul.act({'x': 0.0}, deterministic=True)

        np.testing.assert_array_equal(action, np.array([0.0, 1.0, 0.0], np.float32))

    def test_skill_bias_blends_continuous_prefix_only_for_mixed_actions(self):
        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 4
        cfg.model.discrete_dim = 3
        cfg.model.goal_dim = 2
        cfg.train.batch_size = 2
        cfg.train.seq_len = 2
        soul = Soul(cfg)

        action = np.array([0.2, 0.0, 1.0, 0.0], np.float32)
        skill = np.array([0.8, 1.0, 0.0, 0.0], np.float32)
        blended = soul._blend_skill_action(action, skill)

        np.testing.assert_allclose(
            blended, np.array([0.38, 0.0, 1.0, 0.0], np.float32),
            rtol=1e-6, atol=1e-6,
        )
class RewardStatsWarmupTests(unittest.TestCase):
    def test_reward_scale_is_frozen_after_warmup(self):
        from soul.memory import Episode

        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.model.discrete_dim = 0
        cfg.model.goal_dim = 2
        cfg.train.batch_size = 2
        cfg.train.seq_len = 4
        cfg.train.imagine_horizon = 2
        soul = Soul(cfg)

        ep = Episode()
        enc = soul.enc.encode({'x': 0.0})
        for _ in range(6):
            ep.append(enc, np.zeros(1, np.float32), 1.0, 1.0,
                      np.zeros(cfg.model.goal_dim, np.float32))
        soul.replay.add_episode(ep)
        batch = soul.replay.sample(1, np.random.default_rng(0))

        soul.trainer._reward_stats.update({'mean': 0.0, 'std': 1.0})
        soul.trainer.updates = 200

        soul.trainer.update(batch)

        self.assertEqual(soul.trainer._reward_stats['mean'], 0.0)
        self.assertEqual(soul.trainer._reward_stats['std'], 1.0)


class RewardSampleWeightTests(unittest.TestCase):
    def test_nonzero_rewards_get_four_times_weight(self):
        import torch

        from soul.trainer import reward_sample_weight

        rewards = torch.tensor([[0.0, 0.1, -0.2, 0.0]])
        weights = reward_sample_weight(rewards)
        torch.testing.assert_close(
            weights,
            torch.tensor([[1.0, 5.0, 5.0, 1.0]]) / 3.0,
            rtol=1e-6, atol=1e-6)
        self.assertAlmostEqual(float(weights.mean()), 1.0, places=6)


class PlanValueBootstrapTests(unittest.TestCase):
    def _make_soul(self):
        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.model.discrete_dim = 0
        cfg.model.goal_dim = 2
        cfg.model.plan_samples = 4
        cfg.model.plan_value_weight = 0.0  # each value test sets its own weight
        cfg.train.batch_size = 2
        cfg.train.seq_len = 4
        return Soul(cfg)

    def test_plan_value_weight_is_validated(self):
        self.assertEqual(ModelConfig().plan_value_weight, 2.0)
        for value in (-0.1, float('nan'), float('inf'), True):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, 'plan_value_weight'):
                    ModelConfig(plan_value_weight=value)

    def test_zero_weight_does_not_call_the_value_head(self):
        soul = self._make_soul()
        calls = []
        original = soul.model.value_head.forward

        def spy(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        soul.model.value_head.forward = spy
        soul.plan_action({'x': 0.0}, n_samples=4)

        self.assertEqual(calls, [])

    def test_positive_weight_adds_value_to_planning(self):
        soul = self._make_soul()
        soul.cfg.model.plan_value_weight = 1.0
        calls = []
        original = soul.model.value_head.forward

        def spy(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        soul.model.value_head.forward = spy
        action = soul.plan_action({'x': 0.0}, n_samples=4)

        self.assertGreater(len(calls), 0)
        self.assertEqual(action.shape, (1,))
        self.assertTrue(np.all(np.isfinite(action)))

    def test_positive_weight_changes_the_selected_action(self):
        import torch

        soul = self._make_soul()
        soul.model.reward_head.forward = lambda h, z: torch.zeros(h.shape[0])
        soul.model.value_head.forward = (
            lambda h, z, g: torch.tensor([0.0, 5.0, 0.0, 0.0]))

        def sample_each_candidate():
            values = iter(range(4))

            def fake_sample(mean, logstd, logits, deterministic=False):
                return torch.tensor([[float(next(values))]])

            return fake_sample

        soul.cfg.model.plan_value_weight = 0.0
        soul.model.policy_head.sample = sample_each_candidate()
        baseline = soul.plan_action({'x': 0.0}, n_samples=4)

        soul.reset_state()
        soul.cfg.model.plan_value_weight = 1.0
        soul.model.policy_head.sample = sample_each_candidate()
        chosen = soul.plan_action({'x': 0.0}, n_samples=4)

        # Zero value weight keeps the first tied candidate; the value head
        # makes candidate 1 strictly better, so the planner must switch.
        self.assertAlmostEqual(float(baseline[0]), 0.0, places=6)
        self.assertAlmostEqual(float(chosen[0]), 1.0, places=6)

    def test_plan_value_weight_round_trips_through_config(self):
        cfg = Config()
        cfg.model.plan_value_weight = 0.25
        restored = Config.from_dict(cfg.to_dict())
        self.assertEqual(restored.model.plan_value_weight, 0.25)

    def test_planner_flags_are_validated(self):
        self.assertTrue(ModelConfig().plan_clip_actions)
        self.assertFalse(ModelConfig().plan_rollout)
        for name in ('plan_clip_actions', 'plan_rollout'):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, name):
                    ModelConfig(**{name: 1})

    def test_planner_flags_round_trip_through_config(self):
        cfg = Config()
        cfg.model.plan_clip_actions = False
        cfg.model.plan_rollout = True
        restored = Config.from_dict(cfg.to_dict())
        self.assertFalse(restored.model.plan_clip_actions)
        self.assertTrue(restored.model.plan_rollout)

    def test_plan_clip_actions_returns_the_applied_action(self):
        import torch

        soul = self._make_soul()
        soul.model.policy_head.sample = lambda *a, **k: torch.tensor([[5.0]])
        action = soul.plan_action({'x': 0.0}, n_samples=4)
        self.assertAlmostEqual(float(action[0]), 1.0, places=6)

        soul.cfg.model.plan_clip_actions = False
        soul.reset_state()
        raw = soul.plan_action({'x': 0.0}, n_samples=4)
        self.assertAlmostEqual(float(raw[0]), 5.0, places=6)

    def test_plan_rollout_adds_lookahead_steps(self):
        def step_calls(soul):
            calls = [0]
            original = soul.model.dynamics.step

            def spy(*args, **kwargs):
                calls[0] += 1
                return original(*args, **kwargs)

            soul.model.dynamics.step = spy
            soul.plan_action({'x': 0.0}, n_samples=4)
            return calls[0]

        soul = self._make_soul()
        self.assertEqual(step_calls(soul), 2)

        soul = self._make_soul()
        soul.cfg.model.plan_elite = 2
        soul.cfg.model.plan_horizon = 3
        soul.cfg.model.plan_rollout = True
        self.assertEqual(step_calls(soul), 4)

    # ------------------------------------------------------------------
    # Planner distillation
    # ------------------------------------------------------------------
    def _batch(self, soul, planner, planner_value=0.5):
        cfg = soul.cfg
        b, seq = 2, cfg.train.seq_len
        batch = {
            'values': np.zeros((b, seq + 1, cfg.obs.max_features), np.float32),
            'masks': np.ones((b, seq + 1, cfg.obs.max_features), np.float32),
            'texts': np.zeros((b, seq + 1, cfg.obs.text_buckets), np.float32),
            'actions': np.zeros((b, seq, cfg.model.action_dim), np.float32),
            'rewards': np.full((b, seq), -0.5, np.float32),
            'continues': np.ones((b, seq), np.float32),
            'goals': np.zeros((b, seq, cfg.model.goal_dim), np.float32),
            'valid': np.ones((b, seq), np.float32),
        }
        if planner:
            batch['planner_actions'] = np.full(
                (b, seq + 1, cfg.model.action_dim), planner_value, np.float32)
            batch['planner_valid'] = np.ones((b, seq + 1), np.float32)
        return batch

    @staticmethod
    def _batch_policy_mean(soul, batch):
        import torch

        m = soul.model
        obs_in = torch.cat([
            torch.as_tensor(batch['values'], dtype=torch.float32),
            torch.as_tensor(batch['masks'], dtype=torch.float32),
            torch.as_tensor(batch['texts'], dtype=torch.float32),
        ], dim=-1)
        actions = torch.as_tensor(batch['actions'], dtype=torch.float32)
        valid = torch.as_tensor(batch['valid'], dtype=torch.float32)
        goals = torch.as_tensor(batch['goals'], dtype=torch.float32)
        out = m.dynamics.observe_sequence(
            obs_in[:, :actions.shape[1]], actions, m.encoder, valid)
        with torch.no_grad():
            mean, _, _ = m.policy_head(out['h_seq'], out['z_seq'], goals)
        return float(mean.mean())

    def test_plan_distill_weight_is_validated_and_round_trips(self):
        self.assertEqual(ModelConfig().plan_distill_weight, 0.0)
        for value in (-1.0, float('nan'), float('inf'), True):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, 'plan_distill_weight'):
                    ModelConfig(plan_distill_weight=value)
        cfg = Config()
        cfg.model.plan_distill_weight = 0.5
        restored = Config.from_dict(cfg.to_dict())
        self.assertEqual(restored.model.plan_distill_weight, 0.5)

    def test_plan_distill_target_is_stored_and_clipped(self):
        import torch

        soul = self._make_soul()
        soul.cfg.model.plan_distill_weight = 1.0
        soul.model.policy_head.sample = lambda *a, **k: torch.tensor([[5.0]])
        action = soul.plan_action({'x': 0.0}, n_samples=4)

        self.assertAlmostEqual(float(action[0]), 1.0, places=6)
        self.assertIsNotNone(soul._planner_cont_action)
        self.assertAlmostEqual(
            float(soul._planner_cont_action[0]), 1.0, places=6)

        soul.reset_state()
        soul.cfg.model.plan_clip_actions = False
        soul.model.policy_head.sample = lambda *a, **k: torch.tensor([[5.0]])
        soul.plan_action({'x': 0.0}, n_samples=4)
        self.assertAlmostEqual(
            float(soul._planner_cont_action[0]), 5.0, places=6)

    def test_plan_distill_is_noop_when_weight_is_zero(self):
        soul = self._make_soul()
        losses = soul.trainer.update(self._batch(soul, planner=False))
        self.assertEqual(losses['distill'], 0.0)

    def test_plan_distill_moves_policy_mean_toward_target(self):
        soul = self._make_soul()
        soul.cfg.model.plan_distill_weight = 2.0
        soul.cfg.train.w_policy = 0.0
        soul.cfg.train.entropy_weight = 0.0
        soul.cfg.train.imagine_horizon = 2
        # The policy group is the third Adam group (representation, heads, policy).
        soul.trainer.optimizer.param_groups[2]['lr'] = 0.01

        batch = self._batch(soul, planner=True, planner_value=0.5)
        before = self._batch_policy_mean(soul, batch)
        for _ in range(40):
            losses = soul.trainer.update(batch)
            self.assertTrue(np.isfinite(losses['distill']))
        after = self._batch_policy_mean(soul, batch)

        self.assertGreater(after, before + 0.1)

class PolicyGradientFineTuneTests(unittest.TestCase):
    def _make_soul(self):
        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.model.discrete_dim = 0
        cfg.model.goal_dim = 4
        cfg.train.seq_len = 4
        return Soul(cfg)

    def test_rollout_has_one_row_per_step_with_finite_returns(self):
        from scripts.experiment_policy_gradient import rollout

        rows, returns, total = rollout(self._make_soul(), seed=11, steps=4)
        self.assertEqual(len(rows), len(returns))
        self.assertTrue(0 < len(rows) <= 4)
        self.assertTrue(np.isfinite(returns).all())
        self.assertTrue(np.isfinite(total))

    def test_train_moves_the_policy_and_reports_a_finite_loss(self):
        import types

        import torch

        from scripts.experiment_policy_gradient import train

        soul = self._make_soul()
        before = [p.detach().clone()
                  for p in soul.model.policy_head.parameters()]
        args = types.SimpleNamespace(iterations=1, episodes=1, steps=3,
                                     gamma=0.99, lr=1e-3, train_seed=0,
                                     train_seed_offset=12000)
        history = train(soul, args)
        self.assertEqual(len(history), 1)
        self.assertTrue(np.isfinite(history[0]))
        after = list(soul.model.policy_head.parameters())
        self.assertTrue(any(not torch.equal(a, b)
                            for a, b in zip(before, after)))


class PolicyStdFloorTests(unittest.TestCase):
    def test_min_policy_std_is_configurable_and_round_trips(self):
        self.assertEqual(ModelConfig().min_policy_std, 0.6)
        for value in (0.0, -0.1, float('nan'), float('inf'), True):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, 'min_policy_std'):
                    ModelConfig(min_policy_std=value)
        cfg = Config()
        cfg.model.min_policy_std = 0.15
        restored = Config.from_dict(cfg.to_dict())
        self.assertEqual(restored.model.min_policy_std, 0.15)
        self.assertAlmostEqual(Soul(cfg).model.policy_head.min_std, 0.15)

    def test_sample_and_entropy_use_the_configured_floor(self):
        import math

        import torch

        cfg = Config()
        cfg.model.min_policy_std = 0.15
        head = Soul(cfg).model.policy_head
        mean = torch.zeros(1, head.cont_dim)
        logstd = torch.full((1, head.cont_dim), -8.0)
        with torch.no_grad():
            samples = torch.stack(
                [head.sample(mean, logstd, None) for _ in range(4000)])
        self.assertAlmostEqual(float(samples.std()), 0.15, delta=0.01)
        ent = head.entropy(logstd, None)
        want = head.cont_dim * (
            0.5 * math.log(2 * math.pi * math.e) + math.log(0.15))
        self.assertAlmostEqual(float(ent[0]), want, places=4)


class BehaviourCloningTests(unittest.TestCase):
    def test_bc_weight_defaults_off_and_round_trips(self):
        self.assertEqual(ModelConfig().bc_weight, 0.0)
        for value in (-1.0, float('nan'), float('inf'), True):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, 'bc_weight'):
                    ModelConfig(bc_weight=value)
        cfg = Config()
        cfg.model.bc_weight = 0.5
        restored = Config.from_dict(cfg.to_dict())
        self.assertEqual(restored.model.bc_weight, 0.5)

    def test_build_cfg_seed_reaches_soul_initialisation(self):
        import torch

        from scripts.experiment_minicraft_control import build_cfg

        a = Soul(build_cfg(seed=3))
        b = Soul(build_cfg(seed=3))
        c = Soul(build_cfg(seed=4))
        pa = [p.detach().clone() for p in a.model.parameters()]
        pb = [p.detach().clone() for p in b.model.parameters()]
        pc = [p.detach().clone() for p in c.model.parameters()]
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(pa, pb)))
        self.assertTrue(any(not torch.equal(x, y) for x, y in zip(pa, pc)))

    def test_dagger_labels_pre_step_state_and_steps_with_policy(self):
        from minicraft import (MiniCraftEnv, MiniCraftExpert,
                               MiniCraftSafetyController)
        from scripts.experiment_minicraft_control import ACTIONS, collect_dagger

        class _StubSoul:
            class _Enc:
                def encode(self, obs):
                    return None

            def __init__(self):
                self.cfg = Config()
                self.enc = self._Enc()

            def reset_state(self):
                pass

            def set_goal(self, goal):
                pass

            def act(self, obs, deterministic=False):
                self.assert_deterministic = deterministic
                vector = np.zeros(ACTIONS, np.float32)
                vector[0] = 1.0  # noop, so the environment stays at spawn
                return vector

            def observe(self, *args, **kwargs):
                pass

        rolled = collect_dagger(_StubSoul(), [0], max_steps=3)
        rows = rolled["trajectories"][0]["rows"]
        self.assertEqual(len(rows), 3)

        # Replay the same noop steps and require the stored label to be the
        # expert action for the state at which it was recorded (pre-step).
        env = MiniCraftEnv(seed=0)
        expert = MiniCraftExpert("T_wood")
        safety = MiniCraftSafetyController()
        labels = []
        for _ in range(3):
            obs = env.observe()
            label = int(safety.filter(
                obs, expert.expert_action(obs, env)).applied_action)
            labels.append(label)
            env.step(0)
        self.assertEqual([row["action"] for row in rows], labels)
        self.assertTrue(any(action != 0 for action in labels))
        self.assertEqual(sum(rolled["label_counts"]), 3)

    def test_task_argument_reaches_success_key_and_target_metric(self):
        from scripts.experiment_minicraft_control import TARGET_ITEM, run_episode

        self.assertEqual(set(TARGET_ITEM), {"T_wood", "T_tools", "T_iron"})
        # The random arm needs no model. This guards the task plumbing: the
        # success key and the target-item metric must follow `--task` instead
        # of raising KeyError on a hard-coded T_wood.
        row = run_episode(None, "random", 1360, max_ticks=5, task="T_iron")
        self.assertEqual(row["seed"], 1360)
        self.assertIn("target", row)
        self.assertEqual(row["target"], 0)
        self.assertEqual(row["wood"], 0)

    def test_bc_learns_a_constant_discrete_action(self):
        import torch

        cfg = Config(device='cpu')
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = cfg.model.discrete_dim = 5
        cfg.model.plan_samples, cfg.model.plan_elite = 4, 2
        cfg.model.bc_weight = 1.0
        cfg.train.batch_size = 2
        cfg.train.seq_len = 4
        cfg.train.updates_per_batch = 1
        cfg.train.imagine_horizon = 1
        cfg.train.policy_lr = 1e-2
        cfg.train.w_policy = 0.0
        cfg.train.w_value = 0.0
        cfg.train.entropy_weight = 0.0
        soul = Soul(cfg)

        batch = _constant_discrete_batch(cfg, target=3)
        torch.manual_seed(0)
        first = soul.trainer.update(batch)['bc']
        for _ in range(79):
            last = soul.trainer.update(batch)
        self.assertLess(last['bc'], first)
        self.assertLess(last['bc'], 0.05)
        h = torch.zeros(1, cfg.model.hidden_dim)
        z = torch.zeros(1, cfg.model.latent_dim)
        g = torch.zeros(1, cfg.model.goal_dim)
        with torch.no_grad():
            _, _, logits = soul.model.policy_head(h, z, g)
        self.assertEqual(int(logits.argmax(-1)), 3)

    def test_bc_chunk_is_opt_in_and_learns_chunked_targets(self):
        import torch

        self.assertEqual(ModelConfig().bc_chunk, 1)
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, 'bc_chunk'):
                    ModelConfig(bc_chunk=value)

        cfg = Config(device='cpu')
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = cfg.model.discrete_dim = 5
        cfg.model.plan_samples, cfg.model.plan_elite = 4, 2
        cfg.model.bc_weight = 1.0
        cfg.model.bc_chunk = 3
        cfg.train.batch_size = 2
        cfg.train.seq_len = 4
        cfg.train.updates_per_batch = 1
        cfg.train.imagine_horizon = 1
        cfg.train.policy_lr = 1e-2
        cfg.train.w_policy = 0.0
        cfg.train.w_value = 0.0
        cfg.train.entropy_weight = 0.0
        soul = Soul(cfg)

        # Execution path still returns a flat (..., discrete_dim) logits tensor.
        h = torch.zeros(1, cfg.model.hidden_dim)
        z = torch.zeros(1, cfg.model.latent_dim)
        g = torch.zeros(1, cfg.model.goal_dim)
        with torch.no_grad():
            _, _, logits = soul.model.policy_head(h, z, g)
            chunked = soul.model.policy_head.logits_chunk(h, z, g)
        self.assertEqual(tuple(logits.shape), (1, cfg.model.discrete_dim))
        self.assertEqual(tuple(chunked.shape),
                         (1, cfg.model.bc_chunk, cfg.model.discrete_dim))

        batch = _constant_discrete_batch(cfg, target=3)
        torch.manual_seed(0)
        first = soul.trainer.update(batch)['bc']
        for _ in range(79):
            last = soul.trainer.update(batch)
        self.assertLess(last['bc'], first)
        self.assertLess(last['bc'], 0.05)
        with torch.no_grad():
            _, _, logits = soul.model.policy_head(h, z, g)
        self.assertEqual(int(logits.argmax(-1)), 3)


    def test_real_rl_trains_policy_head_only(self):
        import torch

        from scripts import experiment_minicraft_control as harness

        RealEnv = harness.MiniCraftEnv

        class RewardShapedEnv:
            # Real MiniCraft env plus a deterministic reward sign flip, so a
            # 3-step episode has non-zero return variance and REINFORCE has
            # signal to learn from.
            def __init__(self, *args, **kwargs):
                self._env = RealEnv(*args, **kwargs)

            def __getattr__(self, name):
                return getattr(self._env, name)

            def observe(self):
                return self._env.observe()

            def step(self, action):
                obs, reward, done, info = self._env.step(action)
                shaped = reward + (0.1 if self._env.tick % 2 else -0.1)
                return obs, shaped, done, info

        cfg = Config(device='cpu')
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = cfg.model.discrete_dim = 9
        cfg.model.plan_samples, cfg.model.plan_elite = 4, 2
        cfg.train.policy_lr = 1e-2
        soul = Soul(cfg)
        policy_before = [p.detach().clone()
                         for p in soul.model.policy_head.parameters()]
        encoder_before = [p.detach().clone()
                          for p in soul.model.encoder.parameters()]

        with self.assertRaisesRegex(ValueError, 'episodes'):
            harness.train_real_rl(soul, [0], episodes=0, max_ticks=5,
                                  max_steps=2)
        with patch.object(harness, 'MiniCraftEnv', RewardShapedEnv):
            stats = harness.train_real_rl(soul, [0, 1], episodes=2,
                                          max_ticks=5, max_steps=3)
        self.assertEqual(stats['episodes'], 2)
        self.assertGreater(stats['steps'], 0)
        self.assertTrue(np.isfinite(stats['loss_last20_mean']))
        self.assertTrue(any(
            not torch.equal(before, after) for before, after
            in zip(policy_before, soul.model.policy_head.parameters())))
        self.assertTrue(all(
            torch.equal(before, after) for before, after
            in zip(encoder_before, soul.model.encoder.parameters())))
        # The rollout-time planner override must be restored.
        self.assertEqual(soul.cfg.model.plan_samples, 4)

    def test_real_rl_edges_are_guarded(self):
        from scripts import experiment_minicraft_control as harness

        cfg = Config(device='cpu')
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = cfg.model.discrete_dim = 9
        soul = Soul(cfg)
        soul.model.policy_head.bc_chunk = 2
        with self.assertRaisesRegex(ValueError, 'bc_chunk'):
            harness.train_real_rl(soul, [0], episodes=1, max_ticks=5,
                                  max_steps=2)
        soul.model.policy_head.bc_chunk = 1

        class DoneEnv:
            # An episode that is already over has no rows; the update must be
            # skipped instead of crashing on torch.cat([]).
            def __init__(self, *args, **kwargs):
                self.done = True

            def observe(self):
                return np.zeros(cfg.obs.max_features, np.float32)

        with patch.object(harness, 'MiniCraftEnv', DoneEnv):
            stats = harness.train_real_rl(soul, [0], episodes=1,
                                          max_ticks=5, max_steps=2)
        self.assertEqual(stats['steps'], 0)
        self.assertTrue(np.isnan(stats['loss_last20_mean']))

    def test_policy_obs_is_opt_in_and_reaches_the_head(self):
        import torch

        self.assertEqual(ModelConfig().policy_obs, False)
        for value in (0, 1, 'yes', None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, 'policy_obs'):
                    ModelConfig(policy_obs=value)

        cfg = Config(device='cpu')
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = cfg.model.discrete_dim = 5
        cfg.model.plan_samples, cfg.model.plan_elite = 4, 2
        cfg.model.bc_weight = 1.0
        cfg.model.policy_obs = True
        cfg.train.batch_size = 2
        cfg.train.seq_len = 4
        cfg.train.updates_per_batch = 1
        cfg.train.imagine_horizon = 1
        cfg.train.policy_lr = 1e-2
        cfg.train.w_policy = 0.0
        cfg.train.w_value = 0.0
        cfg.train.entropy_weight = 0.0
        soul = Soul(cfg)
        in_dim = cfg.obs.max_features * 2 + cfg.obs.text_buckets
        self.assertEqual(soul.model.policy_head.obs_dim, in_dim)

        h = torch.zeros(1, cfg.model.hidden_dim)
        z = torch.zeros(1, cfg.model.latent_dim)
        g = torch.zeros(1, cfg.model.goal_dim)
        obs = torch.zeros(1, in_dim)
        # Imagined steps pass obs=None: zeros, no crash, same shape.
        with torch.no_grad():
            _, _, logits_none = soul.model.policy_head(h, z, g)
            _, _, logits_obs = soul.model.policy_head(h, z, g, obs)
        self.assertEqual(tuple(logits_none.shape), (1, cfg.model.discrete_dim))
        self.assertEqual(tuple(logits_obs.shape), (1, cfg.model.discrete_dim))

        batch = _constant_discrete_batch(cfg, target=3)
        torch.manual_seed(0)
        first = soul.trainer.update(batch)['bc']
        for _ in range(199):
            last = soul.trainer.update(batch)
        self.assertLess(last['bc'], first)
        self.assertLess(last['bc'], 0.05)
        # With all-zero (h, z, goal, obs) the exact argmax is arbitrary;
        # the point is BC trains and the obs path is wired.

        # Default off: the head keeps obs_dim 0 and old call sites work.
        cfg2 = Config(device='cpu')
        cfg2.model.hidden_dim = 8
        cfg2.model.latent_dim = 4
        cfg2.model.action_dim = cfg2.model.discrete_dim = 5
        cfg2.model.plan_samples, cfg2.model.plan_elite = 4, 2
        soul2 = Soul(cfg2)
        self.assertEqual(soul2.model.policy_head.obs_dim, 0)
        with torch.no_grad():
            _, _, logits2 = soul2.model.policy_head(h, z, g)
        self.assertEqual(tuple(logits2.shape), (1, cfg2.model.discrete_dim))


def _constant_discrete_batch(cfg, target=3):
    b, seq = 2, cfg.train.seq_len
    obs = np.ones((b, seq + 1, cfg.obs.max_features), np.float32)
    actions = np.tile(
        np.eye(cfg.model.action_dim, dtype=np.float32)[target], (b, seq, 1))
    return {
        'values': obs,
        'masks': np.ones_like(obs),
        'texts': np.zeros((b, seq + 1, cfg.obs.text_buckets), np.float32),
        'actions': actions,
        'rewards': np.zeros((b, seq), np.float32),
        'continues': np.ones((b, seq), np.float32),
        'goals': np.zeros((b, seq, cfg.model.goal_dim), np.float32),
        'valid': np.ones((b, seq), np.float32),
    }
