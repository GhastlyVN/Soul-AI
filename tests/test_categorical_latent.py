"""Categorical latent option (roadmap item M).

The default stays Gaussian. These tests only pin the mechanics the A/B run
depends on: config validation, grouped softmax shape/normalisation, the
straight-through sample, the categorical KL, and one real trainer update.
"""

import unittest

import numpy as np
import torch

from soul.config import Config, ModelConfig
from soul.model import categorical_probs, latent_mean, sample_latent
from soul.soul import Soul
from soul.trainer import _kl_categorical


class CategoricalConfigTests(unittest.TestCase):
    def test_default_stays_gaussian(self):
        cfg = ModelConfig()
        self.assertEqual(cfg.latent_kind, 'gaussian')
        self.assertEqual(cfg.cat_classes, 4)

    def test_rejects_unknown_kind(self):
        with self.assertRaisesRegex(ValueError, 'latent_kind'):
            ModelConfig(latent_kind='vq')

    def test_requires_divisible_latent(self):
        with self.assertRaisesRegex(ValueError, 'divisible'):
            ModelConfig(latent_dim=10, latent_kind='categorical',
                        cat_classes=4)
        ModelConfig(latent_dim=8, latent_kind='categorical', cat_classes=4)

    def test_rejects_bad_cat_classes(self):
        for value in (1, 0, True, 2.0):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, 'cat_classes'):
                    ModelConfig(cat_classes=value)


class CategoricalLatentMathTests(unittest.TestCase):
    def test_probs_normalise_within_each_group(self):
        logits = torch.randn(3, 8)
        probs = categorical_probs(logits, 4)
        self.assertEqual(tuple(probs.shape), (3, 8))
        groups = probs.reshape(3, 2, 4)
        torch.testing.assert_close(
            groups.sum(-1), torch.ones(3, 2), rtol=1e-6, atol=1e-6)
        self.assertTrue(bool((groups >= 0).all()))

    def test_mean_is_probs_and_sample_is_one_hot(self):
        logits = torch.randn(5, 8)
        torch.testing.assert_close(
            latent_mean(logits, 'categorical', 4),
            categorical_probs(logits, 4))
        sampled = sample_latent(logits, torch.zeros_like(logits),
                                'categorical', 4)
        groups = sampled.reshape(5, 2, 4)
        torch.testing.assert_close(
            groups.sum(-1), torch.ones(5, 2), rtol=1e-6, atol=1e-6)
        # Straight-through: one value per group sits at 1, the others at 0.
        self.assertTrue(bool(((groups >= -1e-6) & (groups <= 1 + 1e-6)).all()))
        torch.testing.assert_close(
            groups.max(-1).values, torch.ones(5, 2), rtol=1e-6, atol=1e-6)

    def test_gaussian_mean_and_sample_unchanged(self):
        mu = torch.randn(2, 6)
        lv = torch.zeros(2, 6)
        torch.testing.assert_close(latent_mean(mu, 'gaussian', 4), mu)
        with torch.random.fork_rng():
            torch.manual_seed(0)
            got = sample_latent(mu, lv, 'gaussian', 4)
            torch.manual_seed(0)
            want = mu + torch.randn_like(mu)
        torch.testing.assert_close(got, want)

    def test_sample_keeps_a_gradient_through_the_logits(self):
        logits = torch.randn(2, 8, requires_grad=True)
        z = sample_latent(logits, torch.zeros_like(logits),
                          'categorical', 4)
        z.sum().backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))

    def test_kl_is_zero_for_identical_and_positive_otherwise(self):
        logits = torch.randn(2, 3, 8)
        torch.testing.assert_close(
            _kl_categorical(logits, logits, 4),
            torch.zeros(2, 3), rtol=1e-6, atol=1e-6)
        other = torch.randn(2, 3, 8)
        kl = _kl_categorical(logits, other, 4)
        self.assertEqual(tuple(kl.shape), (2, 3))
        self.assertTrue(bool((kl > 0).all()))


class CategoricalTrainerTests(unittest.TestCase):
    def _batch(self, cfg, rng):
        seq = cfg.train.seq_len
        return {
            'values': rng.normal(
                size=(2, seq + 1, cfg.obs.max_features)).astype(np.float32),
            'masks': np.ones((2, seq + 1, cfg.obs.max_features), np.float32),
            'texts': np.zeros((2, seq + 1, cfg.obs.text_buckets), np.float32),
            'actions': rng.normal(
                size=(2, seq, cfg.model.action_dim)).astype(np.float32),
            'rewards': rng.normal(size=(2, seq)).astype(np.float32),
            'continues': np.ones((2, seq), np.float32),
            'goals': rng.normal(
                size=(2, seq, cfg.model.goal_dim)).astype(np.float32),
            'valid': np.ones((2, seq), np.float32),
        }

    def test_one_update_runs_with_the_categorical_latent(self):
        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 8
        cfg.model.cat_classes = 4
        cfg.model.latent_kind = 'categorical'
        cfg.model.action_dim = 1
        cfg.model.discrete_dim = 0
        cfg.model.goal_dim = 2
        cfg.train.batch_size = 2
        cfg.train.seq_len = 4
        cfg.train.imagine_horizon = 2
        soul = Soul(cfg)

        losses = soul.trainer.update(self._batch(cfg, np.random.default_rng(5)))

        self.assertEqual(soul.trainer.updates, 1)
        self.assertTrue(np.isfinite(losses['total']))
        self.assertTrue(np.isfinite(losses['kl']))
        self.assertTrue(np.isfinite(losses['recon']))


if __name__ == '__main__':
    unittest.main()
