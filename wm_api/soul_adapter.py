"""WorldModel adapter over the existing Soul implementation.

`imagine` delegates the prior rollout to `Dynamics.imagine_sequence` and
decodes its latent states. `uncertainty` reports the prior latent variance
that `Dynamics.imagine_sequence` already computes, averaged over latent
dimensions; it is a zero-extra-cost signal but is uncalibrated to any
observation-space threshold (see `uncertainty_status`). `surprise` returns a
raw masked one-step prediction MSE and is explicitly uncalibrated; it is
diagnostic only and must not be used as an intervention threshold without
separate calibration. `latent_surprise` returns the posterior/prior KL of the
latest observed step (a zero-extra-cost novelty signal in latent space); it is
also uncalibrated. `observe` additionally appends the raw surprise to a bounded rolling window and exposes a robust novelty threshold and flag (see `is_novel`); the window is a baseline for that raw signal, not a label-calibrated OOD probability.

Scalar integer actions are mapped to one-hot vectors when Soul has more than
one action input dimension. A one-dimensional action input receives the
scalar as a float. The adapter does not change Soul's policy output format.
"""

from copy import deepcopy
import time
from typing import Any, List, Optional, Sequence

import numpy as np
import torch

from .base import ImagineResult, LatentSnapshot, WorldModel


class SoulAdapter(WorldModel):
    """Expose a Soul instance through the small `WorldModel` protocol."""

    @classmethod
    def for_minicraft(cls, *, device: str = 'cpu', seed: int = 0,
                      hidden_dim: int = 96, latent_dim: int = 24):
        """Build a Soul configured for MiniCraft's nine categorical actions."""
        try:
            from soul.config import Config
            from soul.soul import Soul
        except ImportError:  # pragma: no cover - package-relative execution
            from ..soul.config import Config
            from ..soul.soul import Soul

        cfg = Config(device=device)
        cfg.model.action_dim = 9
        cfg.model.discrete_dim = 9
        cfg.model.hidden_dim = hidden_dim
        cfg.model.latent_dim = latent_dim
        cfg.train.seed = seed
        return cls(Soul(cfg))

    def __init__(self, soul):
        self.soul = soul
        self._tick = 0
        self._wm_h = None
        self._wm_z = None
        self._wm_prev_action = None
        self._pending_surprise = None
        self._pending_latent_surprise = None
        self.surprise_status = 'UNCALIBRATED_RAW_MASKED_MSE'
        self.latent_surprise_status = 'UNCALIBRATED_POSTERIOR_PRIOR_KL_NATS'
        self._surprise_history: List[float] = []
        self.calibration_window = 128
        self.calibration_min_samples = 8
        self.novelty_status = 'UNCALIBRATED_ROLLING_MEDIAN_MAD'

    def _encode_action(self, action: int) -> np.ndarray:
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise TypeError('WorldModel action must be an integer.')
        action_dim = self.soul.cfg.model.action_dim
        if action_dim == 1:
            return np.asarray([action], dtype=np.float32)
        if not 0 <= int(action) < action_dim:
            raise ValueError(f'action must be in [0, {action_dim - 1}].')
        encoded = np.zeros(action_dim, dtype=np.float32)
        encoded[int(action)] = 1.0
        return encoded

    def reset(self) -> None:
        self.soul.reset_state()
        self._tick = 0
        self._wm_h = None
        self._wm_z = None
        self._wm_prev_action = None
        self._pending_surprise = None
        self._pending_latent_surprise = None
        self._surprise_history.clear()

    def observe(self, obs: Any, action: int, reward: float,
                done: bool) -> None:
        # A pending KL belongs only to the immediately preceding observation.
        # Clear it before every transition so a terminal step cannot expose stale data.
        self._pending_latent_surprise = None
        encoded_action = self._encode_action(action)
        encoded_obs = self.soul._encode_observation(obs)
        current_h = self._wm_h if self._wm_h is not None else self.soul._h
        current_z = self._wm_z if self._wm_z is not None else self.soul._z
        if current_h is None or current_z is None:
            h, z = self.soul.model.dynamics.initial_state(1, self.soul.device)
        else:
            h = torch.as_tensor(current_h, device=self.soul.device).detach().clone()
            z = torch.as_tensor(current_z, device=self.soul.device).detach().clone()
        action_tensor = torch.as_tensor(
            encoded_action, dtype=torch.float32, device=self.soul.device).unsqueeze(0)
        with torch.no_grad():
            h_next, prior_mu, prior_lv = self.soul.model.dynamics.step(h, z, action_tensor)
            prediction = self.soul.model.decoder(h_next, prior_mu)['obs']
        self._pending_surprise = {
            'prediction': prediction.squeeze(0).cpu().numpy().astype(np.float32, copy=True),
            'values': encoded_obs['values'].copy(),
            'mask': encoded_obs['mask'].copy(),
            'text': encoded_obs['text'].copy(),
        }
        raw_surprise = self._masked_mse(
            self._pending_surprise['prediction'],
            self._pending_surprise['values'],
            self._pending_surprise['mask'],
            self.soul.cfg.obs.max_features,
        )
        if raw_surprise is not None:
            self._record_surprise(raw_surprise)
        self.soul.observe(obs, encoded_action, reward, done)
        if done:
            self._wm_h = None
            self._wm_z = None
            self._wm_prev_action = None
        else:
            encoded_vector = np.concatenate([
                encoded_obs['values'], encoded_obs['mask'], encoded_obs['text']])
            with torch.no_grad():
                posterior_mu, posterior_lv = self.soul.model.encoder(torch.as_tensor(
                    encoded_vector, dtype=torch.float32,
                    device=self.soul.device).unsqueeze(0))
                self._pending_latent_surprise = float(
                    self._kl_posterior_prior(
                        posterior_mu, posterior_lv, prior_mu, prior_lv).mean().item())
            self._wm_h = h_next.detach().clone()
            self._wm_z = posterior_mu.detach().clone()
            self._wm_prev_action = encoded_action.copy()
        self._tick += 1

    def snapshot(self) -> LatentSnapshot:
        """Deep-copy Soul's recurrent state and associated action/goal state."""
        def clone(value):
            if value is None:
                return None
            if isinstance(value, torch.Tensor):
                return value.detach().clone()
            if isinstance(value, np.ndarray):
                return value.copy()
            return deepcopy(value)

        payload = {
            'h': clone(self._wm_h if self._wm_h is not None else self.soul._h),
            'z': clone(self._wm_z if self._wm_z is not None else self.soul._z),
            'prev_action': clone(self._wm_prev_action
                                 if self._wm_prev_action is not None
                                 else self.soul._prev_action),
            'goal': clone(self.soul._goal),
        }
        return LatentSnapshot(payload=payload, tick=self._tick)

    def restore(self, snap: LatentSnapshot) -> None:
        """Restore copied recurrent state without aliasing the snapshot."""
        payload = snap.payload
        device = self.soul.device

        def clone_to_device(value):
            if value is None:
                return None
            if isinstance(value, torch.Tensor):
                return value.detach().clone().to(device)
            if isinstance(value, np.ndarray):
                return value.copy()
            return deepcopy(value)

        self.soul._h = clone_to_device(payload['h'])
        self.soul._z = clone_to_device(payload['z'])
        self.soul._prev_action = clone_to_device(payload['prev_action'])
        self.soul._goal = clone_to_device(payload['goal'])
        self._wm_h = clone_to_device(payload['h'])
        self._wm_z = clone_to_device(payload['z'])
        self._wm_prev_action = clone_to_device(payload['prev_action'])
        self._pending_surprise = None
        self._pending_latent_surprise = None
        self._tick = int(snap.tick)

    @staticmethod
    def _kl_posterior_prior(mu_q, lv_q, mu_p, lv_p) -> torch.Tensor:
        """KL( q || p ) for two diagonal Gaussians, summed over latent dims.

        `q` is the posterior (observation-driven) and `p` the prior
        (dynamics-driven) at the same step, so the result is the standard RSSM
        information gain: how much the freshly observed data disagreed with what
        the transition model predicted. It is computed from tensors `observe`
        already materialises, so it adds no forward passes.
        """
        var_q = torch.exp(lv_q)
        var_p = torch.exp(lv_p)
        kl = 0.5 * (lv_p - lv_q + (var_q + (mu_q - mu_p) ** 2) / var_p - 1.0)
        return kl.sum(dim=-1)

    def latent_surprise(self) -> float:
        """Posterior/prior KL of the latest observed step, in nats (summed over
        latent dimensions). A zero-extra-cost novelty signal in latent space.

        Requires a preceding `observe()` that was not terminal; the terminal
        step skips the posterior, so no value is available there.
        """
        if self._pending_latent_surprise is None:
            raise RuntimeError('latent_surprise requires a preceding non-terminal observe()')
        value = float(self._pending_latent_surprise)
        self._pending_latent_surprise = None
        return value

    @staticmethod
    def _prior_uncertainty(logvar: torch.Tensor) -> np.ndarray:
        """Per-step predictive variance of the RSSM prior over imagined steps.

        `Dynamics.imagine_sequence` already returns the prior log-variance at
        every step, so this reuses a tensor the caller already paid for and adds
        no rollout cost (the A5 latency contract is unaffected). The value is
        `exp(logvar)` averaged over latent dimensions, i.e. the mean variance of
        the predicted next-latent distribution. Larger means the transition
        model is less certain about the imagined future. Units are raw latent
        variance: monotone in confidence but NOT calibrated to an
        observation-space threshold.
        """
        if logvar.numel() == 0:
            return np.zeros(0, dtype=np.float32)
        variance = torch.exp(logvar.detach()).mean(dim=-1)
        return variance.mean(dim=0).cpu().numpy().astype(np.float32, copy=True)

    def imagine(self, snap: LatentSnapshot,
                actions: Sequence[int]) -> ImagineResult:
        """Roll out prior actions, returning decoded normalized value slots.

        Callers that need repeatable stochastic latent samples should set the
        PyTorch RNG seed before each call. This method does not mutate Soul's
        live recurrent state. `uncertainty` is the mean prior latent
        variance at each imagined step (uncalibrated; see its status).
        """
        started = time.perf_counter()
        encoded = [self._encode_action(action) for action in actions]
        action_dim = self.soul.cfg.model.action_dim
        device = self.soul.device
        if encoded:
            action_tensor = torch.as_tensor(
                np.stack(encoded)[None, ...], dtype=torch.float32, device=device)
        else:
            action_tensor = torch.zeros((1, 0, action_dim),
                                        dtype=torch.float32, device=device)

        payload = snap.payload
        if payload['h'] is None or payload['z'] is None:
            h, z = self.soul.model.dynamics.initial_state(1, device)
        else:
            h = payload['h'].detach().clone().to(device)
            z = payload['z'].detach().clone().to(device)

        with torch.no_grad():
            rollout = self.soul.model.dynamics.imagine_sequence(
                h, z, action_tensor)
            pred = self.soul.model.decoder(
                rollout['h'], rollout['z'])['obs']
            uncertainty = self._prior_uncertainty(rollout['logvar'])
        pred_obs = pred.squeeze(0).cpu().numpy().astype(np.float32, copy=True)
        horizon = int(pred_obs.shape[0])
        return ImagineResult(
            pred_obs=pred_obs,
            uncertainty=uncertainty,
            horizon=horizon,
            wall_seconds=time.perf_counter() - started,
            uncertainty_status='PRIOR_LATENT_VARIANCE',
        )

    def surprise(self, obs: Any) -> float:
        """Return uncalibrated masked MSE against the immediately prior prediction.

        This is a raw reality-violation diagnostic, not calibrated uncertainty
        and not suitable as an intervention threshold without a separate
        calibration protocol.
        """
        if self._pending_surprise is None:
            raise RuntimeError('surprise requires a preceding observe() call')
        # This is a consistency check of the observation already encoded by
        # observe(); don't count omitted features a second time in the audit.
        observed = self.soul._encode_observation(obs, count_overflow=False)
        pending = self._pending_surprise
        matches = all(np.array_equal(observed[key], pending[key])
                      for key in ('values', 'mask', 'text'))
        if not matches:
            raise ValueError('surprise observation does not match the latest observe()')
        count = min(self.soul.cfg.obs.max_features,
                    len(pending['prediction']), len(pending['values']))
        mask = pending['mask'][:count] > 0
        if not np.any(mask):
            self._pending_surprise = None
            raise ValueError('surprise observation has no known numeric features')
        error = pending['prediction'][:count][mask] - pending['values'][:count][mask]
        self._pending_surprise = None
        return float(np.mean(np.square(error.astype(np.float64))))


    # ------------------------------------------------------------------
    # Online novelty / out-of-distribution calibration (roadmap item K).
    #
    # `observe` already materialises the one-step prediction and the observed
    # features, so the raw surprise it feeds here costs no extra forward pass.
    # The window is only a robust baseline for the *raw* signal; the
    # `novelty_status` string records that these thresholds are not calibrated
    # against labelled OOD data.

    @staticmethod
    def _masked_mse(prediction, values, mask, max_features) -> Optional[float]:
        """Masked one-step MSE over known numeric features, or None if none."""
        count = min(int(max_features), len(prediction), len(values))
        if count <= 0:
            return None
        known = np.asarray(mask)[:count] > 0
        if not np.any(known):
            return None
        error = (np.asarray(prediction)[:count][known]
                 - np.asarray(values)[:count][known])
        return float(np.mean(np.square(error.astype(np.float64))))

    def _record_surprise(self, value: float) -> None:
        self._surprise_history.append(float(value))
        if len(self._surprise_history) > self.calibration_window:
            del self._surprise_history[:-self.calibration_window]

    @staticmethod
    def robust_ood_threshold(samples, k: float = 3.0,
                             min_samples: int = 8) -> Optional[float]:
        """One-sided robust threshold ``median + k * 1.4826 * MAD``.

        Median absolute deviation keeps a few outliers from inflating the
        baseline the way mean+std would. Returns ``None`` until ``min_samples``
        values exist: an unavailable signal rather than a guessed one.
        """
        arr = np.asarray(list(samples), dtype=np.float64).reshape(-1)
        if arr.size < int(min_samples):
            return None
        median = float(np.median(arr))
        mad = float(np.median(np.abs(arr - median)))
        return median + float(k) * 1.4826 * mad

    def latest_surprise(self) -> Optional[float]:
        """Raw surprise recorded by the most recent non-empty observe()."""
        return self._surprise_history[-1] if self._surprise_history else None

    def ood_threshold(self, k: float = 3.0) -> Optional[float]:
        """Rolling robust threshold over the recorded surprise stream."""
        return self.robust_ood_threshold(
            self._surprise_history, k=k,
            min_samples=self.calibration_min_samples)

    def is_novel(self, k: float = 3.0) -> Optional[bool]:
        """Whether the latest surprise exceeds the rolling threshold.

        Returns ``None`` when no surprise has been recorded yet or the window
        is too small to calibrate. ``True`` means "more surprising than this
        agent's recent experience", the raw novelty signal an OOD/exploration
        policy would gate on. It is NOT a probability and is not calibrated to
        any observation-space label.
        """
        latest = self.latest_surprise()
        threshold = self.ood_threshold(k)
        if latest is None or threshold is None:
            return None
        return bool(latest > threshold)
