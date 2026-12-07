"""Lớp cao cấp: quan sát -> hành động -> học -> lưu/nạp.

Đây là interface duy nhất bạn cần dùng. Mọi chi tiết bên trong (mô hình,
optimizer, replay, encoder) đều được gói gọn. Khi cần gắn vào xác nào
(Minecraft, robot, giao diện web...), chỉ việc gọi:
    s = Soul(cfg)
    action = s.act(observation)
    s.observe(observation, action, reward, done, goal)

Checkpoint lưu đủ để phục hồi nguyên trạng: trọng số, schema encoder,
replay, stats. Nạp lại là tiếp tục ngay từ bước cũ.
"""

import io
import json
import math
import pickle
from numbers import Real
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

try:
    from .safe_io import open_output, read_regular_bytes
    from .config import Config
    from .dataset import apply_norm
    from .obs import ObsEncoder
    from .model import SoulModel
    from .memory import Episode, ReplayBuffer, MemoryManager
    from .trainer import Trainer
except ImportError:  # pragma: no cover - chạy trực tiếp như script
    from safe_io import open_output, read_regular_bytes
    from config import Config
    from dataset import apply_norm
    from obs import ObsEncoder
    from model import SoulModel
    from memory import Episode, ReplayBuffer, MemoryManager
    from trainer import Trainer


class SoulBrain:
    """Bộ não của Soul: nhận biết -> dự đoán -> lập kế hoạch -> ghi nhớ.

    Đây là lớp trừu tượng giúp mô hình được mô tả như một agent có cấu trúc
    nhận thức rõ ràng, không đơn thuần là một khối phương thức `act()` và
    `learn()` rời rạc.
    """

    def __init__(self, soul: 'Soul'):
        self.soul = soul
        self.memory = []

    def perceive(self, observation: Any) -> np.ndarray:
        """Nhận biết quan sát hiện tại và biến thành vector đặc trưng."""
        enc = self.soul._encode_observation(observation)
        return np.concatenate([enc['values'], enc['mask'], enc['text']], axis=0).astype(np.float32)

    def predict(self, observation: Any, action: np.ndarray) -> np.ndarray:
        """Dự đoán trạng thái latent tiếp theo khi thực hiện hành động."""
        return self.soul.predict_action_effect(observation, action)

    def plan(self, observation: Any, n_samples: Optional[int] = None,
             deterministic: bool = False) -> np.ndarray:
        """Lập kế hoạch dựa trên mô hình thế giới."""
        return self.soul.plan_action(observation, n_samples=n_samples,
                                     deterministic=deterministic)

    def tag_event(self, observation: Any, action: np.ndarray,
                 reward: float, done: bool, goal: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Gắn nhãn trải nghiệm thành một event có bối cảnh và nhãn quan trọng."""
        goal_vec = None if goal is None else np.asarray(goal, dtype=np.float32)
        # Bối cảnh kỹ năng phải khớp `observe`: dùng lại quan sát đã mã hoá LÚC
        # CHỌN hành động (`_action_obs_enc`) thay vì encode lại quan sát SAU
        # hành động. Nếu không, cùng một trải nghiệm đi qua `remember` và qua
        # `observe` sẽ mang hai bối cảnh khác nhau, và lần encode thừa còn tính
        # tràn ngân sách đặc trưng hai lần khi schema đã đóng băng.
        enc = (self.soul._action_obs_enc
               if self.soul._action_obs_enc is not None
               else self.soul._encode_observation(observation))
        event = {
            'observation': observation,
            'action': np.asarray(action, dtype=np.float32),
            'reward': float(reward),
            'done': bool(done),
            'goal': goal_vec,
            'time': self.soul.steps,
            'context': self.soul._skill_context(enc, goal_vec),
            'tags': ['runtime'],
        }
        if abs(float(reward)) > 0.05:
            event['tags'].append('salient')
        if bool(done):
            event['tags'].append('terminal')
        if float(reward) >= 0.0:
            event['tags'].append('success')
        else:
            event['tags'].append('failure')
        return event

    def store_event(self, event: Dict[str, Any], *, important: Optional[bool] = None):
        """Lưu sự kiện vào bộ nhớ làm việc và bộ nhớ lâu dài nội bộ."""
        if important is None:
            important = bool(event.get('done', False)) or abs(float(event.get('reward', 0.0))) > 0.05
        self.memory.append(event)
        if len(self.memory) > 200:
            self.memory = self.memory[-200:]
        self.soul.memory_manager.record_event(event, important=important)
        self.soul.memory_manager.refresh_skills(current_time=self.soul.steps, decay=0.02)
        if len(self.soul.memory_manager.archive.events) >= 2:
            self.soul.memory_manager.summarize_archive_to_skills(min_events=2, max_skills=4)
        if important:
            name = 'success_pattern' if float(event.get('reward', 0.0)) >= 0.0 else 'avoid_failure'
            self.soul.memory_manager.extract_skill(
                event,
                name=name,
                tags=['important', 'runtime'],
                confidence=min(0.99, 0.5 + abs(float(event.get('reward', 0.0)))),
            )

    def remember(self, observation: Any, action: np.ndarray,
                 reward: float, done: bool, goal: Optional[np.ndarray] = None):
        """Ghi nhớ trải nghiệm mới để học ngay khi nó xuất hiện."""
        event = self.tag_event(observation, action, reward, done, goal)
        self.store_event(event, important=(abs(float(reward)) > 0.05 or bool(done)))
        self.soul.observe(observation, action, reward, done, goal,
                          record_memory=False)

    def learn(self, force: bool = False, real_time: bool = False,
              online_steps: int = 1) -> Optional[Dict[str, float]]:
        """Học ngay từ dữ liệu mới khi `real_time=True`, không chờ replay đầy."""
        if real_time:
            # Học từng chuỗi mới vừa sinh ra; nếu chưa đủ dữ liệu thì bỏ qua.
            # Điều này cho phép agent cập nhật liên tục khi đang tương tác
            # với môi trường thực, thay vì chờ đủ `batch_size` episode.
            batch = self.soul._sample_online_batch(min(online_steps, max(1, self.soul.cfg.train.batch_size)))
            if batch is None:
                return None
            losses = None
            for _ in range(self.soul.cfg.train.updates_per_batch):
                losses = self.soul.trainer.update(batch)
            self.soul.updates += 1
            return losses
        return self.soul.learn(force=force)


MAX_CHECKPOINT_BYTES = 2 * 1024**3


def _checked_obs_norm(value):
    if not isinstance(value, dict):
        raise ValueError('safe-weights normalization must be an object')
    checked = {}
    for key, stats in value.items():
        if not isinstance(key, str) or not isinstance(stats, dict):
            raise ValueError('safe-weights normalization entries must be objects')
        mean = stats.get('mean')
        std = stats.get('std')
        if (not isinstance(mean, Real) or isinstance(mean, bool)
                or not isinstance(std, Real) or isinstance(std, bool)
                or not math.isfinite(mean) or not math.isfinite(std)
                or std <= 0):
            raise ValueError('safe-weights normalization statistics are invalid')
        checked[key] = {'mean': float(mean), 'std': float(std)}
    return checked


class Soul:
    """Một 'linh hồn' độc lập — chỉ biết quan sát, hành động, học."""

    # Trọng số tối đa mà một kỹ năng được phép nghiêng hành động liên tục.
    # Kỹ năng càng ít tin cậy càng nghiêng ít (xem `_skill_blend_weight`).
    _SKILL_BLEND = 0.3

    def __init__(self, cfg: Optional[Config] = None, checkpoint: Optional[str] = None,
                 *, trusted_checkpoint: bool = False):
        self.cfg = cfg or Config()
        self.rng = np.random.default_rng(self.cfg.train.seed)
        torch.manual_seed(self.cfg.train.seed)
        if self.cfg.device == 'cuda' and not torch.cuda.is_available():
            print('[Soul] CUDA khong co, chuyen sang CPU')
            self.cfg.device = 'cpu'
        self.device = torch.device(self.cfg.device)

        # Encoder quan sát.
        self.enc = ObsEncoder(self.cfg.obs)

        # Mô hình.
        self.model = SoulModel(self.cfg, self.enc.input_dim).to(self.device)
        self.trainer = Trainer(self.model, self.cfg, self.enc.input_dim)

        # Replay và bộ nhớ nội bộ.
        self.replay = ReplayBuffer(self.cfg.train.replay_capacity, self.cfg.train.seq_len)
        self._cur_ep = Episode()
        # Lịch sử hành động runtime: eval dùng observe(record=False) nên
        # `_cur_ep` rỗng; planner vẫn cần lịch sử để phạt hành động lặp.
        self._recent_actions: list[np.ndarray] = []
        self.memory_manager = MemoryManager()
        self.brain = SoulBrain(self)

        # Thống kê.
        self.steps = 0
        self.updates = 0
        self.ep_reward = 0.0
        self.ep_len = 0

        # Thống kê chuẩn hoá quan sát (xem `dataset.py`).
        #
        # KHÔNG được khởi tạo ở chỗ khác rồi quên lưu: suy luận phải dùng
        # đúng thang của lúc huấn, lệch một hằng số là mọi dự đoán sai.
        self.obs_norm: Dict[str, Dict[str, float]] = {}

        # Trạng thái suy luận.
        self._h = None
        self._z = None
        self._prev_action = None
        self._goal = None
        self._planner_cont_action = None
        # Quan sát đã mã hoá LÚC CHỌN hành động. Kỹ năng được gắn khoá theo
        # trạng thái đó, chứ không phải trạng thái sau khi hành động xảy ra
        # (thứ mà `observe` nhận được).
        self._action_obs_enc = None
        # Độ tin cậy của kỹ năng được gọi lại gần nhất, dùng cho việc trộn.
        self._recalled_confidence = 1.0

        if checkpoint:
            self.load(checkpoint, trusted=trusted_checkpoint)

    # -----------------------------------------------------------------
    def _encode_observation(self, observation: Any, **kwargs):
        """Ma hoa quan sat bang CUNG thang da dung luc nap du lieu."""
        if self.obs_norm:
            observation = apply_norm(observation, self.obs_norm)
        return self.enc.encode(observation, **kwargs)

    def _skill_context(self, enc: Dict[str, np.ndarray],
                       goal: Optional[np.ndarray]) -> Dict[str, Any]:
        # Bối cảnh gọi lại kỹ năng phải dùng CÙNG schema ở chỗ lưu và chỗ
        # hỏi. Trước đây `observe` lưu {'observation', 'goal'} còn
        # `recall_skill_action` lại hỏi {'goal', 'time'}, nên `observation`
        # chưa bao giờ được so khớp và việc gọi lại gần như chỉ dựa vào goal.
        g = np.asarray(
            goal if goal is not None
            else np.zeros(self.model.goal_dim, np.float32),
            dtype=np.float32,
        ).reshape(-1)
        obs = {k: np.asarray(v, dtype=np.float32).reshape(-1)
               for k, v in enc.items()}
        return {'observation': obs, 'goal': g}

    # -----------------------------------------------------------------
    def set_goal(self, goal: np.ndarray):
        """Đặt mục tiêu cho chuỗi hành động tới. Vector mục tiêu có thể
        là one-hot, hoặc bất kỳ embedding nào bạn cung cấp. Mô hình chỉ
        quan tâm rằng nó có cùng `goal_dim` đã khai báo trong config."""
        g = np.asarray(goal, dtype=np.float32)
        if g.ndim == 1:
            g = g.reshape(1, -1)
        if g.shape[1] != self.model.goal_dim:
            raise ValueError(
                f'goal dimension {g.shape[1]} does not match config goal_dim {self.model.goal_dim}')
        self._goal = g

    def recall_skill_action(self, observation: Any) -> Optional[np.ndarray]:
        """Lấy skill phù hợp nhất với bối cảnh hiện tại để làm bias cho hành động."""
        enc = self._encode_observation(observation)
        context = self._skill_context(enc, self._goal)
        # Mặc định tin cậy tối đa để `_blend_skill_action` giữ đúng hành vi
        # cũ khi không có kỹ năng nào được gọi lại.
        self._recalled_confidence = 1.0
        skills = self.memory_manager.recall_skills({'context': context})
        if not skills:
            return None
        action = skills[0].get('action')
        if action is None:
            return None
        self._recalled_confidence = float(skills[0].get('confidence', 1.0))
        arr = np.asarray(action, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return None
        if arr.size < self.cfg.model.action_dim:
            arr = np.concatenate([arr, np.zeros(self.cfg.model.action_dim - arr.size, dtype=np.float32)])
        elif arr.size > self.cfg.model.action_dim:
            arr = arr[:self.cfg.model.action_dim]
        return arr.astype(np.float32)

    def _skill_blend_weight(self) -> float:
        # Một kỹ năng chỉ nên nghiêng hành động theo mức độ tin cậy của nó.
        # Trước đây luôn nghiêng cố định 0.3 bất kể confidence; giờ kỹ năng ít
        # tin cậy (hoặc đã suy giảm theo thời gian) nghiêng ít hơn, còn kỹ năng
        # confidence tối đa vẫn giữ đúng 0.3 như cũ.
        conf = float(getattr(self, '_recalled_confidence', 1.0))
        return self._SKILL_BLEND * max(0.0, min(1.0, conf))

    def _blend_skill_action(self, action: np.ndarray,
                            skill_action: np.ndarray) -> np.ndarray:
        """Blend skills into continuous controls without inventing a categorical prior.

        Archived skill summaries currently store scalar action means, not calibrated
        discrete distributions. Keep the policy-selected discrete category unchanged
        until memory records an explicit categorical prior and confidence.
        """
        action_dim = int(self.cfg.model.action_dim)
        discrete_dim = int(self.cfg.model.discrete_dim)
        if not 0 <= discrete_dim <= action_dim:
            raise ValueError("discrete_dim must be between zero and action_dim")

        blended = np.asarray(action, dtype=np.float32).reshape(-1).copy()
        if blended.size != action_dim:
            raise ValueError(
                f"policy action has {blended.size} values; expected {action_dim}"
            )
        recalled = np.asarray(skill_action, dtype=np.float32).reshape(-1)
        if recalled.size < action_dim:
            recalled = np.pad(recalled, (0, action_dim - recalled.size))
        elif recalled.size > action_dim:
            recalled = recalled[:action_dim]

        continuous_dim = action_dim - discrete_dim
        weight = self._skill_blend_weight()
        blended[:continuous_dim] = (
            (1.0 - weight) * blended[:continuous_dim]
            + weight * recalled[:continuous_dim]
        )
        if discrete_dim:
            discrete = blended[continuous_dim:]
            selected = int(np.argmax(discrete))
            discrete.fill(0.0)
            discrete[selected] = 1.0
        return blended.astype(np.float32)

    def plan_action(self, observation: Any, n_samples: Optional[int] = None,
                   deterministic: bool = False) -> np.ndarray:
        """Lập kế hoạch với một vài hành động giả định, rồi chọn cái có
        giá trị đồng ý với mô hình thế giới nhất.

        Đây là bước trung gian giữa "đoán action" và "suy đoán hậu quả".
        Thay vì chọn ngay một mẫu từ chính policy, Soul thử nhiều hành động
        trong đầu và chấm điểm mỗi hành động bằng hiệu quả dự đoán được của
        hành động đó trên trạng thái tiếp theo.
        """
        if n_samples is None:
            n_samples = max(1, int(self.cfg.model.plan_samples))
        # A new step invalidates any previous distillation target.
        self._planner_cont_action = None

        if self._h is None:
            self._h = torch.zeros(1, self.model.hidden, device=self.device)
            self._z = torch.zeros(1, self.model.latent, device=self.device)
            self._prev_action = np.zeros(self.cfg.model.action_dim, dtype=np.float32)
            if self._goal is None:
                self._goal = np.zeros((1, self.model.goal_dim), dtype=np.float32)

        goal = self._goal if self._goal is not None else np.zeros((1, self.model.goal_dim), np.float32)
        enc = self._encode_observation(observation)
        self._action_obs_enc = enc
        obs_vec = np.concatenate([enc['values'], enc['mask'], enc['text']], axis=0)

        # `act()` returns immediately after planning, so its own recurrent
        # update never runs on the planning path. Advance h with the previous
        # action and anchor z to this observation here instead; otherwise the
        # planner scores every step from the episode's initial zero state.
        with torch.no_grad():
            h = torch.as_tensor(self._h, device=self.device)
            z = torch.as_tensor(self._z, device=self.device)
            prev = self._prev_action
            if prev is None:
                prev = np.zeros(self.cfg.model.action_dim, dtype=np.float32)
            a_prev = torch.as_tensor(prev, device=self.device).unsqueeze(0)
            g = torch.as_tensor(goal, device=self.device)
            o = torch.as_tensor(obs_vec, device=self.device).unsqueeze(0)
            h, _, _ = self.model.dynamics.step(h, z, a_prev)
            q_mu, _ = self.model.encoder(o)
            z = q_mu
            self._h = h
            self._z = z
            mean, logstd, logits = self.model.policy_head(h, z, g)
            candidates = []
            exhaustive = (not deterministic
                          and self.cfg.model.discrete_dim == self.cfg.model.action_dim
                          and 0 < self.cfg.model.action_dim <= n_samples)
            if exhaustive:
                # The whole discrete set fits in the sample budget: score every
                # action instead of hoping random policy samples cover it.
                candidates = list(torch.eye(
                    self.cfg.model.action_dim, device=self.device).unbind(0))
            elif deterministic:
                candidates.append(self.model.policy_head.sample(
                    mean, logstd, logits, deterministic=True).squeeze(0))
            else:
                candidates.append(self.model.policy_head.sample(
                    mean, logstd, logits, deterministic=False).squeeze(0))
                for _ in range(max(1, n_samples - 1)):
                    candidates.append(self.model.policy_head.sample(
                        mean, logstd, logits, deterministic=False).squeeze(0))

            # Score every candidate in one pass. The old loop ran the
            # encoder, GRU and both heads once per sample (96 times by
            # default) even though every candidate shares h and z.
            cand = torch.stack(candidates)
            act_dim = self.cfg.model.action_dim
            if cand.shape[-1] < act_dim:
                pad = cand.new_zeros(cand.shape[0], act_dim - cand.shape[-1])
                cand = torch.cat([cand, pad], -1)
            elif cand.shape[-1] > act_dim:
                cand = cand[:, :act_dim]
            cont_dim = act_dim - self.cfg.model.discrete_dim
            if self.cfg.model.plan_clip_actions and cont_dim > 0:
                # Replay and the environment store applied actions clipped to
                # [-1, 1]. Score that same action, otherwise the planner can
                # pick an action the model has never seen and the environment
                # silently changes it.
                cand = cand.clone()
                cand[:, :cont_dim] = cand[:, :cont_dim].clamp(-1.0, 1.0)

            h_b = h.expand(cand.shape[0], -1)
            z_b = z.expand(cand.shape[0], -1)
            h_next, _, _ = self.model.dynamics.step(h_b, z_b, cand)
            pred_state = z_b + self.model.action_effect_head(h_next, z_b, cand)
            scores = (self.model.reward_head(h_next, pred_state)
                      - 0.05 * cand.square().mean(-1))
            value_weight = float(self.cfg.model.plan_value_weight)
            if value_weight > 0.0:
                # Add the learned continuation value so the planner can prefer
                # an action whose immediate reward is lower but whose next
                # state is better long-horizon. Default-off keeps old behavior.
                goal_batch = g.expand(cand.shape[0], -1)
                values = self.model.value_head(h_next, pred_state, goal_batch)
                scores = scores + (value_weight * float(self.cfg.train.gamma)
                                   * values)
            horizon = int(self.cfg.model.plan_horizon)
            if (self.cfg.model.plan_rollout and horizon > 1
                    and cand.shape[0] > 1):
                # Extend only the best one-step candidates: a full H-step
                # rollout for every sample is H times the cost for little
                # gain when the one-step score already ranks most of them.
                k = min(int(self.cfg.model.plan_elite), cand.shape[0])
                top = torch.topk(scores, k).indices
                gamma = float(self.cfg.train.gamma)
                h_roll = h_next[top]
                z_roll = pred_state[top]
                goal_roll = g.expand(k, -1)
                roll = (self.model.reward_head(h_roll, z_roll)
                        - 0.05 * cand[top].square().mean(-1))
                discount = gamma
                for _ in range(horizon - 1):
                    mean_r, logstd_r, logits_r = self.model.policy_head(
                        h_roll, z_roll, goal_roll)
                    a_roll = self.model.policy_head.sample(
                        mean_r, logstd_r, logits_r, deterministic=True)
                    if cont_dim > 0:
                        a_roll = a_roll.clone()
                        a_roll[:, :cont_dim] = a_roll[:, :cont_dim].clamp(
                            -1.0, 1.0)
                    h_roll, _, _ = self.model.dynamics.step(h_roll, z_roll,
                                                            a_roll)
                    z_roll = z_roll + self.model.action_effect_head(
                        h_roll, z_roll, a_roll)
                    roll = roll + discount * (
                        self.model.reward_head(h_roll, z_roll)
                        - 0.05 * a_roll.square().mean(-1))
                    discount = discount * gamma
                if value_weight > 0.0:
                    roll = roll + value_weight * discount * (
                        self.model.value_head(h_roll, z_roll, goal_roll))
                scores = scores.clone()
                scores[top] = roll
            penalty = float(self.cfg.model.action_repeat_penalty)
            recent = self._cur_ep.actions[-20:] or self._recent_actions[-20:]
            if exhaustive and penalty > 0.0 and recent:
                picked = np.argmax(np.stack(recent), axis=-1)
                counts = np.bincount(picked, minlength=self.cfg.model.action_dim)
                scores = scores - penalty * torch.as_tensor(
                    counts / counts.sum(), device=scores.device, dtype=scores.dtype)
            if exhaustive and not self._cur_ep.actions and self._recent_actions:
                banned = int(np.argmax(self._recent_actions[-1]))
                if scores.numel() > 1:
                    scores[banned] = -torch.inf
            best_idx = int(scores.argmax().item())
            best_action = cand[best_idx].cpu().numpy().astype(np.float32)
            # Store planner's continuous action choice for distillation (before skill blending).
            if self.cfg.model.plan_distill_weight > 0.0 and cont_dim > 0:
                self._planner_cont_action = cand[best_idx, :cont_dim].detach().cpu().numpy().astype(np.float32)
            else:
                self._planner_cont_action = None
            # Planning is the default action path, so without this the
            # recalled skill only ever biases the rarely used direct path.
            skill_action = self.recall_skill_action(observation)
            if skill_action is not None:
                best_action = self._blend_skill_action(best_action, skill_action)
            self._prev_action = best_action
            return best_action

    def act(self, observation: Any, deterministic: bool = False) -> np.ndarray:
        """Dự đoán hành động từ quan sát hiện tại.

        Lần đầu gọi (khi `self._h` là None) sẽ khởi tạo trạng thái mới.
        `deterministic=True` dùng khi muốn hành động chắc chắn (không
        khám phá) — ví dụ lúc đánh giá.
        """
        # Bước lập kế hoạch trong đầu: thử một vài hành động, chọn cái có
        # điểm đánh giá cao nhất theo mô hình thế giới. Đây là cách gần nhất
        # với "con người nhìn hành động rồi đoán hậu quả".
        self._planner_cont_action = None
        if not deterministic and self.cfg.model.plan_samples > 0:
            action = self.plan_action(observation, n_samples=self.cfg.model.plan_samples,
                                      deterministic=False)
            self._prev_action = action
            return action

        # Vector hóa quan sát.
        enc = self._encode_observation(observation)
        self._action_obs_enc = enc
        obs_vec = np.concatenate([enc['values'], enc['mask'], enc['text']], axis=0)

        # Khởi tạo trạng thái nếu lần đầu.
        if self._h is None:
            self._h = torch.zeros(1, self.model.hidden, device=self.device)
            self._z = torch.zeros(1, self.model.latent, device=self.device)
            self._prev_action = np.zeros(self.cfg.model.action_dim, dtype=np.float32)
            if self._goal is None:
                self._goal = np.zeros((1, self.model.goal_dim), dtype=np.float32)

        # Tự chọn mục tiêu nếu chưa set.
        goal = self._goal if self._goal is not None else np.zeros((1, self.model.goal_dim), np.float32)

        with torch.no_grad():
            h = torch.as_tensor(self._h, device=self.device)
            z = torch.as_tensor(self._z, device=self.device)
            a = torch.as_tensor(self._prev_action, device=self.device).unsqueeze(0)
            g = torch.as_tensor(goal, device=self.device)
            o = torch.as_tensor(obs_vec, device=self.device).unsqueeze(0)

            # Lan dong luc: h_t = GRU(h_{t-1}, [z_{t-1}, a_{t-1}]).
            h, mu, _ = self.model.dynamics.step(h, z, a)

            # Dung QUAN SAT hien tai de gan latent. Day la mau co dac:
            # khi chay, ta co quan sat thi — nen phai dung no. Bo qua
            # encoder o day (chi chay prior) thi policy khong "thay" gi ca:
            # no chi doan mo, khong phan biet duoc hai the gioi khac nhau.
            #
            # Phan biet voi tuong tuong: tuong tuong la doan cac buoc
            # TUONG LAI khi khong con quan sat nao. Con buoc hien tai ta
            # co quan sat that, nen dung posterior. Day cung la cach Dreamer
            # lam — prior dung cho tuong tuong, posterior cho buoc dang co
            # mat.
            q_mu, _ = self.model.encoder(o)
            z = q_mu

            # Dự đoán hành động từ (h, z, goal).
            mean, logstd, logits = self.model.policy_head(h, z, g)
            action = self.model.policy_head.sample(
                mean, logstd, logits, deterministic=deterministic)
            action = action.squeeze(0).cpu().numpy()

        skill_action = self.recall_skill_action(observation)
        if skill_action is not None:
            action = self._blend_skill_action(action, skill_action)

        self._h = h
        self._z = z
        self._prev_action = action
        return action

    # -----------------------------------------------------------------
    def predict_action_effect(self, observation: Any, action: np.ndarray,
                              return_hidden: bool = False):
        """Dự đoán trạng thái latent sau khi thực hiện một hành động.

        Hàm này trả về vector latent "điều gì sẽ diễn ra tiếp theo nếu làm
        hành động này ở quan sát hiện tại" — đó là cách cơ bản để AI "tính
        trước hậu quả" như con người nhìn một động tác và suy đoán hậu quả.

        `return_hidden=True` trả thêm hidden state SAU hành động. `RewardHead`
        được huấn luyện trên cặp (hidden sau action, latent sau action), nên
        `plan_action()` cần đúng hidden đó để chấm điểm candiate.
        """
        enc = self._encode_observation(observation)
        obs_vec = np.concatenate([enc['values'], enc['mask'], enc['text']], axis=0)
        act = np.asarray(action, dtype=np.float32).reshape(-1)
        if act.size < self.cfg.model.action_dim:
            pad = np.zeros(self.cfg.model.action_dim - act.size, dtype=np.float32)
            act = np.concatenate([act, pad])
        elif act.size > self.cfg.model.action_dim:
            act = act[:self.cfg.model.action_dim]
        act = act.reshape(1, -1)

        if self._h is None:
            self._h = torch.zeros(1, self.model.hidden, device=self.device)
            self._z = torch.zeros(1, self.model.latent, device=self.device)
            if self._goal is None:
                self._goal = np.zeros((1, self.model.goal_dim), dtype=np.float32)

        with torch.no_grad():
            h = torch.as_tensor(self._h, device=self.device)
            z = torch.as_tensor(self._z, device=self.device)
            o = torch.as_tensor(obs_vec, device=self.device).unsqueeze(0)
            a = torch.as_tensor(act, device=self.device)

            h, _, _ = self.model.dynamics.step(h, z, a)
            q_mu, _ = self.model.encoder(o)
            pred_delta = self.model.action_effect_head(h, q_mu, a)
            pred_state = q_mu + pred_delta

        if return_hidden:
            return (pred_state.squeeze(0).cpu().numpy(),
                    h.squeeze(0).cpu().numpy())
        return pred_state.squeeze(0).cpu().numpy()

    def observe(self, observation: Any, action: np.ndarray,
                reward: float, done: bool, goal: Optional[np.ndarray] = None,
                *, applied_action: Optional[np.ndarray] = None,
                record: bool = True, record_memory: bool = True):
        """Ghi nhận kết quả của hành động vừa thực hiện.

        `observation` là quan sát SAU khi đã thực hiện `action`.
        `reward` là phần thưởng nhận được TẠI BƯỚC NÀY (sau hành động).
        `done` = True nếu chuỗi kết thúc (thắng, thua, reset...).
        `goal` (tùy chọn): ghi đè mục tiêu cho bước này.
        `applied_action` (tùy chọn): hành động môi trường thực sự áp dụng
        sau khi clip/biến đổi; nếu không truyền thì dùng `action`.
        `record=False` chỉ cập nhật trạng thái runtime, không ghi replay hay
        memory; dùng cho episode đánh giá.
        `record_memory=False` bỏ phần ghi bộ nhớ (working/important/archive) và
        kỹ năng nhưng vẫn ghi replay; dùng khi bộ nhớ đã được ghi ở nơi khác
        (ví dụ `SoulBrain.remember` gọi `store_event` trước) để một trải nghiệm
        không bị đếm hai lần.
        """
        recorded_action = np.asarray(
            action if applied_action is None else applied_action,
            dtype=np.float32,
        )
        if applied_action is not None and self._prev_action is not None:
            self._prev_action = recorded_action.copy()
        self._recent_actions.append(recorded_action.copy())
        if len(self._recent_actions) > 20:
            del self._recent_actions[:-20]

        # Vector hóa quan sát mới.
        enc = self._encode_observation(observation)
        # Bối cảnh kỹ năng dùng quan sát LÚC CHỌN hành động (trạng thái trước
        # hành động), không phải quan sát sau khi hành động đã xảy ra.
        # `act`/`plan_action` để lại enc đó; nếu gọi `observe` trực tiếp thì
        # đành dùng quan sát hiện tại.
        context_enc = self._action_obs_enc if self._action_obs_enc is not None else enc
        self._action_obs_enc = None
        if goal is not None:
            g = np.asarray(goal, dtype=np.float32).reshape(-1)
            if g.size != self.model.goal_dim:
                raise ValueError(
                    f'goal dimension {g.size} does not match config goal_dim {self.model.goal_dim}')
        else:
            g = (self._goal if self._goal is not None
                 else np.zeros(self.model.goal_dim, np.float32)).reshape(-1)
        if record:
            self._cur_ep.append(enc, recorded_action, reward,
                                0.0 if done else 1.0,
                                g, self._planner_cont_action)
            self.ep_reward += reward
            self.ep_len += 1
            if record_memory:
                event = {
                    'time': self.steps,
                    'action': recorded_action.copy(),
                    'reward': float(reward),
                    'done': bool(done),
                    'goal': g.copy(),
                    'context': self._skill_context(context_enc, g),
                }
                self.memory_manager.record_event(
                    event, important=(abs(float(reward)) > 0.05 or bool(done)))
                self.memory_manager.refresh_skills(current_time=self.steps, decay=0.02)
                if abs(float(reward)) > 0.05 or bool(done):
                    name = 'success_pattern' if float(reward) >= 0.0 else 'avoid_failure'
                    self.memory_manager.extract_skill(
                        event,
                        name=name,
                        tags=['important', 'runtime'],
                        confidence=min(0.99, 0.5 + abs(float(reward))),
                    )
        self.steps += 1

        if done:
            # Episode kết thúc -> đẩy vào replay, reset trạng thái.
            if record:
                self.replay.add_episode(self._cur_ep)
            self._cur_ep = Episode()
            self._recent_actions.clear()
            self._h = None
            self._z = None
            self._prev_action = None
            self.ep_reward = 0.0
            self.ep_len = 0

    # -----------------------------------------------------------------
    def _sample_online_batch(self, batch_size: Optional[int] = None):
        """Lấy batch học từ dữ liệu mới nhất khi replay chưa đủ.

        Mục tiêu là cho Agent học theo thời gian thực: ưu tiên `current_episode`
        trước, rồi mới đến replay dài hạn. Điều này tránh tình trạng model
        phải chờ nhiều episode mới bắt đầu cập nhật.
        """
        tc = self.cfg.train
        bs = tc.batch_size if batch_size is None else max(1, int(batch_size))

        # Ưu tiên dữ liệu mới nhất để học ngay.
        if self._cur_ep.length >= tc.seq_len + 1:
            tmp = ReplayBuffer(capacity=max(1, tc.replay_capacity), seq_len=tc.seq_len)
            tmp.episodes = [self._cur_ep]
            batch = tmp.sample(1, self.rng)
            if batch is not None:
                return batch

        if self.replay.enough(bs):
            return self.replay.sample(bs, self.rng)
        return None

    def learn(self, force: bool = False, real_time: bool = False,
              online_steps: int = 1) -> Optional[Dict[str, float]]:
        """Thực hiện một (hoặc vài) bước cập nhật trọng số.

        `force=True`: bắt buộc học ngay cả khi replay chưa đủ số lượng.
        `real_time=True`: ưu tiên batch từ trải nghiệm mới nhất để học ngay
        theo thời gian thực, không chờ đầy bộ nhớ replay.
        """
        tc = self.cfg.train
        if real_time:
            batch = self._sample_online_batch(batch_size=max(1, int(online_steps)))
            if batch is None:
                return None
            losses = None
            for _ in range(tc.updates_per_batch):
                losses = self.trainer.update(batch)
            self.updates += 1
            return losses

        if not force and not self.replay.enough(tc.batch_size):
            return None

        # Lấy lô từ replay.
        batch = self.replay.sample(tc.batch_size, self.rng)
        if batch is None:
            if force:
                batch = self._sample_online_batch(batch_size=tc.batch_size)
            if batch is None:
                return None

        # Huấn luyện `updates_per_batch` lần.
        losses = None
        for _ in range(tc.updates_per_batch):
            losses = self.trainer.update(batch)
        self.updates += 1
        return losses

    # -----------------------------------------------------------------
    def step(self, observation: Any, reward: float, done: bool,
             deterministic: bool = False) -> Tuple[np.ndarray, Dict[str, float]]:
        """Gộp act -> observe -> learn thành một lệnh.

        Tiện khi chạy episode: `action, info = soul.step(obs, reward, done)`.
        Chế độ học ngay: sau mỗi trải nghiệm mới, agent ưu tiên học từ chuỗi
        gần nhất để phản ứng theo thời gian thực.
        """
        action = self.act(observation, deterministic)
        self.observe(observation, action, reward, done)
        losses = self.learn(real_time=True, online_steps=max(1, self.cfg.train.batch_size // 4))
        return action, losses or {}

    # -----------------------------------------------------------------
    def save_archive(self, path: str):
        """Lưu archive nhớ lâu dài ra file JSON."""
        self.memory_manager.archive.save(path)
        return path

    def load_archive(self, path: str):
        """Nạp archive nhớ lâu dài từ file JSON và đồng bộ skill trong bộ nhớ."""
        self.memory_manager.archive.load(path)
        if self.memory_manager.archive.skills:
            self.memory_manager.skills.skills = list(self.memory_manager.archive.skills)
        return len(self.memory_manager.archive.events)

    def reset_state(self):
        """Xoa trang thai recurrent giữa các episode.

        `act()` giữ `h`, `z`, `_prev_action` cho lần gọi sau. Khi đánh
        giá nhiều episode liên tiếp, trạng thái đó thuộc về episode trước
        và làm mỗi episode sau bắt đầu lệch — kết quả so sánh với
        baseline trở nên không công bằng.
        """
        self._h = None
        self._z = None
        self._prev_action = None
        self._planner_cont_action = None
        self._action_obs_enc = None
        self._recalled_confidence = 1.0
        self._cur_ep = Episode()
        self._recent_actions.clear()
        self.ep_reward = 0.0
        self.ep_len = 0

    def save(self, path: str, extra: dict | None = None):
        """Lưu checkpoint: trọng số, schema encoder, replay, stats."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        state = {
            'model': self.model.state_dict(),
            'optimizer': self.trainer.optimizer.state_dict(),
            'enc_schema': self.enc.schema,
            'enc_overflow': self.enc.overflow,
            # Thống kê chuẩn hoá đi kèm schema: suy luận phải dùng
            # đúng thang đã huấn.
            'obs_norm': self.obs_norm,
            'replay': {
                'episodes': self.replay.episodes,
                'capacity': self.replay.capacity,
                'seq_len': self.replay.seq_len,
                # Episode dang do chua vao replay van co that trong queue.
                'current': self._cur_ep,
            },
            'config': self.cfg.to_dict(),
            'stats': {
                'steps': self.steps,
                'updates': self.updates,
                # `trainer.updates` la bo dem RIENG. Ramp cua
                # `posterior_mix` doc dung so nay, nen neu khong luu
                # thi moi lan resume se reset ramp ve 0 va phai hoc lai
                # tu dau phan "slow posterior" — dang chay lai tren may
                # thue se ton mat phan do.
                'trainer_updates': self.trainer.updates,
                # Chuẩn hóa phần thưởng: mất đi thì mọi dự đoán cũ
                # lệch một hằng số, và R² đo ra âm dù mô hình đúng.
                'reward_stats': dict(self.trainer._reward_stats),
                'ep_reward': self.ep_reward,
                'ep_len': self.ep_len,
            },
            'infer_state': {
                'h': self._h.cpu().numpy() if self._h is not None else None,
                'z': self._z.cpu().numpy() if self._z is not None else None,
                'prev_action': self._prev_action,
                'goal': self._goal,
            },
            'memory': self.memory_manager.to_dict(),
        }
        if extra:
            state.update(extra)
        with open_output(p, append=False, binary=True) as stream:
            torch.save(state, stream)

    def save_safe_weights(self, path: str):
        """Export inference weights without replay, optimizer, or pickle objects."""
        payload = {
            'format': 'soul-ai-safe-weights-v1',
            'config': self.cfg.to_dict(),
            'model': self.model.state_dict(),
            'enc_schema': self.enc.schema,
            'enc_overflow': int(self.enc.overflow),
            'obs_norm': _checked_obs_norm(self.obs_norm),
        }
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open_output(p, append=False, binary=True) as stream:
            torch.save(payload, stream)

    @classmethod
    def from_safe_weights(cls, path: str, *, device: Optional[str] = None) -> 'Soul':
        """Load data-only inference weights; never unpickle arbitrary classes."""
        raw = read_regular_bytes(path, max_bytes=MAX_CHECKPOINT_BYTES, label='weights')
        try:
            payload = torch.load(
                io.BytesIO(raw), map_location='cpu', weights_only=True)
        except (pickle.UnpicklingError, EOFError, RuntimeError) as error:
            raise ValueError(f'invalid safe-weights file: {error}') from error
        if not isinstance(payload, dict) or payload.get('format') != 'soul-ai-safe-weights-v1':
            raise ValueError('unsupported safe-weights format')
        config = payload.get('config')
        schema = payload.get('enc_schema')
        overflow = payload.get('enc_overflow')
        obs_norm = payload.get('obs_norm')
        weights = payload.get('model')
        if not isinstance(config, dict):
            raise ValueError('safe-weights config must be an object')
        cfg = Config.from_dict(config)
        if (not isinstance(schema, dict)
                or any(not isinstance(key, str) or type(slot) is not int
                       or not 0 <= slot < cfg.obs.max_features
                       for key, slot in schema.items())
                or len(set(schema.values())) != len(schema)):
            raise ValueError('safe-weights encoder schema is invalid')
        if type(overflow) is not int or overflow < 0:
            raise ValueError('safe-weights overflow count is invalid')
        if not isinstance(obs_norm, dict) or not isinstance(weights, dict):
            raise ValueError('safe-weights normalization and model state must be objects')
        obs_norm = _checked_obs_norm(obs_norm)
        if device is not None:
            if not isinstance(device, str):
                raise ValueError('device must be a string')
            cfg.device = device
        soul = cls(cfg)
        expected = soul.model.state_dict()
        if (weights.keys() != expected.keys()
                or any(not torch.is_tensor(value)
                       or value.shape != expected[key].shape
                       for key, value in weights.items())):
            raise ValueError('safe-weights model state does not match config')
        soul.model.load_state_dict(weights)
        soul.enc.load_schema(schema)
        soul.enc.overflow = overflow
        soul.obs_norm = obs_norm
        return soul

    def load(self, path: str, *, trusted: bool = False):
        """Load a pickle checkpoint only after the caller explicitly trusts it."""
        if trusted is not True:
            raise ValueError(
                'checkpoint deserialization requires explicit trust; pass trusted=True to load() '
                'or trusted_checkpoint=True to Soul(...). Only trust files you created or verified.')
        raw = read_regular_bytes(path, max_bytes=MAX_CHECKPOINT_BYTES, label='checkpoint')
        ckpt = torch.load(io.BytesIO(raw), map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt['model'])
        # Trong so Adam khong tuong thich giua cac phien bien do cau truc
        # nhom tham so doi. Checkpoint cu co MOT nhom, optimizer hien tai
        # co HAI (tang bieu dien / dau du doan). `load_state_dict` se nem
        # loi neu khong kiem tra — va no se nem loi LUON, nen phai loi
        # ro rang thay vi de no no.
        #
        # Mat trong so Adam khong phai mat hoc: chi la phan bo bien phai
        # uoc luong lai trong vai buoc dau.
        try:
            self.trainer.optimizer.load_state_dict(ckpt['optimizer'])
        except (ValueError, KeyError) as e:
            print(f'[Soul] BO QUA trong so cua optimizer ({type(e).__name__}: '
                  f'{e}). Cau truc nhom tham so da doi; trong so se duoc '
                  f'khoi tao lai.')
        self.enc.load_schema(ckpt['enc_schema'])
        self.obs_norm = ckpt.get('obs_norm', {})
        self.enc.overflow = ckpt['enc_overflow']
        r = ckpt['replay']
        self.replay = ReplayBuffer(r['capacity'], r['seq_len'])
        self.replay.episodes = r['episodes']
        # `_total` la bo dem RIENG, khong duoc luu. khong tinh lai thi
        # resume xong replay.size = 0 va capacity khong cat ep cu.
        self.replay._total = sum(len(e) for e in self.replay.episodes)
        self._cur_ep = r.get('current') or Episode()
        # Lịch sử runtime không lưu trong checkpoint; planner quay về
        # `_cur_ep` đã nạp, đúng hành vi trước đây.
        self._recent_actions = []
        s = ckpt['stats']
        self.steps = s['steps']
        self.updates = s['updates']
        self.trainer.updates = s.get('trainer_updates', 0)
        # `reward_stats` nằm TRONG `ckpt['stats']`, khác với
        # `obs_norm` nằm ở cấp gốc. Đọc nhầm cấp thì `.get()` trả
        # None, im lặng bỏ qua, va moi lai nap checkpoint deu giu
        # {mean: 0, std: 1} — reward head doan tren thang sai, R2
        # do ra am dung mo hinh hoan toan dung.
        rs = s.get('reward_stats')
        if rs:
            self.trainer._reward_stats.update(rs)
        self.ep_reward = s['ep_reward']
        self.ep_len = s['ep_len']
        inf = ckpt.get('infer_state', {})
        if inf.get('h') is not None:
            self._h = torch.from_numpy(inf['h']).to(self.device)
            self._z = torch.from_numpy(inf['z']).to(self.device)
            self._prev_action = inf['prev_action']
            self._goal = inf['goal']
        mem = ckpt.get('memory')
        if mem:
            self.memory_manager.from_dict(mem)
        print(f'[Soul] Loaded checkpoint: steps={self.steps}, updates={self.updates}')

    # -----------------------------------------------------------------
    def get_stats(self) -> Dict[str, Any]:
        return {
            'steps': self.steps,
            'updates': self.updates,
            'replay_size': self.replay.size,
            'replay_episodes': len(self.replay),
            'enc_slots_used': len(self.enc._schema),
            'enc_overflow': self.enc.overflow,
            'params': self.model.num_parameters(),
        }

    def explain_observation(self, observation: Any, top: int = 10):
        """In ra vài trường quan sát đã gán ô — dùng khi debug để xem
        'linh hồn' thực sự thấy được gì từ dữ liệu bạn đưa vào."""
        return self.enc.explain(observation, top)
