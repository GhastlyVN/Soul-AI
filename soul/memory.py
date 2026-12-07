"""Luu tru experience de huan luyen.

Van de: mau don le khong hoc duoc gi. Muon hieu "hanh dong A gay ra
quan sat B", mo hinh phai thay A->B nhieu lan, theo THU TU. Nen phai luu
chuoi, khong phai tung mau roi.

Cau truc: replay giu danh sach episode. `sample` cat mot doan chuoi dai
`seq_len` tu mot ep, va ghi them 1 buoc cho moi doan de co san `o_{t+1}`.
"""

import math
from typing import Any, Dict, List, Optional

import numpy as np

MAX_ARCHIVE_BYTES = 64 * 1024 * 1024


class WorkingMemory:
    """Bộ nhớ tạm đang hoạt động: vài bước gần nhất, dùng cho phản ứng ngay."""

    def __init__(self, maxlen: int = 32):
        self.maxlen = maxlen
        self.events: List[Dict[str, Any]] = []

    def add(self, event: Dict[str, Any]):
        self.events.append(event)
        if len(self.events) > self.maxlen:
            self.events = self.events[-self.maxlen:]

    def recent(self, k: int = 8) -> List[Dict[str, Any]]:
        return self.events[-k:]


class ImportantMemory:
    """Bộ nhớ nội bộ cho các sự kiện quan trọng: nguy hiểm, thành công, thất bại."""

    def __init__(self, maxlen: int = 128):
        self.maxlen = maxlen
        self.items: List[Dict[str, Any]] = []

    def add(self, item: Dict[str, Any]):
        self.items.append(item)
        if len(self.items) > self.maxlen:
            self.items = self.items[-self.maxlen:]

    def summarize(self) -> List[Dict[str, Any]]:
        return list(self.items)


class SkillMemory:
    """Bộ nhớ kỹ năng đã tổng hợp từ trải nghiệm lặp lại. Đây là 'bộ não' lâu dài nội bộ."""

    def __init__(self, maxlen: int = 64):
        self.maxlen = maxlen
        self.skills: List[Dict[str, Any]] = []

    @staticmethod
    def _merge_action(old: Any, new: Any) -> Any:
        """Trộn hành động của kỹ năng đã có với lần quan sát mới.

        Trước đây khi gộp theo tên, `action` bị đóng băng ở lần tạo đầu tiên,
        nên một kỹ năng được tái sử dụng nhiều lần mãi thiên về hành động cũ
        dù chính sách đã tiến hoá. Dùng trung bình mũ 0.7/0.3, đồng bộ với cách
        trộn `confidence`, để kỹ năng bám theo hành động gần đây.
        """
        if new is None:
            return old
        if old is None:
            return new
        try:
            a_old = np.asarray(old, dtype=np.float32).reshape(-1)
            a_new = np.asarray(new, dtype=np.float32).reshape(-1)
        except (TypeError, ValueError):
            return new
        if a_old.size == 0 or a_old.size != a_new.size:
            return new
        return (0.7 * a_old + 0.3 * a_new).astype(np.float32)

    def add(self, skill: Dict[str, Any]):
        for existing in self.skills:
            if existing.get('name') == skill.get('name'):
                existing['confidence'] = float(existing.get('confidence', 0.0)) * 0.7 + float(skill.get('confidence', 0.0)) * 0.3
                existing['count'] = int(existing.get('count', 1)) + 1
                existing['last_seen'] = skill.get('last_seen')
                existing['action'] = self._merge_action(existing.get('action'), skill.get('action'))
                return
        self.skills.append({**skill, 'count': 1})
        if len(self.skills) > self.maxlen:
            self.skills = self.skills[-self.maxlen:]

    def decay(self, current_time: Optional[int] = None, decay: float = 0.02):
        """Làm suy yếu kỹ năng cũ theo thời gian để tránh giữ lại skill đã lỗi thời.

        `last_seen` đóng vai trò mốc thời gian kể từ lần cập nhật hay suy giảm
        gần nhất; sau mỗi lần suy giảm, mốc này được dời về `current_time`. Nhờ
        vậy suy giảm là tuyến tính theo khoảng thời gian đã trôi qua, thay vì bị
        nhân dồn mỗi khi `refresh_skills` được gọi lặp lại (điều từng khiến kỹ
        năng tắt hẳn chỉ sau vài chục bước).
        """
        if not self.skills:
            return []
        if current_time is None:
            current_time = max(
                int(s.get('last_seen', 0) if s.get('last_seen') is not None else 0)
                for s in self.skills
            )
        updated = []
        for skill in self.skills:
            last_seen = skill.get('last_seen', current_time)
            if last_seen is None:
                last_seen = current_time
            try:
                age = max(0, int(current_time) - int(last_seen))
            except (TypeError, ValueError):
                age = 0
            confidence = float(skill.get('confidence', 0.0))
            decayed = confidence * math.exp(-max(0.0, decay) * age)
            skill['confidence'] = float(decayed)
            # Dời mốc suy giảm về hiện tại: gọi `refresh_skills` nhiều lần tại
            # cùng một mốc thời gian phải là bất biến, không cộng dồn suy giảm.
            skill['last_seen'] = current_time
            if skill['confidence'] > 0.01:
                updated.append(skill)
        self.skills = updated
        return self.skills

    def best(self, tag: Optional[str] = None) -> List[Dict[str, Any]]:
        items = self.skills
        if tag is not None:
            items = [s for s in items if tag in s.get('tags', [])]
        return sorted(items, key=lambda s: s.get('confidence', 0.0), reverse=True)


class ArchiveMemory:
    """Bộ nhớ lưu trữ nhẹ: nhật ký trải nghiệm + skill đã học, không cần DB ngoài."""

    def __init__(self, max_events: int = 2000, max_skills: int = 256):
        self.max_events = max_events
        self.max_skills = max_skills
        self.events: List[Dict[str, Any]] = []
        self.skills: List[Dict[str, Any]] = []

    def _jsonable(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.generic,)):
            return obj.item()
        if isinstance(obj, dict):
            return {str(k): self._jsonable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self._jsonable(v) for v in obj]
        return obj

    def add_event(self, event: Dict[str, Any]):
        self.events.append(self._jsonable(event))
        if len(self.events) > self.max_events:
            self.events = self.events[-self.max_events:]

    def add_skill(self, skill: Dict[str, Any]):
        self.skills.append(self._jsonable(skill))
        if len(self.skills) > self.max_skills:
            self.skills = self.skills[-self.max_skills:]

    def to_dict(self) -> Dict[str, Any]:
        return {'events': self.events, 'skills': self.skills}

    def from_dict(self, payload: Optional[Dict[str, Any]]):
        if payload is None:
            return
        if not isinstance(payload, dict):
            raise ValueError('archive root must be an object')
        if not payload:
            return
        events = payload.get('events', [])
        skills = payload.get('skills', [])
        if not isinstance(events, list) or any(not isinstance(row, dict) for row in events):
            raise ValueError('archive events must be a list of objects')
        if not isinstance(skills, list) or any(not isinstance(row, dict) for row in skills):
            raise ValueError('archive skills must be a list of objects')
        self.events = events[-self.max_events:]
        self.skills = skills[-self.max_skills:]

    def save(self, path: str):
        import json
        try:
            from .safe_io import open_output
        except ImportError:  # pragma: no cover - run as a script
            from safe_io import open_output
        with open_output(path, append=False) as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    def load(self, path: str):
        import json
        try:
            from .safe_io import read_regular_bytes
        except ImportError:  # pragma: no cover - run as a script
            from safe_io import read_regular_bytes
        raw = read_regular_bytes(path, max_bytes=MAX_ARCHIVE_BYTES, label='archive')
        try:
            payload = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
            raise ValueError(f'invalid archive JSON: {error}') from error
        if not isinstance(payload, dict):
            raise ValueError('archive JSON root must be an object')
        self.from_dict(payload)


class MemoryManager:
    """Quản lý các lớp nhớ: tạm, quan trọng, kỹ năng, lưu trữ nhẹ."""

    def __init__(self):
        self.working = WorkingMemory()
        self.important = ImportantMemory()
        self.skills = SkillMemory()
        self.archive = ArchiveMemory()

    def record_event(self, event: Dict[str, Any], *, important: bool = False):
        self.working.add(event)
        if important:
            self.important.add(event)
        self.archive.add_event(event)

    def extract_skill(self, event: Dict[str, Any], *, name: str,
                     tags: Optional[List[str]] = None,
                     confidence: float = 0.5):
        skill = {
            'name': name,
            'tags': tags or [],
            'confidence': float(confidence),
            'last_seen': event.get('time') or event.get('step'),
            'context': event.get('context', {}),
            'action': event.get('action'),
        }
        self.skills.add(skill)
        self.archive.add_skill(skill)
        return skill

    def extract_skill_from_event(self, event: Dict[str, Any], *, name: Optional[str] = None,
                                threshold: float = 0.05):
        """Chuyển một trải nghiệm quan trọng thành một skill nếu nó mang lại
        tín hiệu rõ ràng (thành công / thất bại / done)."""
        reward = float(event.get('reward', 0.0))
        done = bool(event.get('done', False))
        if abs(reward) <= threshold and not done:
            return None
        skill_name = name or ('success_pattern' if reward >= 0 else 'avoid_failure')
        tags = ['important']
        if reward >= 0:
            tags.append('success')
        else:
            tags.append('failure')
        if done:
            tags.append('terminal')
        return self.extract_skill(
            event,
            name=skill_name,
            tags=tags,
            confidence=min(0.99, 0.5 + abs(reward)),
        )

    def refresh_skills(self, current_time: Optional[int] = None, decay: float = 0.02):
        """Cập nhật trạng thái của skill theo thời gian: cũ thì suy giảm độ tin cậy."""
        self.skills.decay(current_time=current_time, decay=decay)
        self.archive.skills = [s for s in self.archive.skills if float(s.get('confidence', 0.0)) > 0.01]
        return self.skills.skills

    @staticmethod
    def _group_key(value: Any) -> Any:
        """Chuẩn hoá giá trị bối cảnh thành khoá băm được, giữ nguyên ngữ nghĩa.

        Mục tiêu dạng vector được làm tròn nhẹ để các biến thể trôi nổi rất nhỏ
        vẫn gộp chung, thay vì mỗi bước lại sinh thêm một nhóm mới.
        """
        if isinstance(value, dict):
            return tuple(sorted(
                (str(k), MemoryManager._group_key(v)) for k, v in value.items()))
        if isinstance(value, (list, tuple)):
            return tuple(MemoryManager._group_key(v) for v in value)
        if isinstance(value, np.ndarray):
            return MemoryManager._group_key(value.tolist())
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, bool) or value is None or isinstance(value, (str, bytes)):
            return value
        if isinstance(value, float):
            return round(value, 3)
        if isinstance(value, int):
            return value
        return str(value)

    @staticmethod
    def _goal_label(goal: Any) -> str:
        """Nhãn ngắn gọn cho tên skill, an toàn cả với mục tiêu dạng vector."""
        if isinstance(goal, str):
            label = goal.strip().replace(' ', '_')
            return label or 'generic'
        if isinstance(goal, (np.ndarray, list, tuple)):
            arr = np.asarray(goal, dtype=np.float32).reshape(-1)
            return 'vec_' + '_'.join(f'{float(v):.2f}' for v in arr[:4])
        return str(goal)

    def summarize_archive_to_skills(self, *, min_events: int = 2,
                                   max_skills: int = 4) -> List[Dict[str, Any]]:
        """Tổng hợp nhiều event cùng mục tiêu từ archive thành một skill reusable.

        Nhóm theo MỤC TIÊU và giữ nguyên kiểu gốc của nó (chuỗi, one-hot hay
        embedding), thay vì chuỗi hoá thành một khoá ký tự. Nhờ vậy bối cảnh
        của skill tổng hợp dùng đúng schema mà `recall_skills` so khớp, nên nó
        thực sự được gọi lại; `observation` không đưa vào khoá vì nó đổi mỗi
        bước và sẽ làm loãng điểm khớp ở phía recall.
        """
        if not self.archive.events:
            return []

        grouped: Dict[Any, Dict[str, Any]] = {}
        for event in self.archive.events:
            context = event.get('context', {})
            goal: Any = None
            if isinstance(context, dict):
                for key in ('goal', 'target'):
                    if key in context:
                        goal = context.get(key)
                        break
            if goal is None or (isinstance(goal, (list, tuple, np.ndarray)) and len(goal) == 0):
                goal = 'generic'
            action = event.get('action')
            action_value = 0.0
            if action is not None:
                arr = np.asarray(action, dtype=np.float32).reshape(-1)
                if arr.size:
                    action_value = float(np.mean(arr))
            key = self._group_key(goal)
            bucket = grouped.setdefault(key, {
                'goal': goal,
                'events': [],
                'reward_total': 0.0,
                'action_values': [],
            })
            bucket['events'].append(event)
            bucket['reward_total'] += float(event.get('reward', 0.0))
            bucket['action_values'].append(action_value)

        created: List[Dict[str, Any]] = []
        for group in grouped.values():
            events = group['events']
            if len(events) < min_events:
                continue
            goal = group['goal']
            action_mean = float(np.mean(group['action_values'])) if group['action_values'] else 0.0
            reward_mean = group['reward_total'] / len(events)
            confidence = min(0.99, 0.35 + max(0.0, reward_mean) + 0.15 * min(len(events), 5))
            skill = {
                'name': f"goal_{self._goal_label(goal)}_pattern",
                'tags': ['archive', 'summarized'],
                'confidence': float(confidence),
                'last_seen': max(int(float(e.get('time', 0))) for e in events),
                'context': {'goal': goal},
                'action': np.asarray([action_mean], dtype=np.float32),
                'count': len(events),
            }
            self.skills.add(skill)
            self.archive.add_skill(skill)
            created.append(skill)

        return created[:max_skills]

    # Minimum graded context similarity for a non-'important' skill to be
    # recalled. 0.5 corresponds to mean |a - b| <= 1 in the context's own units.
    _RECALL_MATCH_MIN = 0.5

    @staticmethod
    def _similarity(a: Any, b: Any) -> float:
        """Độ tương đồng có thứ tự trong [0, 1] giữa hai giá trị bối cảnh.

        - 1.0 khi hai giá trị vô hướng không phải số bằng nhau (chuỗi/bool)
          hoặc khi cả hai key đều vắng mặt;
        - với số và vector: ``1 / (1 + mean|a - b|)`` nên bối cảnh lân cận vẫn
          được nhớ, không chỉ bối cảnh trùng khít;
        - dict lồng nhau: trung bình đệ quy theo key;
        - 0.0 khi khác kiểu hoặc thiếu key.
        """
        if a is None or b is None:
            return 1.0 if a is b else 0.0
        if isinstance(a, (str, bytes, bool)) or isinstance(b, (str, bytes, bool)):
            return 1.0 if a == b else 0.0
        if isinstance(a, dict) and isinstance(b, dict):
            keys = set(a) | set(b)
            if not keys:
                return 1.0
            return float(np.mean(
                [MemoryManager._similarity(a.get(k), b.get(k)) for k in keys]))
        try:
            va = np.asarray(a, dtype=np.float64).reshape(-1)
            vb = np.asarray(b, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            return 1.0 if a == b else 0.0
        if va.size != vb.size:
            return 0.0
        if va.size == 0:
            return 1.0
        return float(1.0 / (1.0 + float(np.mean(np.abs(va - vb)))))

    def recall_skills(self, context: Optional[Dict[str, Any]] = None,
                     *, limit: int = 5) -> List[Dict[str, Any]]:
        """Tìm các skill có cùng bối cảnh nhất.

        Bối cảnh được so khớp theo độ tương đồng (xem `_similarity`) thay vì
        đòi hỏi bằng nhau tuyệt đối, nên các skill gần giống vẫn được gọi lại.
        """
        if not self.skills.skills:
            return []
        if context is None:
            return self.skills.best()[:limit]

        ctx = context.get('context', context) if isinstance(context, dict) else context
        if not isinstance(ctx, dict):
            return self.skills.best()[:limit]

        matches = []
        for skill in self.skills.skills:
            # Diem khop la TRUNG BINH do tuong dong boi canh (trong [0, 1]),
            # khong phai TONG. Cong don lam ky nang co nhieu khoa luon duoc
            # loi the, va khien nguong `_RECALL_MATCH_MIN` (0.5) mat dung
            # nghia — no duoc dinh nghia la mot do tuong dong, khong phai tong.
            score = 0.0
            s_ctx = skill.get('context', {})
            if isinstance(s_ctx, dict) and s_ctx:
                score = float(np.mean([
                    self._similarity(ctx.get(k), v) for k, v in s_ctx.items()]))
            if score >= self._RECALL_MATCH_MIN or 'important' in skill.get('tags', []):
                confidence = float(skill.get('confidence', 0.0))
                matches.append((score, confidence, skill))
        if not matches:
            return self.skills.best()[:limit]
        matches.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [skill for _, _, skill in matches[:limit]]

    def to_dict(self) -> Dict[str, Any]:
        return {'archive': self.archive.to_dict(), 'skills': [s for s in self.skills.skills]}

    def from_dict(self, payload: Optional[Dict[str, Any]]):
        if payload is None:
            return
        if not isinstance(payload, dict):
            raise ValueError('memory manager root must be an object')
        if not payload:
            return
        archive = payload.get('archive', {})
        skills = payload.get('skills', [])
        if not isinstance(archive, dict):
            raise ValueError('memory archive must be an object')
        if not isinstance(skills, list) or any(not isinstance(row, dict) for row in skills):
            raise ValueError('memory skills must be a list of objects')
        self.archive.from_dict(archive)
        self.skills.skills = skills[-self.skills.maxlen:]

    def save(self, path: str):
        import json
        try:
            from .safe_io import open_output
        except ImportError:  # pragma: no cover - run as a script
            from safe_io import open_output
        with open_output(path, append=False) as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    def load(self, path: str):
        import json
        try:
            from .safe_io import read_regular_bytes
        except ImportError:  # pragma: no cover - run as a script
            from safe_io import read_regular_bytes
        raw = read_regular_bytes(path, max_bytes=MAX_ARCHIVE_BYTES, label='archive')
        try:
            payload = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
            raise ValueError(f'invalid archive JSON: {error}') from error
        if not isinstance(payload, dict):
            raise ValueError('archive JSON root must be an object')
        self.from_dict(payload)


class Episode:
    """Mot lan chay lien tuc, khong bi cat ngan."""

    __slots__ = ('values', 'masks', 'texts', 'actions', 'rewards', 'continues',
                 'goals', 'planner_actions', 'length')

    def __init__(self):
        self.values: List[np.ndarray] = []
        self.masks: List[np.ndarray] = []
        self.texts: List[np.ndarray] = []
        self.actions: List[np.ndarray] = []
        self.rewards: List[float] = []
        self.continues: List[float] = []
        self.goals: List[np.ndarray] = []
        self.planner_actions: List[Optional[np.ndarray]] = []
        self.length = 0

    def append(self, enc, action: np.ndarray, reward: float,
               cont: float, goal: np.ndarray, planner_action: Optional[np.ndarray] = None):
        self.values.append(enc['values'])
        self.masks.append(enc['mask'])
        self.texts.append(enc['text'])
        self.actions.append(action)
        self.rewards.append(reward)
        self.continues.append(cont)
        self.goals.append(goal)
        self.planner_actions.append(planner_action)
        self.length += 1

    def __len__(self):
        return self.length


class ReplayBuffer:
    """Kho experience, gioi han dung luong bang so ep."""

    def __init__(self, capacity: int = 50000, seq_len: int = 12):
        self.capacity = capacity
        self.seq_len = seq_len
        self.episodes: List[Episode] = []
        self._total = 0

    def add_episode(self, ep: Episode):
        if ep.length == 0:
            return
        self.episodes.append(ep)
        self._total += ep.length
        # Xoa tu ep cuoi vao. Giu ep moi hon la giu ep dau tien: ep moi
        # phan anh hanh vi hien tai cua mo hinh, ep cu da loi thoi.
        while self._total > self.capacity and self.episodes:
            old = self.episodes.pop(0)
            self._total -= old.length

    @property
    def size(self) -> int:
        return self._total

    def __len__(self) -> int:
        return len(self.episodes)

    def enough(self, batch_size: int) -> bool:
        """Du du lieu de cat chuoi chua? Can it nhat `batch_size` ep, va
        moi ep can du dai gap `seq_len + 1` (vi can o_{t+1})."""
        need = self.seq_len + 1
        ok = [e for e in self.episodes if e.length >= need]
        return len(ok) >= batch_size

    def sample(self, batch_size: int, rng: np.random.Generator) -> Optional[Dict[str, np.ndarray]]:
        """Cat mot lo chuoi ngan. Tra None neu chua du du lieu."""
        need = self.seq_len + 1
        cands = [e for e in self.episodes if e.length >= need]
        if len(cands) < batch_size:
            return None

        idx = rng.integers(0, len(cands), size=batch_size)
        seq = self.seq_len
        act_dim = cands[0].actions[0].shape[0]
        out = {
            'values': np.zeros((batch_size, seq + 1, cands[0].values[0].shape[0]), np.float32),
            'masks': np.zeros((batch_size, seq + 1, cands[0].masks[0].shape[0]), np.float32),
            'texts': np.zeros((batch_size, seq + 1, cands[0].texts[0].shape[0]), np.float32),
            'actions': np.zeros((batch_size, seq, act_dim), np.float32),
            'rewards': np.zeros((batch_size, seq), np.float32),
            'continues': np.zeros((batch_size, seq), np.float32),
            'goals': np.zeros((batch_size, seq, cands[0].goals[0].shape[0]), np.float32),
            'valid': np.ones((batch_size, seq), np.float32),
            'planner_actions': np.zeros((batch_size, seq + 1, act_dim), np.float32),
            'planner_valid': np.zeros((batch_size, seq + 1), np.float32),
        }

        for b, ci in enumerate(idx):
            ep = cands[ci]
            # Old pickled episodes predate planner_actions; treat them as empty.
            planner_actions = getattr(ep, 'planner_actions', None) or []
            # `high` = seq + 1 - 1 = seq, de duoc o_{t+1} o buoc cuoi.
            start = rng.integers(0, ep.length - need + 1)
            for t in range(seq):
                s = start + t
                out['values'][b, t] = ep.values[s]
                out['masks'][b, t] = ep.masks[s]
                out['texts'][b, t] = ep.texts[s]
                out['actions'][b, t] = ep.actions[s]
                out['rewards'][b, t] = ep.rewards[s]
                out['continues'][b, t] = ep.continues[s]
                out['goals'][b, t] = ep.goals[s]
                pa = planner_actions[s] if s < len(planner_actions) else None
                if pa is not None:
                    pa_arr = np.asarray(pa, dtype=np.float32).reshape(-1)
                    n = min(pa_arr.size, act_dim)
                    out['planner_actions'][b, t, :n] = pa_arr[:n]
                    out['planner_valid'][b, t] = 1.0
                # Buoc ngay sau khi ep ket thuc thi khong hop le — dau
                # chuoi qua ranh gioi, khong giu bo nho sang ep sau.
                out['valid'][b, t] = ep.continues[s]
            s = start + seq
            out['values'][b, seq] = ep.values[s]
            out['masks'][b, seq] = ep.masks[s]
            out['texts'][b, seq] = ep.texts[s]
            pa = planner_actions[s] if s < len(planner_actions) else None
            if pa is not None:
                pa_arr = np.asarray(pa, dtype=np.float32).reshape(-1)
                n = min(pa_arr.size, act_dim)
                out['planner_actions'][b, seq, :n] = pa_arr[:n]
                out['planner_valid'][b, seq] = 1.0
        return out