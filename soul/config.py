"""Cấu hình mô hình — không phụ thuộc gì ngoài PyTorch và NumPy."""

import math
from dataclasses import dataclass, asdict, field
from typing import Any, Dict


@dataclass
class ObsConfig:
    """Cách biến dữ liệu thô thành vector.

    `max_features` là ngân sách số ô cho mọi con số trong dữ liệu. Khi dữ
    liệu có nhiều trường hơn ngân sách, phần vượt bị đếm ở `overflow`
    thay vì bị cắt lặng lẽ — muốn biết mô hình đang bỏ gì thì đọc số đó.
    """

    max_features: int = 256
    # Chuỗi (nhãn, tên lớp, mã sự kiện...) băm vào rổ theo kiểu nhiều-nhịp.
    # Nhiều chuỗi dùng chung rổ là chấp nhận được: nó chỉ gợi ý "có loại gì
    # đó ở đây", còn đường dẫn đầy đủ vẫn giữ ở phần số và phần mask.
    text_buckets: int = 128
    # Giá trị ngoài khoảng này bị bóp lại trước khi vào mô hình.
    clip: float = 20.0
    # Thang thời gian: nếu trường `time` đang đo theo số bước, ta nên
    # chuẩn hóa theo cả phạm vi bài toán để không bị bão hòa sớm.
    time_scale: float = 200.0

    def __post_init__(self):
        for name, value in (('max_features', self.max_features),
                            ('text_buckets', self.text_buckets)):
            if (isinstance(value, bool) or not isinstance(value, int)
                    or value < 1):
                raise ValueError(f'{name} must be a positive integer')
        for name, value in (('clip', self.clip), ('time_scale', self.time_scale)):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value <= 0):
                raise ValueError(f'{name} must be a finite positive number')


@dataclass
class ModelConfig:
    """Kích thước mô hình.

    Mặc định nhỏ có chủ đích: muốn thấy loss giảm trên máy không GPU thì
    phải chạy được nhiều lần trong một buổi. Kích thước này vẫn đủ để học
    động lực của một hệ đơn giản — và đã đo được điều đó (xem demo.py).
    """

    # --- Nhận thức ---
    hidden_dim: int = 96
    latent_dim: int = 24
    # Cach dien giai latent: "gaussian" (mac dinh) hoac "categorical"
    # (chia latent_dim thanh cac nhom, moi nhom mot bien categorical lay
    # mau straight-through). Item M, docs/SOUL_ROADMAP.md.
    latent_kind: str = 'gaussian'
    # So lop moi nhom khi latent_kind="categorical"; latent_dim phai chia het.
    cat_classes: int = 4
    # Spatial 7x7 patch encoder (opt-in, default off). A 3x3 convolution reads
    # the MiniCraft `patch` cells as a grid instead of only as 49 flat features;
    # the flat values are still in the input, this branch only adds the layout.
    patch_conv: bool = False

    # --- Hành động ---
    action_dim: int = 4
    # Số chiều rời rạc ở CUỐI vector hành động, biểu diễn one-hot.
    # Phần còn lại là liên tục. Tách riêng vì hồi quy MSE lên one-hot sẽ
    # cho kết quả 0.35/0.35 — hành động ra giữa chừng, vô nghĩa.
    discrete_dim: int = 0
    # Sàn độ lệch chuẩn của policy (xem `MIN_STD` trong model.py). 0.6 giữ
    # nguyên hành vi cũ; hạ thấp là một biến thí nghiệm, không phải mặc
    # định mới. Eval dùng mean (deterministic) nên sàn này chỉ đổi mức
    # khám phá khi train.
    min_policy_std: float = 0.6

    # --- Mục tiêu ---
    goal_dim: int = 4
    # Có dùng vector mục tiêu khi huấn luyện không. Không dùng thì mô hình
    # vẫn học được thế giới, chỉ không học "việc cần làm".
    use_goal: bool = True

    # --- Lập kế hoạch khi hành động (CEM) ---
    plan_horizon: int = 8
    plan_samples: int = 96
    plan_elite: int = 10
    # Reserved: only the diagnostic CEM in `soul/plan.py` reads an `iters`
    # argument; `Soul.act()` does one sampling pass and never reads this.
    # Kept for config/checkpoint compatibility.
    plan_iters: int = 4
    # Break planner ties toward actions rarely used in the current episode.
    # Only applied when every discrete action is scored (exhaustive planning).
    action_repeat_penalty: float = 0.3
    # Trong so cua value head trong diem so lap ke hoach. 0.0 giu nguyen
    # planner cu (chi thuong truoc mat); > 0 them gamma * V(s') de uoc
    # luong hau qua dai han. Da do tren 4 train seed (2-5): w=2 thang w=0
    # tren cac block moi (docs/PLAN_VALUE_RESULTS.md), nen day la mac dinh
    # moi tu 2026-12-09. Checkpoint cu van giu gia tri da luu.
    plan_value_weight: float = 2.0
    # Moi truong va replay luu hanh dong DA clip vao mien hop le. Planner
    # phai cham diem dung hanh dong do, neu khong no co the chon mot hanh
    # dong ma mo hinh du doan sai (vi mo hinh chua tung thay no).
    plan_clip_actions: bool = True
    # Bat rollout nhieu buoc cho top `plan_elite` ung vien, dung
    # `plan_horizon` buoc. Mac dinh tat de giu nguyen hanh vi cu.
    plan_rollout: bool = False
    # Trong so distillation: policy hoc tu hanh dong planner chon.
    # 0.0 = tat. Khi > 0, them loss MSE giua policy mean va action
    # duoc planner chon (chi cho phan lien tuc).
    plan_distill_weight: float = 0.0
    # Trong so behaviour cloning tren du lieu replay (0.0 = tat, giu nguyen
    # hanh vi cu). Dung cho bai co hanh dong roi rac: policy hoc truc tiep
    # tu hanh dong da ghi, khong cho doi actor-critic tuong tuong.
    bc_weight: float = 0.0
    # 1 = current one-step BC. k>1 = predict k future actions from one state
    # (action chunking); only the first action is executed. Opt-in, default 1.
    bc_chunk: int = 1
    # Give the policy head the encoded observation vector in addition to
    # (h, z, goal). Measured on T_tools train seeds: z-only 0/10 rollouts,
    # z + raw 6/10 with the same labels, so the latent path loses control
    # information. Opt-in, default off; imagined steps pass obs=None (zeros).
    policy_obs: bool = False
    # False = reward/continue heads nhan (h, z) nhu cu. True = them goal_dim
    # vao dau vao, giong Dreamer: reward va continue cung dieu kien len muc
    # tieu, khong chi value. Checkpoint cu mac dinh False; doi default chi
    # sau khi gate do trong docs/SOUL_ROADMAP.md.
    goal_conditioned_heads: bool = False
    # Symlog + two-hot categorical reward/value head bin count. 0 = scalar
    # heads (current default). > 0 = categorical heads over bins on a symlog
    # grid (item F, docs/SOUL_ROADMAP.md). Opt-in until the pre-registered
    # retry passes its gate on both train seeds.
    two_hot_bins: int = 0

    def __post_init__(self):
        for name, value in (('action_dim', self.action_dim),
                            ('latent_dim', self.latent_dim),
                            ('plan_elite', self.plan_elite)):
            if (isinstance(value, bool) or not isinstance(value, int)
                    or value < 1):
                raise ValueError(f'{name} must be a positive integer')
        if (isinstance(self.discrete_dim, bool)
                or not isinstance(self.discrete_dim, int)
                or not 0 <= self.discrete_dim <= self.action_dim):
            raise ValueError(
                f'discrete_dim ({self.discrete_dim}) phải nằm trong '
                f'[0, action_dim ({self.action_dim})].'
            )
        if self.plan_elite >= self.plan_samples:
            raise ValueError('plan_elite phải nhỏ hơn plan_samples.')
        if (isinstance(self.min_policy_std, bool)
                or not isinstance(self.min_policy_std, (int, float))
                or not math.isfinite(self.min_policy_std)
                or self.min_policy_std <= 0):
            raise ValueError('min_policy_std must be a positive finite number')
        if self.latent_dim < 2:
            raise ValueError('latent_dim phải >= 2, nếu không KL không nghĩa được.')
        if (isinstance(self.goal_dim, bool)
                or not isinstance(self.goal_dim, int)
                or self.goal_dim < 0):
            raise ValueError('goal_dim must be a non-negative integer')
        if not isinstance(self.use_goal, bool):
            raise ValueError('use_goal must be a boolean')
        for name, value in (('hidden_dim', self.hidden_dim),
                            ('plan_horizon', self.plan_horizon),
                            ('plan_samples', self.plan_samples)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if (isinstance(self.plan_iters, bool)
                or not isinstance(self.plan_iters, int)
                or self.plan_iters < 0):
            raise ValueError('plan_iters must be a non-negative integer')
        if (isinstance(self.action_repeat_penalty, bool)
                or not isinstance(self.action_repeat_penalty, (int, float))
                or not math.isfinite(self.action_repeat_penalty)
                or self.action_repeat_penalty < 0):
            raise ValueError(
                'action_repeat_penalty must be a non-negative finite number')
        if (isinstance(self.plan_value_weight, bool)
                or not isinstance(self.plan_value_weight, (int, float))
                or not math.isfinite(self.plan_value_weight)
                or self.plan_value_weight < 0):
            raise ValueError(
                'plan_value_weight must be a non-negative finite number')
        if not isinstance(self.plan_clip_actions, bool):
            raise ValueError('plan_clip_actions must be a boolean')
        if not isinstance(self.plan_rollout, bool):
            raise ValueError('plan_rollout must be a boolean')
        if (isinstance(self.plan_distill_weight, bool)
                or not isinstance(self.plan_distill_weight, (int, float))
                or not math.isfinite(self.plan_distill_weight)
                or self.plan_distill_weight < 0):
            raise ValueError(
                'plan_distill_weight must be a non-negative finite number')
        if (isinstance(self.bc_weight, bool)
                or not isinstance(self.bc_weight, (int, float))
                or not math.isfinite(self.bc_weight)
                or self.bc_weight < 0):
            raise ValueError('bc_weight must be a non-negative finite number')

        if (isinstance(self.bc_chunk, bool)
                or not isinstance(self.bc_chunk, int)
                or self.bc_chunk < 1):
            raise ValueError('bc_chunk must be a positive integer')
        if not isinstance(self.policy_obs, bool):
            raise ValueError('policy_obs must be a boolean')
        if not isinstance(self.goal_conditioned_heads, bool):
            raise ValueError('goal_conditioned_heads must be a boolean')
        if (isinstance(self.two_hot_bins, bool)
                or not isinstance(self.two_hot_bins, int)
                or self.two_hot_bins < 0
                or self.two_hot_bins == 1):
            raise ValueError('two_hot_bins must be 0 or at least 2')
        if self.latent_kind not in ('gaussian', 'categorical'):
            raise ValueError(
                f"latent_kind ({self.latent_kind}) must be 'gaussian' or "
                "'categorical'")
        if (isinstance(self.cat_classes, bool)
                or not isinstance(self.cat_classes, int)
                or self.cat_classes < 2):
            raise ValueError('cat_classes must be an integer >= 2')
        if (self.latent_kind == 'categorical'
                and self.latent_dim % self.cat_classes != 0):
            raise ValueError(
                'latent_dim must be divisible by cat_classes for a '
                'categorical latent')


@dataclass
class TrainConfig:
    """Siêu tham số học."""

    lr: float = 3e-4
    weight_decay: float = 0.0
    grad_clip: float = 100.0

    # Toc do hoc rieng cho CAC DAU DU DOAN (reward, value, continue, policy,
    # decoder). Tang bieu dien (encoder + dynamics) van dung `lr` ben tren.
    #
    # Do bang so do tren cung latent, batch 16, 3000 buoc (diag_sweep.py):
    #     lr 3e-4 -> R2 -13.2%   (te hon ca doan hang so)
    #     lr 1e-3 -> R2  51.2%
    #     lr 3e-3 -> R2  69.3%
    #
    # Va o luong mau nhin thay bang nhau, IT buoc te hon:
    #     batch  16 x 12000 buoc -> R2 75.6%
    #     batch 256 x   750 buoc -> R2 36.0%
    #
    # Hai so do do noi cung mot dieu: thieu SO BUOC toi uu, khong phai
    # thieu du lieu. Cac dau chi DOC latent, khong dung de dua latent, nen
    # cho phep chung hoc nhanh hon; tang bieu dien giu nhip cham.
    head_lr: float = 3e-3

    # Policy dung `policy_lr`, KHONG dung `head_lr`.
    #
    # Do bang so do (diag_gscale.py), buoc 251:
    #     policy 0.33 | reward 29.76 | value 5.63 | encoder 13.42
    #
    # Gradient policy nho HON 90 lan so voi reward head — nhung Adam
    # chuan hoa theo tung tham so, nen buoc di van gan bang `lr` bao ke
    # gradient co nho den dau.
    #
    # Hai mat khac nhau:
    #   - reward head muc tieu co hai chieu, no hoi tu quanh toi uu roi
    #     dao dong, khong trôi.
    #   - actor muc tieu MONO TON ("day mean ve phia thuong cao"), nen
    #     no TRON mot mach ve bien `tanh` roi ket o do.
    #
    # Do la ly do policy bao hoa o +-MAX_MEN o cac lan chay khac nhau:
    # chay nao tinh may cung dung mot lan, chay nao thi het — tuc la
    # chay chiem, khong phai hoc duoc.
    policy_lr: float = 1e-4



    # Trọng số từng thành phần. Chúng KHÔNG cùng đơn vị: KL đo bằng nat,
    # MSE đo bằng bình phương sai, BCE đo bằng log-xác suất. Không cân
    # bằng thì thành phần to đơn vị sẽ áp đảo và phần còn lại học không
    # được gì — đó là lý do các giá trị này phải chỉnh tay từng cái.
    w_recon: float = 1.0
    w_kl: float = 0.5
    # KL BALANCING (DreamerV3): trong hai nhanh cua KL,
    #   KL(sg(post)||prior)   day PRIOR  doan trang thai tu qua khu
    #   KL(post||sg(prior))   day ENCODER bam theo phan phoi that
    # `sg(prior)` o nhanh hai la diem then chot: so hang entropy
    # `log(sigma_prior/sigma_post)` o do khong keo duoc phuong sai
    # posterior ve 0.
    kl_prior_weight: float = 1.0
    # KL balancing (nhanh `KL(post || sg(prior))`) — MAC DINH TAT.
    #
    # Da thu bat va DO DUOC (3000 buoc, prior 1 buoc):
    #     std<=0.6, balancing 0.1 : prior x 0.0316  prior v 0.0626
    #     std<=0.6, sg thuan     : prior x 0.0217  prior v 0.0207
    #     std<=1.5, balancing 0.1 : prior x 0.0583  prior v 0.2264
    #     std<=1.5, sg thuan     : prior x 0.0155  prior v 0.0196
    #
    # Nhanh thu hai lam prior TE HON o ca hai tran. Ly do: no keo
    # `sigma_post` ve phia `sigma_prior`, ma chinh prior la thu can
    # phong rong ra — nen prior bi thu hep lai theo.
    #
    # Giu cong thuc de con do lai duoc tren du lieu khac, nhung mac dinh
    # de 0.0 (khong dung).
    kl_post_weight: float = 0.0
    # Ngưỡng KL miễn phí: cho phép prior lệch khỏi posterior tới mức này
    # mà không bị phạt. Không có nó, KL sẽ thắng và prior bị kéo về 0 —
    # lúc đó mô hình "thế giới" biến thành máy ghi âm, chẳng dự đoán gì.
    # NGUONG KL MIEN PHI — thu thuc do bat buoc, xem `diag` ben duoi.
    #
    # Do tren mo hinh da huanc (4 lo, cat ca hai nguong):
    #     KL that trung binh        = 0.43 nats
    #     free_nats = 1.0  -> ||grad prior|| = 0.0 (2/4 lo), 0.18 (2 lo)
    #     free_nats = 0.05 -> ||grad prior|| = 0.75 ... 0.92, deu lo
    #
    # Ly do: `torch.maximum(kl, free_nats)` cat TUNG phan tu. KL that
    # chi ~0.43 < 1.0, nen o hau het thoi gian ham cat bang hang so va
    # gradient = 0. Prior CHI duoc hoc o nhung buoc KL da vuot nguong —
    # tuc la dung cho noi no da te. Prior viet sai 4-5 lan it hon, va
    # chi mot phan nho thoi gian.
    #
    # Hieu ung do truc tiep len muc tieu cua ca chuoi:
    #     CEM lap ke hoach bang mo hinh      : -143.4
    #     khong dieu khien (a=0)            :  -86.6
    #     PD                                :  -19.1
    # va do chinh xac MOT BUOC cua prior: Delta v sai 1.018 lan "doan
    # hang so" — tuc te hon ca doan moi trung binh.
    free_nats: float = 0.05
    # Tran `std` cua latent, chi con nhu luoi an toan.
    #
    # Do duoc: voi tran cung 0.6, `post_std` bi GHIM DUNG o 0.6 trong khi
    # `post_mean_std` lan deu 1.3 -> 1.7 -> 2.7. Mot chan luon cham bien
    # nghia la no dang EP mo hinh, va mo hinh dap lai bang cach phinh thang
    # latent. Nen n loi: phan lon viec can bang thang do giao cho KL
    # balancing, chan chi chan bien do chay mat.
    # TRAN std latent — nay la LUOI AN TOAN, khong phai co che can bang.
    #
    # Do bang so do 3000 buoc (prior 1 buoc):
    #     std<=0.6, sg : prior x 0.0217  prior v 0.0207  post_std 0.600 (GHIM)
    #     std<=1.5, sg : prior x 0.0155  prior v 0.0196  post_std 0.025 (TU CHON)
    #
    # `post_std = 0.600` o dong tren la "ghim" — mot chan luon cham bien.
    # Chan do KHONG giup mo hinh, no chan: buoc `sg` tren posterior da
    # cho phep encoder tu chon thang latent, va voi chan 0.6 no khong
    # bao gio chon duoc. Mot lat latent siet (std 0.025) giup prior
    # chinh xac gap nhieu.
    latent_std_max: float = 1.5
    w_reward: float = 1.0
    w_continue: float = 0.5
    # Phat hien tac dong cua hanh dong toi trang thai tiep theo.
    # Day la luc `Soul` thay duoc "neu lam X thi the gioi se di chuyen
    # nhu the nao" — trong logic cua con nguoi, do la su suy doan.
    w_action_effect: float = 0.5
    # Trong so policy TANG so voi ban goc (0.5). Ly do: policy phai
    # thang bang hien trong khung gia tri cua value head. Neu value head
    # "chay" nhanh hon, advantage sai ngay -> policy hoc theo tin hieu
    # sai. Cho policy nhieu tieng hon giup no dung truoc khi value head
    # theo kip.
    w_policy: float = 1.0
    w_value: float = 0.5

    # Trộn prior/post. GIÁ TRỊ CUỐI CÙNG lúc huấn luyện.
    #
    # CANH BAO: cai dat cu 0.05 co dinh la nguoc nguoc — no nghia la
    # `z = 0.05*posterior + 0.95*prior`, tuc 95% latent chay vao GRU la
    # prior, khong phai quan sat. Trong khi do `act()` luc suy luan lai
    # dung 100% `q_mu`. Hai che do lech nhau.
    #
    # Dreamer goi ky thuat nay la "slow posterior": `mix` bat dau o 0 va
    # TANG DAN len 1, de dynamics hoc duoc truoc khi tin quan sat. Dinh
    # no o 0.05 thi tuong duong giu o dau do vinh vien — cai gi can
    # tang, ta giu nguyen.
    posterior_mix: float = 1.0
    # So buoc de `mix` leo tu 0 len `posterior_mix`.
    slow_posterior_updates: int = 1000
    gamma: float = 0.99
    # Chuẩn hoá lợi thế: chuẩn hoá theo lô làm loss policy ổn định hơn
    # nhiều so với giữ thang tuyệt đối.
    # Reserved: the old REINFORCE path that read this was removed; the
    # imagined actor-critic does not use it. Kept for checkpoint compatibility.
    normalize_advantage: bool = True
    # Entropy bonus trong TUONG TUONG (xem imagine.py).
    #
    # Gia tri do duoc bang SO DO, khong phai chon theo cam tinh:
    #     ent=0.01   -> do nhay cam 0.0000 (policy THAN HANG SO, hong)
    #     ent=0.001  -> 0.0067
    #     ent=0.0001 -> 0.0122  <- tot nhat, thuong tot nhat
    #
    # Ly do: mau trong tuong tuong lay ra ngay, khong can entropy de
    # "mo" gi (nhu khi dung du lieu thuc). Entropy o day chi nen GIU
    # muc kham pha toi thieu. Dat cao hon se doi lai muc do kham pha
    # bang muc do "an toan", va policy dung lai thanh mot hang so.
    entropy_weight: float = 1e-4
    # Do dai chuoi tuong tuong. Dai hon = tin hieu xa hon, nhung chiem
    # nhieu tinh toan va tang thoi gian hoc. 12 buoc du cho bai con lac.
    imagine_horizon: int = 12

    # Lịch trình học.
    batch_size: int = 16
    seq_len: int = 12
    replay_capacity: int = 50000
    # Số bước học cho mỗi lần nhận dữ liệu mới. Hai bước/lô cho cùng
    # một lượng dữ liệu giúp action-effect MSE giảm ~13% ở 150 lô smoke
    # (0.002676 -> 0.002334) và tăng độ phân biệt action thật/dao động
    # từ 1.71x lên 2.97x. Chạy thêm một optimizer step là chi phí đã đo.
    updates_per_batch: int = 2
    # Reserved: no current schedule reads this. Kept for checkpoint
    # compatibility (see docs/SOUL_ROADMAP.md, audit item E).
    warmup_updates: int = 100
    seed: int = 0

    def __post_init__(self):
        for name, value in (('batch_size', self.batch_size),
                            ('seq_len', self.seq_len),
                            ('updates_per_batch', self.updates_per_batch),
                            ('imagine_horizon', self.imagine_horizon)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        for name, value in (('warmup_updates', self.warmup_updates),
                            ('slow_posterior_updates',
                             self.slow_posterior_updates),
                            ('seed', self.seed)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f'{name} must be a non-negative integer')
        if (isinstance(self.gamma, bool)
                or not isinstance(self.gamma, (int, float))
                or not math.isfinite(self.gamma)
                or not 0.0 <= self.gamma <= 1.0):
            raise ValueError('gamma must be a number in [0, 1]')
        for name, value in (('entropy_weight', self.entropy_weight),
                            ('weight_decay', self.weight_decay)):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f'{name} must be a non-negative finite number')
        if (isinstance(self.grad_clip, bool)
                or not isinstance(self.grad_clip, (int, float))
                or not math.isfinite(self.grad_clip) or self.grad_clip <= 0):
            raise ValueError('grad_clip must be a positive finite number')
        for name, value in (('lr', self.lr), ('head_lr', self.head_lr),
                            ('policy_lr', self.policy_lr),
                            ('latent_std_max', self.latent_std_max)):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value <= 0):
                raise ValueError(f'{name} must be a positive finite number')
        for name, value in (('w_recon', self.w_recon), ('w_kl', self.w_kl),
                            ('kl_prior_weight', self.kl_prior_weight),
                            ('kl_post_weight', self.kl_post_weight),
                            ('free_nats', self.free_nats),
                            ('w_reward', self.w_reward),
                            ('w_continue', self.w_continue),
                            ('w_action_effect', self.w_action_effect),
                            ('w_policy', self.w_policy),
                            ('w_value', self.w_value)):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f'{name} must be a non-negative finite number')
        if (isinstance(self.posterior_mix, bool)
                or not isinstance(self.posterior_mix, (int, float))
                or not math.isfinite(self.posterior_mix)
                or not 0.0 <= self.posterior_mix <= 1.0):
            raise ValueError('posterior_mix must be a number in [0, 1]')
        if not isinstance(self.normalize_advantage, bool):
            raise ValueError('normalize_advantage must be a boolean')
        if (isinstance(self.replay_capacity, bool)
                or not isinstance(self.replay_capacity, int)
                or self.replay_capacity < 1):
            raise ValueError('replay_capacity must be a positive integer')


@dataclass
class Config:
    """Gói cả ba phần — thứ duy nhất cần truyền vào Soul."""

    model: ModelConfig = field(default_factory=ModelConfig)
    obs: ObsConfig = field(default_factory=ObsConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    device: str = 'cpu'

    def to_dict(self) -> Dict[str, Any]:
        return {
            'model': asdict(self.model),
            'obs': asdict(self.obs),
            'train': asdict(self.train),
            'device': self.device,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'Config':
        if not isinstance(d, dict):
            raise ValueError('config root must be an object')
        sections = {name: d.get(name, {}) for name in ('model', 'obs', 'train')}
        for name, section in sections.items():
            if not isinstance(section, dict):
                raise ValueError(f'config.{name} must be an object')
        device = d.get('device', 'cpu')
        if not isinstance(device, str) or not device.strip():
            raise ValueError('config.device must be a non-empty string')
        try:
            return cls(
                model=ModelConfig(**sections['model']),
                obs=ObsConfig(**sections['obs']),
                train=TrainConfig(**sections['train']),
                device=device,
            )
        except TypeError as error:
            raise ValueError(f'invalid config: {error}') from error

    def save(self, path: str):
        import json
        try:
            from .safe_io import open_output
        except ImportError:  # pragma: no cover - run as a script
            from safe_io import open_output
        with open_output(path, append=False) as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> 'Config':
        import json
        try:
            from .safe_io import read_regular_bytes
        except ImportError:  # pragma: no cover - run as a script
            from safe_io import read_regular_bytes
        raw = read_regular_bytes(path, max_bytes=1024 * 1024, label='config')
        try:
            value = json.loads(raw.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
            raise ValueError(f'invalid config: {exc}') from exc
        return cls.from_dict(value)
