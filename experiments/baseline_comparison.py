"""
自监督Baseline对比实验
=======================
同一批MuJoCo混合力数据，同一个编码器backbone（Transformer），
只换训练目标：

1. BootStream（因果MSE损失）—— 我们的方法
2. CPC（Contrastive Predictive Coding）—— 预测未来步的对比学习
3. SimCLR —— 同一轨迹不同augmentation的对比学习
4. BYOL —— 非对称自蒸馏，无负样本

评估：冻结编码器 → 线性探针 → R²_mass 和 R²_fric
核心假设：因果属性（质量）不会从预测/对比/重建目标涌现，
          需要因果损失（知道施了多大力、观察多大响应）。

硬件：2080S 8GB 可跑
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import mujoco
import tempfile
import os
from tqdm import tqdm
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import copy

torch.manual_seed(42)
np.random.seed(42)

# ============================================================
# 环境参数（和 mujoco_transfer_mixed.py 一致）
# ============================================================

OBS_DIM = 6; ACT_DIM = 2; K_STEPS = 10
MASS_RANGE = (0.5, 5.0); FRICTION_RANGE = (0.2, 1.5)
FORCE_RANGE = (1.0, 20.0)

MJCF_TEMPLATE = """
<mujoco model="direct_push">
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <default><geom condim="4" solimp="0.9 0.95 0.001" solref="0.02 1"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.8 0.8 0.8 1" friction="0.5 0.005 0.0001"/>
    <body name="table" pos="0 0 0.4">
      <geom name="table_top" type="box" size="0.5 0.5 0.02" rgba="0.6 0.4 0.2 1" friction="0.5 0.005 0.0001"/>
    </body>
    <body name="box" pos="0 0 0.45">
      <joint name="box_x" type="slide" axis="1 0 0" damping="0.1"/>
      <joint name="box_y" type="slide" axis="0 1 0" damping="0.1"/>
      <joint name="box_z" type="slide" axis="0 0 1" limited="true" range="-0.01 0.1" damping="2.0"/>
      <geom name="box_geom" type="box" size="0.04 0.04 0.04"
            mass="{mass}" rgba="0.9 0.3 0.2 1" friction="{friction} 0.005 0.0001"/>
    </body>
    <body name="wall_px" pos="0.45 0 0.47"><geom type="box" size="0.01 0.5 0.05" rgba="0.5 0.5 0.5 0.3"/></body>
    <body name="wall_nx" pos="-0.45 0 0.47"><geom type="box" size="0.01 0.5 0.05" rgba="0.5 0.5 0.5 0.3"/></body>
    <body name="wall_py" pos="0 0.45 0.47"><geom type="box" size="0.5 0.01 0.05" rgba="0.5 0.5 0.5 0.3"/></body>
    <body name="wall_ny" pos="0 -0.45 0.47"><geom type="box" size="0.5 0.01 0.05" rgba="0.5 0.5 0.5 0.3"/></body>
  </worldbody>
  <actuator>
    <motor name="force_x" joint="box_x" gear="1" ctrlrange="-100 100"/>
    <motor name="force_y" joint="box_y" gear="1" ctrlrange="-100 100"/>
  </actuator>
</mujoco>
"""


# ============================================================
# 环境
# ============================================================

class Env:
    def __init__(self):
        self.tmpdir = tempfile.mkdtemp()
        self._cm = 1.0; self._cf = 0.5
        self._load(1.0, 0.5)

    def _load(self, m, f):
        xml = MJCF_TEMPLATE.format(mass=m, friction=f)
        p = os.path.join(self.tmpdir, 'env.xml')
        with open(p, 'w') as fp: fp.write(xml)
        self.model = mujoco.MjModel.from_xml_path(p)
        self.data = mujoco.MjData(self.model)
        self._cm = m; self._cf = f

    def collect_mixed(self, n, force_range=FORCE_RANGE):
        buf = []
        for _ in tqdm(range(n), desc=f"收集数据 F=[{force_range[0]}-{force_range[1]}]N"):
            m = np.random.uniform(*MASS_RANGE)
            f = np.random.uniform(*FRICTION_RANGE)
            if abs(m - self._cm) > 1e-6 or abs(f - self._cf) > 1e-6:
                self._load(m, f)
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[0] = np.random.uniform(-0.1, 0.1)
            self.data.qpos[1] = np.random.uniform(-0.1, 0.1)
            self.data.qpos[2] = 0.0
            mujoco.mj_forward(self.model, self.data)

            force_mag = np.random.uniform(*force_range)
            norm_acts = np.random.uniform(-1, 1, (K_STEPS, ACT_DIM)).astype(np.float32)
            abs_acts = norm_acts * force_mag

            traj = []
            for t in range(K_STEPS):
                self.data.ctrl[0] = abs_acts[t, 0]
                self.data.ctrl[1] = abs_acts[t, 1]
                for _ in range(10):
                    mujoco.mj_step(self.model, self.data)
                obs = np.array([self.data.qpos[0], self.data.qpos[1], self.data.qpos[2],
                                self.data.qvel[0], self.data.qvel[1], self.data.qvel[2]], dtype=np.float32)
                traj.append(obs)

            buf.append((abs_acts, np.array(traj), m, f))
        return buf


# ============================================================
# 共享Backbone：Transformer差分编码器
# ============================================================

class TransformerBackbone(nn.Module):
    """所有方法共享的backbone架构，确保公平对比"""
    def __init__(self, input_dim, d_model=64, d_out=64):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        self.pos = nn.Parameter(torch.randn(1, K_STEPS, d_model) * 0.02)
        el = nn.TransformerEncoderLayer(d_model, 4, d_model * 4, 0.1,
                                        batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(el, 2)
        self.out = nn.Sequential(nn.Linear(d_model, d_out), nn.LayerNorm(d_out))

    def forward(self, diff_seq):
        """输入: (B, K_STEPS, input_dim) 的差分+动作拼接"""
        x = self.proj(diff_seq) + self.pos
        return self.out(self.tf(x).mean(1))  # (B, d_out)

    def forward_seq(self, diff_seq):
        """返回每步的表征，用于CPC"""
        x = self.proj(diff_seq) + self.pos
        return self.tf(x)  # (B, K_STEPS, d_model) -> 经过tf后


def prepare_input(traj, acts):
    """统一的输入预处理：差分编码 + 绝对力值拼接"""
    diff = torch.zeros_like(traj)
    diff[:, 1:] = traj[:, 1:] - traj[:, :-1]
    return torch.cat([diff, acts], dim=-1)  # (B, K, OBS_DIM+ACT_DIM)


# ============================================================
# 模型1：BootStream（我们的方法）
# ============================================================

class BootStream(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = TransformerBackbone(OBS_DIM + ACT_DIM)
        self.prop_head = nn.Sequential(
            nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 2))

    def forward(self, traj, acts):
        x = prepare_input(traj, acts)
        z = self.backbone(x)
        return self.prop_head(z), z

    def encode(self, traj, acts):
        x = prepare_input(traj, acts)
        return self.backbone(x)


# ============================================================
# 模型2：CPC（Contrastive Predictive Coding）
# ============================================================

class CPCModel(nn.Module):
    """
    CPC：用当前上下文预测未来几步的表征。
    正样本=同一轨迹的未来步，负样本=其他轨迹的对应步。
    这是纯时序预测，不包含因果信息。
    """
    def __init__(self, pred_steps=3):
        super().__init__()
        self.backbone = TransformerBackbone(OBS_DIM + ACT_DIM)
        self.pred_steps = pred_steps
        # 每步预测用一个线性头
        self.predictors = nn.ModuleList([
            nn.Linear(64, 64) for _ in range(pred_steps)])
        # 步级编码器（把每步的原始输入映射到对比空间）
        self.step_encoder = nn.Sequential(
            nn.Linear(OBS_DIM + ACT_DIM, 64), nn.GELU(), nn.Linear(64, 64))

    def forward(self, traj, acts):
        x = prepare_input(traj, acts)
        # 上下文向量（全局）
        ctx = self.backbone(x)  # (B, 64)
        # 每步的目标表征
        step_z = self.step_encoder(x)  # (B, K, 64)
        return ctx, step_z

    def encode(self, traj, acts):
        x = prepare_input(traj, acts)
        return self.backbone(x)


def cpc_loss(ctx, step_z, predictors, pred_steps):
    """InfoNCE loss for CPC"""
    B, K, D = step_z.shape
    loss = 0.0
    count = 0
    start = K - pred_steps  # 从这步开始预测
    for i in range(pred_steps):
        target_step = start + i
        if target_step >= K:
            continue
        # 预测
        pred = predictors[i](ctx)  # (B, D)
        target = step_z[:, target_step]  # (B, D)
        # InfoNCE: 正样本=同batch位置，负样本=batch内其他
        pred_n = F.normalize(pred, dim=-1)
        target_n = F.normalize(target, dim=-1)
        logits = torch.mm(pred_n, target_n.T) / 0.07  # (B, B)
        labels = torch.arange(B, device=ctx.device)
        loss += F.cross_entropy(logits, labels)
        count += 1
    return loss / max(count, 1)


# ============================================================
# 模型3：SimCLR
# ============================================================

class SimCLRModel(nn.Module):
    """
    SimCLR：同一轨迹的两个augmented view做正样本对。
    Augmentation：时间裁剪 + 高斯噪声。
    """
    def __init__(self):
        super().__init__()
        self.backbone = TransformerBackbone(OBS_DIM + ACT_DIM)
        self.projector = nn.Sequential(
            nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 64))

    def forward(self, traj, acts):
        x = prepare_input(traj, acts)
        z = self.backbone(x)
        p = self.projector(z)
        return z, p

    def encode(self, traj, acts):
        x = prepare_input(traj, acts)
        return self.backbone(x)


def augment_trajectory(traj, acts):
    """SimCLR的数据增强：加噪声 + 随机时间偏移"""
    B, K, D_obs = traj.shape
    # 高斯噪声
    noise_scale = 0.02
    traj_aug = traj + torch.randn_like(traj) * noise_scale
    acts_aug = acts + torch.randn_like(acts) * noise_scale * 5  # 力的噪声稍大

    # 随机mask 1-2步（置零）
    for b in range(B):
        n_mask = np.random.randint(1, 3)
        mask_steps = np.random.choice(K, n_mask, replace=False)
        traj_aug[b, mask_steps] = traj_aug[b, mask_steps] * 0.5

    return traj_aug, acts_aug


def simclr_loss(p1, p2, temperature=0.07):
    """NT-Xent Loss"""
    B = p1.shape[0]
    p1 = F.normalize(p1, dim=-1)
    p2 = F.normalize(p2, dim=-1)
    # 拼接
    z = torch.cat([p1, p2], dim=0)  # (2B, D)
    sim = torch.mm(z, z.T) / temperature  # (2B, 2B)
    # mask自己
    mask_self = torch.eye(2 * B, device=z.device).bool()
    sim = sim.masked_fill(mask_self, -1e9)
    # 正样本：(i, i+B) 和 (i+B, i)
    labels = torch.cat([torch.arange(B, 2 * B), torch.arange(0, B)]).to(z.device)
    return F.cross_entropy(sim, labels)


# ============================================================
# 模型4：BYOL
# ============================================================

class BYOLModel(nn.Module):
    """
    BYOL：在线网络预测目标网络的表征，无负样本。
    目标网络用EMA更新。
    """
    def __init__(self):
        super().__init__()
        self.online_backbone = TransformerBackbone(OBS_DIM + ACT_DIM)
        self.online_projector = nn.Sequential(
            nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 64))
        self.online_predictor = nn.Sequential(
            nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 64))
        # 目标网络
        self.target_backbone = copy.deepcopy(self.online_backbone)
        self.target_projector = copy.deepcopy(self.online_projector)
        for p in self.target_backbone.parameters():
            p.requires_grad = False
        for p in self.target_projector.parameters():
            p.requires_grad = False

    def update_target(self, tau=0.99):
        with torch.no_grad():
            for op, tp in zip(self.online_backbone.parameters(),
                              self.target_backbone.parameters()):
                tp.data.mul_(tau).add_((1 - tau) * op.data)
            for op, tp in zip(self.online_projector.parameters(),
                              self.target_projector.parameters()):
                tp.data.mul_(tau).add_((1 - tau) * op.data)

    def forward(self, traj, acts, traj_aug, acts_aug):
        x1 = prepare_input(traj, acts)
        x2 = prepare_input(traj_aug, acts_aug)
        # 在线
        z1 = self.online_backbone(x1)
        p1 = self.online_predictor(self.online_projector(z1))
        # 目标
        with torch.no_grad():
            z2 = self.target_backbone(x2)
            t2 = self.target_projector(z2)
        return p1, t2, z1

    def encode(self, traj, acts):
        x = prepare_input(traj, acts)
        return self.online_backbone(x)


def byol_loss(p, t):
    """余弦相似度损失"""
    p = F.normalize(p, dim=-1)
    t = F.normalize(t, dim=-1)
    return 2 - 2 * (p * t).sum(dim=-1).mean()


# ============================================================
# 训练函数
# ============================================================

def train_bootstream(model, buf, device, epochs=80, bs=48):
    """因果MSE损失（我们的方法）"""
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    n_batches = len(buf) // bs + 1
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * n_batches, eta_min=1e-5)
    for epoch in range(epochs):
        model.train()
        np.random.shuffle(buf)
        tl = 0; n = 0
        for i in range(0, len(buf) - bs, bs):
            batch = buf[i:i + bs]
            traj = torch.FloatTensor(np.array([s[1] for s in batch])).to(device)
            acts = torch.FloatTensor(np.array([s[0] for s in batch])).to(device)
            true = torch.FloatTensor(np.array([
                [(s[2] - MASS_RANGE[0]) / (MASS_RANGE[1] - MASS_RANGE[0]),
                 (s[3] - FRICTION_RANGE[0]) / (FRICTION_RANGE[1] - FRICTION_RANGE[0])]
                for s in batch])).to(device)
            pred, _ = model(traj, acts)
            loss = F.mse_loss(pred, true)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tl += loss.item(); n += 1
        if epoch % 20 == 0 or epoch == epochs - 1:
            print(f"  [BootStream] epoch {epoch:3d} | loss={tl / n:.4f}")


def train_cpc(model, buf, device, epochs=80, bs=48):
    """CPC: InfoNCE预测未来步"""
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    n_batches = len(buf) // bs + 1
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * n_batches, eta_min=1e-5)
    for epoch in range(epochs):
        model.train()
        np.random.shuffle(buf)
        tl = 0; n = 0
        for i in range(0, len(buf) - bs, bs):
            batch = buf[i:i + bs]
            traj = torch.FloatTensor(np.array([s[1] for s in batch])).to(device)
            acts = torch.FloatTensor(np.array([s[0] for s in batch])).to(device)
            ctx, step_z = model(traj, acts)
            loss = cpc_loss(ctx, step_z, model.predictors, model.pred_steps)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tl += loss.item(); n += 1
        if epoch % 20 == 0 or epoch == epochs - 1:
            print(f"  [CPC]          epoch {epoch:3d} | loss={tl / n:.4f}")


def train_simclr(model, buf, device, epochs=80, bs=48):
    """SimCLR: NT-Xent对比学习"""
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    n_batches = len(buf) // bs + 1
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * n_batches, eta_min=1e-5)
    for epoch in range(epochs):
        model.train()
        np.random.shuffle(buf)
        tl = 0; n = 0
        for i in range(0, len(buf) - bs, bs):
            batch = buf[i:i + bs]
            traj = torch.FloatTensor(np.array([s[1] for s in batch])).to(device)
            acts = torch.FloatTensor(np.array([s[0] for s in batch])).to(device)
            # 两个view
            traj_aug, acts_aug = augment_trajectory(traj.clone(), acts.clone())
            _, p1 = model(traj, acts)
            _, p2 = model(traj_aug, acts_aug)
            loss = simclr_loss(p1, p2)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tl += loss.item(); n += 1
        if epoch % 20 == 0 or epoch == epochs - 1:
            print(f"  [SimCLR]       epoch {epoch:3d} | loss={tl / n:.4f}")


def train_byol(model, buf, device, epochs=80, bs=48):
    """BYOL: 自蒸馏"""
    opt = torch.optim.AdamW(
        list(model.online_backbone.parameters()) +
        list(model.online_projector.parameters()) +
        list(model.online_predictor.parameters()),
        lr=3e-4, weight_decay=1e-4)
    n_batches = len(buf) // bs + 1
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * n_batches, eta_min=1e-5)
    for epoch in range(epochs):
        model.train()
        np.random.shuffle(buf)
        tl = 0; n = 0
        for i in range(0, len(buf) - bs, bs):
            batch = buf[i:i + bs]
            traj = torch.FloatTensor(np.array([s[1] for s in batch])).to(device)
            acts = torch.FloatTensor(np.array([s[0] for s in batch])).to(device)
            traj_aug, acts_aug = augment_trajectory(traj.clone(), acts.clone())
            p1, t2, _ = model(traj, acts, traj_aug, acts_aug)
            # 对称损失
            p2, t1, _ = model(traj_aug, acts_aug, traj, acts)
            loss = (byol_loss(p1, t2) + byol_loss(p2, t1)) / 2
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            model.update_target()
            tl += loss.item(); n += 1
        if epoch % 20 == 0 or epoch == epochs - 1:
            print(f"  [BYOL]         epoch {epoch:3d} | loss={tl / n:.4f}")


# ============================================================
# 统一评估：冻结编码器 → 线性探针 → R²
# ============================================================

def linear_probe(model, train_buf, test_buf, device):
    """冻结编码器，用Ridge回归评估质量和摩擦力的R²"""
    model.eval()

    def extract(buf):
        all_z, all_mass, all_fric = [], [], []
        bs = 256
        for i in range(0, len(buf), bs):
            batch = buf[i:i + bs]
            traj = torch.FloatTensor(np.array([s[1] for s in batch])).to(device)
            acts = torch.FloatTensor(np.array([s[0] for s in batch])).to(device)
            with torch.no_grad():
                z = model.encode(traj, acts)
            all_z.append(z.cpu().numpy())
            all_mass.extend([s[2] for s in batch])
            all_fric.extend([s[3] for s in batch])
        return np.concatenate(all_z), np.array(all_mass), np.array(all_fric)

    Z_tr, m_tr, f_tr = extract(train_buf)
    Z_te, m_te, f_te = extract(test_buf)

    # 归一化目标
    m_tr_n = (m_tr - MASS_RANGE[0]) / (MASS_RANGE[1] - MASS_RANGE[0])
    m_te_n = (m_te - MASS_RANGE[0]) / (MASS_RANGE[1] - MASS_RANGE[0])
    f_tr_n = (f_tr - FRICTION_RANGE[0]) / (FRICTION_RANGE[1] - FRICTION_RANGE[0])
    f_te_n = (f_te - FRICTION_RANGE[0]) / (FRICTION_RANGE[1] - FRICTION_RANGE[0])

    # Ridge回归
    reg_m = Ridge(alpha=1.0).fit(Z_tr, m_tr_n)
    reg_f = Ridge(alpha=1.0).fit(Z_tr, f_tr_n)

    r2_mass = r2_score(m_te_n, reg_m.predict(Z_te))
    r2_fric = r2_score(f_te_n, reg_f.predict(Z_te))

    return r2_mass, r2_fric


# ============================================================
# 主实验
# ============================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_train", type=int, default=5000)
    parser.add_argument("--n_test", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备：{device}")
    print(f"自监督Baseline对比实验")
    print(f"训练样本：{args.n_train}  测试样本：{args.n_test}  训练轮数：{args.epochs}")
    print(f"{'=' * 65}\n")

    # 收集数据（一次收集，所有方法共用）
    env = Env()
    print("收集训练数据...")
    train_buf = env.collect_mixed(args.n_train)
    print("收集测试数据...")
    test_buf = env.collect_mixed(args.n_test)

    results = {}

    # ---- 1. BootStream（我们的方法） ----
    print(f"\n{'=' * 65}")
    print(f"  训练 BootStream（因果MSE损失）")
    print(f"{'=' * 65}")
    m1 = BootStream().to(device)
    train_bootstream(m1, train_buf, device, args.epochs)
    r2m, r2f = linear_probe(m1, train_buf, test_buf, device)
    results['BootStream\n(Ours)'] = (r2m, r2f)
    print(f"  → R²_mass={r2m:.3f}  R²_fric={r2f:.3f}")

    # ---- 2. CPC ----
    print(f"\n{'=' * 65}")
    print(f"  训练 CPC（InfoNCE未来预测）")
    print(f"{'=' * 65}")
    m2 = CPCModel().to(device)
    train_cpc(m2, train_buf, device, args.epochs)
    r2m, r2f = linear_probe(m2, train_buf, test_buf, device)
    results['CPC'] = (r2m, r2f)
    print(f"  → R²_mass={r2m:.3f}  R²_fric={r2f:.3f}")

    # ---- 3. SimCLR ----
    print(f"\n{'=' * 65}")
    print(f"  训练 SimCLR（NT-Xent对比学习）")
    print(f"{'=' * 65}")
    m3 = SimCLRModel().to(device)
    train_simclr(m3, train_buf, device, args.epochs)
    r2m, r2f = linear_probe(m3, train_buf, test_buf, device)
    results['SimCLR'] = (r2m, r2f)
    print(f"  → R²_mass={r2m:.3f}  R²_fric={r2f:.3f}")

    # ---- 4. BYOL ----
    print(f"\n{'=' * 65}")
    print(f"  训练 BYOL（自蒸馏，无负样本）")
    print(f"{'=' * 65}")
    m4 = BYOLModel().to(device)
    train_byol(m4, train_buf, device, args.epochs)
    r2m, r2f = linear_probe(m4, train_buf, test_buf, device)
    results['BYOL'] = (r2m, r2f)
    print(f"  → R²_mass={r2m:.3f}  R²_fric={r2f:.3f}")

    # ---- 汇总 ----
    print(f"\n{'=' * 65}")
    print(f"  汇总：线性探针 R²（冻结编码器 → Ridge回归）")
    print(f"{'=' * 65}")
    print(f"  {'方法':20s} | {'R²_mass':>8s} | {'R²_fric':>8s}")
    print(f"  {'-'*20}-+-{'-'*8}-+-{'-'*8}")
    for name, (r2m, r2f) in results.items():
        display_name = name.replace('\n', ' ')
        print(f"  {display_name:20s} | {r2m:8.3f} | {r2f:8.3f}")
    print(f"{'=' * 65}")

    # ---- 画图 ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    names = list(results.keys())
    display_names = [n.replace('\n', '\n') for n in names]
    r2_masses = [results[n][0] for n in names]
    r2_frics = [results[n][1] for n in names]
    colors = ['#2196F3', '#FF9800', '#4CAF50', '#9C27B0']

    # R²_mass
    bars1 = axes[0].bar(display_names, r2_masses, color=colors, alpha=0.85,
                        edgecolor='black', linewidth=0.5)
    axes[0].axhline(y=0, color='gray', linestyle='-', alpha=0.3)
    axes[0].set_ylabel('R² (Mass)', fontsize=12)
    axes[0].set_title('Mass Estimation from Frozen Encoder', fontsize=13, fontweight='bold')
    axes[0].set_ylim([-0.3, 1.0])
    for bar, val in zip(bars1, r2_masses):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                     f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    # R²_fric
    bars2 = axes[1].bar(display_names, r2_frics, color=colors, alpha=0.85,
                        edgecolor='black', linewidth=0.5)
    axes[1].axhline(y=0, color='gray', linestyle='-', alpha=0.3)
    axes[1].set_ylabel('R² (Friction)', fontsize=12)
    axes[1].set_title('Friction Estimation from Frozen Encoder', fontsize=13, fontweight='bold')
    axes[1].set_ylim([-0.3, 1.0])
    for bar, val in zip(bars2, r2_frics):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                     f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.suptitle('Self-Supervised Baseline Comparison\n'
                 'MuJoCo Mixed Force (1-20N) · Same Backbone · Linear Probe Evaluation',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('baseline_comparison.png', dpi=150, bbox_inches='tight')
    print(f"\n图片已保存：baseline_comparison.png")

    # ---- 关键分析 ----
    print(f"\n{'=' * 65}")
    print(f"  分析")
    print(f"{'=' * 65}")
    our_r2 = results['BootStream\n(Ours)'][0]
    best_baseline_name = max(['CPC', 'SimCLR', 'BYOL'], key=lambda n: results[n][0])
    best_baseline_r2 = results[best_baseline_name][0]
    print(f"  BootStream R²_mass = {our_r2:.3f}")
    print(f"  最强baseline（{best_baseline_name}）R²_mass = {best_baseline_r2:.3f}")
    if our_r2 > best_baseline_r2 + 0.1:
        print(f"  → BootStream显著优于所有自监督baseline")
        print(f"  → 因果属性不会从预测/对比/自蒸馏目标涌现")
    elif our_r2 > best_baseline_r2:
        print(f"  → BootStream优于baseline，但差距较小，需要更多实验")
    else:
        print(f"  → 意外！baseline表现接近或超过BootStream，需要分析原因")
    print(f"{'=' * 65}")
