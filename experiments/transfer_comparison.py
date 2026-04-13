"""
迁移对比实验：因果目标 vs 自监督目标的可迁移性
================================================
四个方法同一批混合力数据训练，然后在不同固定力范围上评估R²_mass。

核心假设：
- BootStream：理解F=ma，域外迁移仍然有效
- CPC/SimCLR/BYOL：学到的是运动模式的统计规律，换力范围就崩溃

这个实验回答的问题不是"谁的R²更高"，
而是"谁的表征真正理解了因果物理关系"。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import mujoco
import tempfile
import os
import copy
from tqdm import tqdm
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)

# ============================================================
# 参数（和 baseline_comparison.py 一致）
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
        for _ in tqdm(range(n), desc=f"混合F=[{force_range[0]}-{force_range[1]}]N"):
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

    def collect_fixed(self, n, force):
        buf = []
        for _ in tqdm(range(n), desc=f"F={force}N"):
            m = np.random.uniform(*MASS_RANGE)
            f = np.random.uniform(*FRICTION_RANGE)
            if abs(m - self._cm) > 1e-6 or abs(f - self._cf) > 1e-6:
                self._load(m, f)
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[0] = np.random.uniform(-0.1, 0.1)
            self.data.qpos[1] = np.random.uniform(-0.1, 0.1)
            self.data.qpos[2] = 0.0
            mujoco.mj_forward(self.model, self.data)
            norm_acts = np.random.uniform(-1, 1, (K_STEPS, ACT_DIM)).astype(np.float32)
            abs_acts = norm_acts * force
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
# 模型定义（和 baseline_comparison.py 完全一致）
# ============================================================

class TransformerBackbone(nn.Module):
    def __init__(self, input_dim, d_model=64, d_out=64):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        self.pos = nn.Parameter(torch.randn(1, K_STEPS, d_model) * 0.02)
        el = nn.TransformerEncoderLayer(d_model, 4, d_model * 4, 0.1,
                                        batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(el, 2)
        self.out = nn.Sequential(nn.Linear(d_model, d_out), nn.LayerNorm(d_out))

    def forward(self, diff_seq):
        x = self.proj(diff_seq) + self.pos
        return self.out(self.tf(x).mean(1))


def prepare_input(traj, acts):
    diff = torch.zeros_like(traj)
    diff[:, 1:] = traj[:, 1:] - traj[:, :-1]
    return torch.cat([diff, acts], dim=-1)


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


class CPCModel(nn.Module):
    def __init__(self, pred_steps=3):
        super().__init__()
        self.backbone = TransformerBackbone(OBS_DIM + ACT_DIM)
        self.pred_steps = pred_steps
        self.predictors = nn.ModuleList([
            nn.Linear(64, 64) for _ in range(pred_steps)])
        self.step_encoder = nn.Sequential(
            nn.Linear(OBS_DIM + ACT_DIM, 64), nn.GELU(), nn.Linear(64, 64))

    def forward(self, traj, acts):
        x = prepare_input(traj, acts)
        ctx = self.backbone(x)
        step_z = self.step_encoder(x)
        return ctx, step_z

    def encode(self, traj, acts):
        x = prepare_input(traj, acts)
        return self.backbone(x)


class SimCLRModel(nn.Module):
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


class BYOLModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.online_backbone = TransformerBackbone(OBS_DIM + ACT_DIM)
        self.online_projector = nn.Sequential(
            nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 64))
        self.online_predictor = nn.Sequential(
            nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 64))
        self.target_backbone = copy.deepcopy(self.online_backbone)
        self.target_projector = copy.deepcopy(self.online_projector)
        for p in self.target_backbone.parameters(): p.requires_grad = False
        for p in self.target_projector.parameters(): p.requires_grad = False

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
        z1 = self.online_backbone(x1)
        p1 = self.online_predictor(self.online_projector(z1))
        with torch.no_grad():
            z2 = self.target_backbone(x2)
            t2 = self.target_projector(z2)
        return p1, t2, z1

    def encode(self, traj, acts):
        x = prepare_input(traj, acts)
        return self.online_backbone(x)


# ============================================================
# 训练函数（和 baseline_comparison.py 一致）
# ============================================================

def train_bootstream(model, buf, device, epochs=80, bs=48):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, epochs * (len(buf) // bs + 1), eta_min=1e-5)
    for epoch in range(epochs):
        model.train(); np.random.shuffle(buf); tl = 0; n = 0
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
            opt.step(); sched.step(); tl += loss.item(); n += 1
        if epoch % 20 == 0 or epoch == epochs - 1:
            print(f"  [BootStream] epoch {epoch:3d} | loss={tl / n:.4f}")


def cpc_loss(ctx, step_z, predictors, pred_steps):
    B, K, D = step_z.shape
    loss = 0.0; count = 0; start = K - pred_steps
    for i in range(pred_steps):
        target_step = start + i
        if target_step >= K: continue
        pred = predictors[i](ctx)
        target = step_z[:, target_step]
        pred_n = F.normalize(pred, dim=-1)
        target_n = F.normalize(target, dim=-1)
        logits = torch.mm(pred_n, target_n.T) / 0.07
        labels = torch.arange(B, device=ctx.device)
        loss += F.cross_entropy(logits, labels); count += 1
    return loss / max(count, 1)


def train_cpc(model, buf, device, epochs=80, bs=48):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, epochs * (len(buf) // bs + 1), eta_min=1e-5)
    for epoch in range(epochs):
        model.train(); np.random.shuffle(buf); tl = 0; n = 0
        for i in range(0, len(buf) - bs, bs):
            batch = buf[i:i + bs]
            traj = torch.FloatTensor(np.array([s[1] for s in batch])).to(device)
            acts = torch.FloatTensor(np.array([s[0] for s in batch])).to(device)
            ctx, step_z = model(traj, acts)
            loss = cpc_loss(ctx, step_z, model.predictors, model.pred_steps)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); tl += loss.item(); n += 1
        if epoch % 20 == 0 or epoch == epochs - 1:
            print(f"  [CPC]          epoch {epoch:3d} | loss={tl / n:.4f}")


def augment_trajectory(traj, acts):
    B, K, D_obs = traj.shape
    traj_aug = traj + torch.randn_like(traj) * 0.02
    acts_aug = acts + torch.randn_like(acts) * 0.1
    for b in range(B):
        n_mask = np.random.randint(1, 3)
        mask_steps = np.random.choice(K, n_mask, replace=False)
        traj_aug[b, mask_steps] = traj_aug[b, mask_steps] * 0.5
    return traj_aug, acts_aug


def simclr_loss(p1, p2, temperature=0.07):
    B = p1.shape[0]
    p1 = F.normalize(p1, dim=-1); p2 = F.normalize(p2, dim=-1)
    z = torch.cat([p1, p2], dim=0)
    sim = torch.mm(z, z.T) / temperature
    mask_self = torch.eye(2 * B, device=z.device).bool()
    sim = sim.masked_fill(mask_self, -1e9)
    labels = torch.cat([torch.arange(B, 2 * B), torch.arange(0, B)]).to(z.device)
    return F.cross_entropy(sim, labels)


def train_simclr(model, buf, device, epochs=80, bs=48):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, epochs * (len(buf) // bs + 1), eta_min=1e-5)
    for epoch in range(epochs):
        model.train(); np.random.shuffle(buf); tl = 0; n = 0
        for i in range(0, len(buf) - bs, bs):
            batch = buf[i:i + bs]
            traj = torch.FloatTensor(np.array([s[1] for s in batch])).to(device)
            acts = torch.FloatTensor(np.array([s[0] for s in batch])).to(device)
            traj_aug, acts_aug = augment_trajectory(traj.clone(), acts.clone())
            _, p1 = model(traj, acts)
            _, p2 = model(traj_aug, acts_aug)
            loss = simclr_loss(p1, p2)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); tl += loss.item(); n += 1
        if epoch % 20 == 0 or epoch == epochs - 1:
            print(f"  [SimCLR]       epoch {epoch:3d} | loss={tl / n:.4f}")


def byol_loss(p, t):
    p = F.normalize(p, dim=-1); t = F.normalize(t, dim=-1)
    return 2 - 2 * (p * t).sum(dim=-1).mean()


def train_byol(model, buf, device, epochs=80, bs=48):
    opt = torch.optim.AdamW(
        list(model.online_backbone.parameters()) +
        list(model.online_projector.parameters()) +
        list(model.online_predictor.parameters()),
        lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, epochs * (len(buf) // bs + 1), eta_min=1e-5)
    for epoch in range(epochs):
        model.train(); np.random.shuffle(buf); tl = 0; n = 0
        for i in range(0, len(buf) - bs, bs):
            batch = buf[i:i + bs]
            traj = torch.FloatTensor(np.array([s[1] for s in batch])).to(device)
            acts = torch.FloatTensor(np.array([s[0] for s in batch])).to(device)
            traj_aug, acts_aug = augment_trajectory(traj.clone(), acts.clone())
            p1, t2, _ = model(traj, acts, traj_aug, acts_aug)
            p2, t1, _ = model(traj_aug, acts_aug, traj, acts)
            loss = (byol_loss(p1, t2) + byol_loss(p2, t1)) / 2
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); model.update_target()
            tl += loss.item(); n += 1
        if epoch % 20 == 0 or epoch == epochs - 1:
            print(f"  [BYOL]         epoch {epoch:3d} | loss={tl / n:.4f}")


# ============================================================
# 线性探针评估
# ============================================================

def linear_probe_on_buf(model, train_buf, test_buf, device):
    """在给定数据上做线性探针，返回R²_mass"""
    model.eval()

    def extract(buf):
        all_z, all_mass = [], []
        for i in range(0, len(buf), 256):
            batch = buf[i:i + 256]
            traj = torch.FloatTensor(np.array([s[1] for s in batch])).to(device)
            acts = torch.FloatTensor(np.array([s[0] for s in batch])).to(device)
            with torch.no_grad():
                z = model.encode(traj, acts)
            all_z.append(z.cpu().numpy())
            all_mass.extend([s[2] for s in batch])
        return np.concatenate(all_z), np.array(all_mass)

    Z_tr, m_tr = extract(train_buf)
    Z_te, m_te = extract(test_buf)

    m_tr_n = (m_tr - MASS_RANGE[0]) / (MASS_RANGE[1] - MASS_RANGE[0])
    m_te_n = (m_te - MASS_RANGE[0]) / (MASS_RANGE[1] - MASS_RANGE[0])

    reg = Ridge(alpha=1.0).fit(Z_tr, m_tr_n)
    return r2_score(m_te_n, reg.predict(Z_te))


# ============================================================
# 主实验
# ============================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_train", type=int, default=5000)
    parser.add_argument("--n_test", type=int, default=1000,
                        help="每个力范围的测试样本数")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备：{device}")
    print(f"迁移对比实验：因果目标 vs 自监督目标")
    print(f"训练：混合力 {FORCE_RANGE[0]}-{FORCE_RANGE[1]}N × {args.n_train}条")
    print(f"测试：每个力范围 {args.n_test}条")
    print(f"{'=' * 65}\n")

    env = Env()

    # 收集训练数据
    print("收集训练数据...")
    train_buf = env.collect_mixed(args.n_train)

    # 训练四个模型
    models = {}

    print(f"\n{'=' * 65}")
    print(f"  训练 BootStream")
    print(f"{'=' * 65}")
    m1 = BootStream().to(device)
    train_bootstream(m1, train_buf, device, args.epochs)
    models['BootStream (Ours)'] = m1

    print(f"\n{'=' * 65}")
    print(f"  训练 CPC")
    print(f"{'=' * 65}")
    m2 = CPCModel().to(device)
    train_cpc(m2, train_buf, device, args.epochs)
    models['CPC'] = m2

    print(f"\n{'=' * 65}")
    print(f"  训练 SimCLR")
    print(f"{'=' * 65}")
    m3 = SimCLRModel().to(device)
    train_simclr(m3, train_buf, device, args.epochs)
    models['SimCLR'] = m3

    print(f"\n{'=' * 65}")
    print(f"  训练 BYOL")
    print(f"{'=' * 65}")
    m4 = BYOLModel().to(device)
    train_byol(m4, train_buf, device, args.epochs)
    models['BYOL'] = m4

    # 迁移评估
    test_forces = [5.0, 10.0, 15.0, 20.0, 30.0, 50.0]
    # 标记域内/域外
    force_labels = {}
    for f in test_forces:
        if FORCE_RANGE[0] <= f <= FORCE_RANGE[1]:
            force_labels[f] = 'in'
        else:
            force_labels[f] = 'out'

    print(f"\n{'=' * 65}")
    print(f"  收集各力范围测试数据")
    print(f"{'=' * 65}")

    test_bufs = {}
    for force in test_forces:
        test_bufs[force] = env.collect_fixed(args.n_test, force)

    # 在混合训练数据上拟合线性探针，在各力范围上评估
    print(f"\n{'=' * 65}")
    print(f"  迁移评估（训练数据拟合探针 → 各力范围评估）")
    print(f"{'=' * 65}")

    all_results = {}  # {method_name: {force: r2_mass}}

    for mname, model in models.items():
        all_results[mname] = {}
        for force in test_forces:
            r2 = linear_probe_on_buf(model, train_buf, test_bufs[force], device)
            tag = "域内" if force_labels[force] == 'in' else "域外"
            all_results[mname][force] = r2
            print(f"  {mname:22s} | F={force:5.1f}N ({tag}) | R²_mass={r2:.3f}")
        print()

    # ============================================================
    # 汇总表格
    # ============================================================
    print(f"\n{'=' * 65}")
    print(f"  汇总表格")
    print(f"{'=' * 65}")
    header = f"  {'方法':22s}"
    for f in test_forces:
        tag = "★" if force_labels[f] == 'out' else " "
        header += f" | {f:4.0f}N{tag}"
    print(header)
    print(f"  {'-' * 22}" + ("-+-" + "-" * 6) * len(test_forces))
    for mname in models:
        row = f"  {mname:22s}"
        for f in test_forces:
            r2 = all_results[mname][f]
            row += f" | {r2:5.3f} "
        print(row)
    print(f"  ★ = 域外（训练范围外）")
    print(f"{'=' * 65}")

    # ============================================================
    # 画图：折线图，X轴=力范围，Y轴=R²_mass，每个方法一条线
    # ============================================================
    fig, ax = plt.subplots(1, 1, figsize=(12, 7))

    colors = {'BootStream (Ours)': '#2196F3', 'CPC': '#FF9800',
              'SimCLR': '#4CAF50', 'BYOL': '#9C27B0'}
    markers = {'BootStream (Ours)': 'o', 'CPC': 's', 'SimCLR': '^', 'BYOL': 'D'}

    for mname in models:
        forces_plot = test_forces
        r2s = [all_results[mname][f] for f in forces_plot]
        ax.plot(forces_plot, r2s, color=colors[mname], marker=markers[mname],
                linewidth=2.5, markersize=8, label=mname, alpha=0.9)

    # 域外区域标记
    ax.axvspan(FORCE_RANGE[1], max(test_forces) + 2, alpha=0.08, color='red',
               label='Out-of-distribution')
    ax.axvline(x=FORCE_RANGE[1], color='red', linestyle='--', alpha=0.4)
    ax.axhline(y=0, color='gray', linestyle='-', alpha=0.3)

    ax.set_xlabel('Force Magnitude (N)', fontsize=13)
    ax.set_ylabel('R² (Mass)', fontsize=13)
    ax.set_title('Transfer Comparison: Causal vs Self-Supervised Objectives\n'
                 'Trained on mixed 1-20N, evaluated at fixed force levels',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='lower right')
    ax.set_ylim([-0.5, 1.0])
    ax.set_xlim([3, 53])
    ax.grid(True, alpha=0.2)

    # 标注关键数值
    for mname in models:
        for f in [10.0, 30.0]:
            r2 = all_results[mname][f]
            offset_y = 0.03 if mname == 'BootStream (Ours)' else -0.06
            ax.annotate(f'{r2:.3f}', (f, r2), textcoords="offset points",
                        xytext=(0, 12 if mname == 'BootStream (Ours)' else -15),
                        fontsize=8, ha='center', color=colors[mname], fontweight='bold')

    plt.tight_layout()
    plt.savefig('transfer_comparison.png', dpi=150, bbox_inches='tight')
    print(f"\n图片已保存：transfer_comparison.png")

    # 关键分析
    print(f"\n{'=' * 65}")
    print(f"  分析")
    print(f"{'=' * 65}")
    our_30 = all_results['BootStream (Ours)'].get(30.0, 0)
    cpc_30 = all_results['CPC'].get(30.0, 0)
    our_10 = all_results['BootStream (Ours)'].get(10.0, 0)
    cpc_10 = all_results['CPC'].get(10.0, 0)
    print(f"  域内 10N:  BootStream={our_10:.3f}  CPC={cpc_10:.3f}")
    print(f"  域外 30N:  BootStream={our_30:.3f}  CPC={cpc_30:.3f}")
    if our_30 > 0.3 and cpc_30 < 0.1:
        print(f"  → 因果训练目标产生可迁移表征，自监督目标不行")
        print(f"  → CPC的域内表现来自统计规律，不是因果理解")
    elif our_30 > cpc_30:
        print(f"  → BootStream迁移更好，但CPC也有一定迁移能力")
    print(f"{'=' * 65}")
