"""
CPC动作输入消融：绝对力值 vs 归一化动作
=========================================
同一个CPC模型、同一批数据，只换动作输入格式：
- CPC（绝对力值）：动作输入是真实牛顿值（和前面实验一致）
- CPC（归一化[-1,1]）：动作输入归一化到[-1,1]，丢失力的大小信息

如果CPC归一化后迁移崩溃，说明：
1. CPC的迁移能力来自绝对力值输入，不是CPC本身的能力
2. 绝对力值是因果迁移的必要条件，不管训练目标是什么
3. BootStream + 绝对力值 > CPC + 绝对力值 > CPC + 归一化

同时加入BootStream归一化作为对照，复现之前的发现。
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
        """返回 (abs_acts, norm_acts, traj, mass, friction, force_mag)"""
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
            # 保存绝对力值、归一化动作、轨迹、质量、摩擦、力大小
            buf.append((abs_acts, norm_acts, np.array(traj), m, f, force_mag))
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
            buf.append((abs_acts, norm_acts, np.array(traj), m, f, force))
        return buf


# ============================================================
# 模型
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

    def forward(self, x):
        x = self.proj(x) + self.pos
        return self.out(self.tf(x).mean(1))


def make_diff_input(traj, acts):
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
        x = make_diff_input(traj, acts)
        z = self.backbone(x)
        return self.prop_head(z), z

    def encode(self, traj, acts):
        return self.backbone(make_diff_input(traj, acts))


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
        x = make_diff_input(traj, acts)
        ctx = self.backbone(x)
        step_z = self.step_encoder(x)
        return ctx, step_z

    def encode(self, traj, acts):
        return self.backbone(make_diff_input(traj, acts))


# ============================================================
# 损失函数
# ============================================================

def cpc_loss(ctx, step_z, predictors, pred_steps):
    B, K, D = step_z.shape
    loss = 0.0; count = 0; start = K - pred_steps
    for i in range(pred_steps):
        target_step = start + i
        if target_step >= K: continue
        pred = predictors[i](ctx)
        target = step_z[:, target_step]
        logits = torch.mm(F.normalize(pred, dim=-1),
                          F.normalize(target, dim=-1).T) / 0.07
        loss += F.cross_entropy(logits, torch.arange(B, device=ctx.device))
        count += 1
    return loss / max(count, 1)


# ============================================================
# 训练函数
# ============================================================

def get_batch_tensors(batch, use_abs_force):
    """根据use_abs_force决定用绝对力值还是归一化动作"""
    traj = np.array([s[2] for s in batch])
    if use_abs_force:
        acts = np.array([s[0] for s in batch])  # abs_acts
    else:
        acts = np.array([s[1] for s in batch])  # norm_acts [-1,1]
    mass = np.array([[(s[3] - MASS_RANGE[0]) / (MASS_RANGE[1] - MASS_RANGE[0]),
                      (s[4] - FRICTION_RANGE[0]) / (FRICTION_RANGE[1] - FRICTION_RANGE[0])]
                     for s in batch])
    return (torch.FloatTensor(traj), torch.FloatTensor(acts),
            torch.FloatTensor(mass))


def train_bootstream(model, buf, device, use_abs_force, epochs=80, bs=48):
    label = "绝对力值" if use_abs_force else "归一化"
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, epochs * (len(buf) // bs + 1), eta_min=1e-5)
    for epoch in range(epochs):
        model.train(); np.random.shuffle(buf); tl = 0; n = 0
        for i in range(0, len(buf) - bs, bs):
            batch = buf[i:i + bs]
            traj, acts, true = get_batch_tensors(batch, use_abs_force)
            traj, acts, true = traj.to(device), acts.to(device), true.to(device)
            pred, _ = model(traj, acts)
            loss = F.mse_loss(pred, true)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); tl += loss.item(); n += 1
        if epoch % 20 == 0 or epoch == epochs - 1:
            print(f"  [SS-{label}] epoch {epoch:3d} | loss={tl/n:.4f}")


def train_cpc(model, buf, device, use_abs_force, epochs=80, bs=48):
    label = "绝对力值" if use_abs_force else "归一化"
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, epochs * (len(buf) // bs + 1), eta_min=1e-5)
    for epoch in range(epochs):
        model.train(); np.random.shuffle(buf); tl = 0; n = 0
        for i in range(0, len(buf) - bs, bs):
            batch = buf[i:i + bs]
            traj, acts, _ = get_batch_tensors(batch, use_abs_force)
            traj, acts = traj.to(device), acts.to(device)
            ctx, step_z = model(traj, acts)
            loss = cpc_loss(ctx, step_z, model.predictors, model.pred_steps)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); tl += loss.item(); n += 1
        if epoch % 20 == 0 or epoch == epochs - 1:
            print(f"  [CPC-{label}] epoch {epoch:3d} | loss={tl/n:.4f}")


# ============================================================
# 评估
# ============================================================

def linear_probe(model, train_buf, test_buf, device, use_abs_force):
    model.eval()
    def extract(buf):
        all_z, all_mass = [], []
        for i in range(0, len(buf), 256):
            batch = buf[i:i + 256]
            traj, acts, _ = get_batch_tensors(batch, use_abs_force)
            traj, acts = traj.to(device), acts.to(device)
            with torch.no_grad():
                z = model.encode(traj, acts)
            all_z.append(z.cpu().numpy())
            all_mass.extend([s[3] for s in batch])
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
    parser.add_argument("--n_test", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备：{device}")
    print(f"CPC动作输入消融：绝对力值 vs 归一化")
    print(f"{'=' * 65}\n")

    env = Env()

    print("收集训练数据...")
    train_buf = env.collect_mixed(args.n_train)

    test_forces = [5.0, 10.0, 15.0, 20.0, 30.0, 50.0]
    print("收集测试数据...")
    test_bufs = {}
    for force in test_forces:
        test_bufs[force] = env.collect_fixed(args.n_test, force)

    # 四个模型：2(方法) × 2(动作格式)
    configs = [
        ("BootStream (abs)", BootStream, train_bootstream, True),
        ("BootStream (norm)", BootStream, train_bootstream, False),
        ("CPC (abs)", CPCModel, train_cpc, True),
        ("CPC (norm)", CPCModel, train_cpc, False),
    ]

    all_results = {}

    for name, ModelClass, train_fn, use_abs in configs:
        print(f"\n{'=' * 65}")
        print(f"  训练 {name}")
        print(f"{'=' * 65}")
        model = ModelClass().to(device)
        train_fn(model, train_buf, device, use_abs, args.epochs)

        all_results[name] = {}
        for force in test_forces:
            r2 = linear_probe(model, train_buf, test_bufs[force], device, use_abs)
            in_range = FORCE_RANGE[0] <= force <= FORCE_RANGE[1]
            tag = "域内" if in_range else "域外"
            all_results[name][force] = r2
            print(f"  {name:25s} | F={force:5.1f}N ({tag}) | R²_mass={r2:.3f}")

    # ============================================================
    # 汇总
    # ============================================================
    print(f"\n{'=' * 65}")
    print(f"  汇总表格")
    print(f"{'=' * 65}")
    header = f"  {'方法':25s}"
    for f in test_forces:
        tag = "★" if f > FORCE_RANGE[1] else " "
        header += f" | {f:4.0f}N{tag}"
    print(header)
    print(f"  {'-' * 25}" + ("-+-" + "-" * 6) * len(test_forces))
    for name in all_results:
        row = f"  {name:25s}"
        for f in test_forces:
            row += f" | {all_results[name][f]:5.3f} "
        print(row)
    print(f"  ★ = 域外")

    # ============================================================
    # 画图
    # ============================================================
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    colors = {
        "BootStream (abs)": '#2196F3',
        "BootStream (norm)": '#90CAF9',
        "CPC (abs)": '#FF9800',
        "CPC (norm)": '#FFCC80',
    }
    markers = {
        "BootStream (abs)": 'o',
        "BootStream (norm)": 'o',
        "CPC (abs)": 's',
        "CPC (norm)": 's',
    }
    linestyles = {
        "BootStream (abs)": '-',
        "BootStream (norm)": '--',
        "CPC (abs)": '-',
        "CPC (norm)": '--',
    }

    # 左图：全部四条线
    ax = axes[0]
    for name in all_results:
        r2s = [all_results[name][f] for f in test_forces]
        ax.plot(test_forces, r2s, color=colors[name], marker=markers[name],
                linestyle=linestyles[name], linewidth=2.5, markersize=7,
                label=name, alpha=0.9)
    ax.axvspan(FORCE_RANGE[1], max(test_forces) + 2, alpha=0.08, color='red')
    ax.axvline(x=FORCE_RANGE[1], color='red', linestyle='--', alpha=0.4)
    ax.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
    ax.set_xlabel('Force Magnitude (N)', fontsize=12)
    ax.set_ylabel('R² (Mass)', fontsize=12)
    ax.set_title('Absolute Force vs Normalized Action\nAll Methods', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10, loc='lower right')
    ax.set_ylim([-0.5, 1.0])
    ax.set_xlim([3, 53])
    ax.grid(True, alpha=0.2)

    # 右图：30N域外对比柱状图
    ax2 = axes[1]
    names_bar = list(all_results.keys())
    r2_30 = [all_results[n].get(30.0, 0) for n in names_bar]
    bar_colors = [colors[n] for n in names_bar]
    bars = ax2.bar(names_bar, r2_30, color=bar_colors, alpha=0.85,
                   edgecolor='black', linewidth=0.5)
    ax2.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
    ax2.set_ylabel('R² (Mass)', fontsize=12)
    ax2.set_title('Out-of-Distribution Transfer (30N)\nAbsolute Force is the Key',
                  fontsize=13, fontweight='bold')
    ax2.set_ylim([-0.5, 1.0])
    ax2.tick_params(axis='x', rotation=15)
    for bar, val in zip(bars, r2_30):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                 f'{val:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.suptitle('Action Input Ablation: Why Absolute Force Values Matter',
                 fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig('action_ablation.png', dpi=150, bbox_inches='tight')
    print(f"\n图片已保存：action_ablation.png")

    # 分析
    print(f"\n{'=' * 65}")
    print(f"  分析")
    print(f"{'=' * 65}")
    ss_abs_30 = all_results["BootStream (abs)"].get(30.0, 0)
    ss_norm_30 = all_results["BootStream (norm)"].get(30.0, 0)
    cpc_abs_30 = all_results["CPC (abs)"].get(30.0, 0)
    cpc_norm_30 = all_results["CPC (norm)"].get(30.0, 0)
    print(f"  域外30N:")
    print(f"    BootStream + 绝对力值: R²={ss_abs_30:.3f}")
    print(f"    BootStream + 归一化:   R²={ss_norm_30:.3f}")
    print(f"    CPC + 绝对力值:          R²={cpc_abs_30:.3f}")
    print(f"    CPC + 归一化:            R²={cpc_norm_30:.3f}")
    print()
    if cpc_abs_30 > 0.3 and cpc_norm_30 < 0.1:
        print(f"  结论：CPC的迁移能力完全来自绝对力值输入")
        print(f"  → 绝对力值是因果迁移的必要条件，不管训练目标是什么")
        print(f"  → CPC + 绝对力值 ≈ 间接获得了部分因果信息")
    if ss_abs_30 > cpc_abs_30:
        print(f"  → 即使都用绝对力值，因果损失仍然优于预测损失")
        print(f"  → 最优组合 = 因果训练目标 + 绝对力值输入")
    print(f"{'=' * 65}")
