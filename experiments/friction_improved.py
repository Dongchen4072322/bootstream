"""
摩擦力改进实验：脉冲推力 + 自由减速
=====================================
问题：之前的实验中摩擦力R²<0.1，因为10步内持续施力，
      物体一直在加速，摩擦力的减速效果被掩盖了。

改进：
- 前3步施力（脉冲），后12步无力（自由减速）
- 总共15步，给物体足够的时间减速/停止
- 高摩擦物体快速减速，低摩擦物体滑得远
- 同时加大摩擦系数差异范围（0.1 ~ 2.0）

预期：摩擦力信号在减速阶段清晰可辨，R²应显著提升。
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

torch.manual_seed(42)
np.random.seed(42)

# ============================================================
# 参数
# ============================================================

OBS_DIM = 6; ACT_DIM = 2
K_PUSH = 3          # 施力步数
K_COAST = 12        # 自由减速步数
K_STEPS = K_PUSH + K_COAST  # 总步数 = 15

MASS_RANGE = (0.5, 5.0)
FRICTION_RANGE = (0.1, 2.0)   # 扩大摩擦范围
FORCE_RANGE = (5.0, 20.0)     # 需要足够的初始推力

MJCF_TEMPLATE = """
<mujoco model="friction_test">
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <default><geom condim="4" solimp="0.9 0.95 0.001" solref="0.02 1"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" rgba="0.8 0.8 0.8 1"
          friction="{surface_friction} 0.005 0.0001"/>
    <body name="box" pos="0 0 0.05">
      <joint name="box_x" type="slide" axis="1 0 0" damping="0.01"/>
      <joint name="box_y" type="slide" axis="0 1 0" damping="0.01"/>
      <joint name="box_z" type="slide" axis="0 0 1" limited="true" range="-0.01 0.1" damping="2.0"/>
      <geom name="box_geom" type="box" size="0.04 0.04 0.04"
            mass="{mass}" rgba="0.9 0.3 0.2 1"
            friction="{box_friction} 0.005 0.0001"/>
    </body>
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
        # 地面和物体用相同摩擦系数
        xml = MJCF_TEMPLATE.format(mass=m, surface_friction=f, box_friction=f)
        p = os.path.join(self.tmpdir, 'env.xml')
        with open(p, 'w') as fp: fp.write(xml)
        self.model = mujoco.MjModel.from_xml_path(p)
        self.data = mujoco.MjData(self.model)
        self._cm = m; self._cf = f

    def collect(self, n, force_range=FORCE_RANGE):
        """脉冲推力 + 自由减速"""
        buf = []
        for _ in tqdm(range(n), desc=f"脉冲推力+自由减速"):
            m = np.random.uniform(*MASS_RANGE)
            f = np.random.uniform(*FRICTION_RANGE)
            if abs(m - self._cm) > 1e-6 or abs(f - self._cf) > 1e-6:
                self._load(m, f)

            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[0] = 0.0
            self.data.qpos[1] = 0.0
            self.data.qpos[2] = 0.0
            mujoco.mj_forward(self.model, self.data)

            force_mag = np.random.uniform(*force_range)

            # 生成动作：前K_PUSH步有力，后K_COAST步无力
            all_acts = np.zeros((K_STEPS, ACT_DIM), dtype=np.float32)
            push_dirs = np.random.uniform(-1, 1, (K_PUSH, ACT_DIM)).astype(np.float32)
            push_dirs = push_dirs / (np.linalg.norm(push_dirs, axis=1, keepdims=True) + 1e-8)
            all_acts[:K_PUSH] = push_dirs * force_mag

            traj = []
            for t in range(K_STEPS):
                self.data.ctrl[0] = all_acts[t, 0]
                self.data.ctrl[1] = all_acts[t, 1]
                for _ in range(10):
                    mujoco.mj_step(self.model, self.data)
                obs = np.array([
                    self.data.qpos[0], self.data.qpos[1], self.data.qpos[2],
                    self.data.qvel[0], self.data.qvel[1], self.data.qvel[2]
                ], dtype=np.float32)
                traj.append(obs)

            buf.append((all_acts, np.array(traj), m, f))
        return buf


# ============================================================
# 模型（和之前一致，只改K_STEPS）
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


class BootStream(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = TransformerBackbone(OBS_DIM + ACT_DIM)
        self.prop_head = nn.Sequential(
            nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 2))

    def forward(self, traj, acts):
        diff = torch.zeros_like(traj)
        diff[:, 1:] = traj[:, 1:] - traj[:, :-1]
        x = torch.cat([diff, acts], dim=-1)
        z = self.backbone(x)
        return self.prop_head(z), z

    def encode(self, traj, acts):
        diff = torch.zeros_like(traj)
        diff[:, 1:] = traj[:, 1:] - traj[:, :-1]
        x = torch.cat([diff, acts], dim=-1)
        return self.backbone(x)


# ============================================================
# 训练
# ============================================================

def train(model, buf, device, epochs=100, bs=48):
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
            print(f"  epoch {epoch:3d} | loss={tl / n:.4f}")


# ============================================================
# 评估
# ============================================================

def evaluate(model, buf, device):
    model.eval()
    all_z, all_mass, all_fric = [], [], []
    for i in range(0, len(buf), 256):
        batch = buf[i:i + 256]
        traj = torch.FloatTensor(np.array([s[1] for s in batch])).to(device)
        acts = torch.FloatTensor(np.array([s[0] for s in batch])).to(device)
        with torch.no_grad():
            z = model.encode(traj, acts)
        all_z.append(z.cpu().numpy())
        all_mass.extend([s[2] for s in batch])
        all_fric.extend([s[3] for s in batch])

    Z = np.concatenate(all_z)
    mass = np.array(all_mass)
    fric = np.array(all_fric)

    m_n = (mass - MASS_RANGE[0]) / (MASS_RANGE[1] - MASS_RANGE[0])
    f_n = (fric - FRICTION_RANGE[0]) / (FRICTION_RANGE[1] - FRICTION_RANGE[0])

    # 80/20 split
    n = len(Z); n_test = int(n * 0.2)
    idx = np.random.permutation(n)
    tr, te = idx[n_test:], idx[:n_test]

    reg_m = Ridge(alpha=1.0).fit(Z[tr], m_n[tr])
    reg_f = Ridge(alpha=1.0).fit(Z[tr], f_n[tr])

    r2_mass = r2_score(m_n[te], reg_m.predict(Z[te]))
    r2_fric = r2_score(f_n[te], reg_f.predict(Z[te]))

    return r2_mass, r2_fric


# ============================================================
# 诊断：可视化物理信号
# ============================================================

def visualize_physics(buf, n_show=6):
    """画几条轨迹的速度曲线，直观看摩擦力效果"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    # 按摩擦力排序，选几条有代表性的
    sorted_buf = sorted(buf[:200], key=lambda s: s[3])
    indices = np.linspace(0, len(sorted_buf) - 1, n_show, dtype=int)

    for idx, ax_idx in enumerate(range(n_show)):
        s = sorted_buf[indices[idx]]
        traj = s[1]  # (K_STEPS, 6)
        m, f = s[2], s[3]
        # 计算水平速度magnitude
        speed = np.sqrt(traj[:, 3]**2 + traj[:, 4]**2)
        ax = axes[ax_idx]
        ax.plot(speed, 'b-o', markersize=4, linewidth=1.5)
        ax.axvline(x=K_PUSH - 0.5, color='red', linestyle='--', alpha=0.5,
                   label='Force stops')
        ax.set_title(f'mass={m:.2f}, fric={f:.2f}', fontsize=10)
        ax.set_xlabel('Step')
        ax.set_ylabel('Speed (m/s)')
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2)

    plt.suptitle('Velocity Profiles: Pulse Force + Free Deceleration\n'
                 'Higher friction → faster deceleration after force stops',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('friction_physics_check.png', dpi=150, bbox_inches='tight')
    print("物理信号诊断图已保存：friction_physics_check.png")


# ============================================================
# 主实验
# ============================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_train", type=int, default=5000)
    parser.add_argument("--n_test", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", default=None)
    parser.add_argument("--skip_diag", action='store_true',
                        help="跳过物理诊断图")
    args = parser.parse_args()

    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备：{device}")
    print(f"摩擦力改进实验：脉冲推力 + 自由减速")
    print(f"施力步数={K_PUSH}  自由减速步数={K_COAST}  总步数={K_STEPS}")
    print(f"摩擦范围={FRICTION_RANGE}  力范围={FORCE_RANGE}")
    print(f"{'=' * 60}\n")

    env = Env()

    # 收集数据
    print("收集训练数据...")
    train_buf = env.collect(args.n_train)

    # 先验证物理信号（教训#1：先验证物理再跑学习）
    if not args.skip_diag:
        print("\n验证物理信号...")
        visualize_physics(train_buf)

        # 快速统计：减速阶段的速度变化与摩擦的相关性
        frictions = [s[3] for s in train_buf[:500]]
        # 减速率 = (推力结束时的速度 - 最终速度) / 推力结束时的速度
        decel_rates = []
        for s in train_buf[:500]:
            traj = s[1]
            speed_after_push = np.sqrt(traj[K_PUSH - 1, 3]**2 + traj[K_PUSH - 1, 4]**2)
            speed_final = np.sqrt(traj[-1, 3]**2 + traj[-1, 4]**2)
            if speed_after_push > 0.01:
                decel_rates.append((speed_after_push - speed_final) / speed_after_push)
            else:
                decel_rates.append(0.0)
        corr = np.corrcoef(frictions, decel_rates)[0, 1]
        print(f"  摩擦力 vs 减速率 相关系数: {corr:.3f}")
        if abs(corr) > 0.3:
            print(f"  → 物理信号有效，减速率和摩擦力显著相关")
        else:
            print(f"  → 警告：物理信号可能不够强，考虑调整参数")

    # 训练
    print(f"\n训练BootStream...")
    model = BootStream().to(device)
    train(model, train_buf, device, args.epochs)

    # 评估
    print(f"\n收集测试数据...")
    test_buf = env.collect(args.n_test)

    r2_mass, r2_fric = evaluate(model, test_buf, device)
    print(f"\n{'=' * 60}")
    print(f"  结果")
    print(f"{'=' * 60}")
    print(f"  R²_mass = {r2_mass:.3f}")
    print(f"  R²_fric = {r2_fric:.3f}")
    print(f"{'=' * 60}")

    if r2_fric > 0.3:
        print(f"  → 摩擦力信号显著改善！环境设计有效")
    elif r2_fric > 0.1:
        print(f"  → 摩擦力有一定信号，但还需改进")
    else:
        print(f"  → 摩擦力信号仍然不足，需要进一步调整环境")

    # 画结果对比图
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    methods = ['Mass\n(previous)', 'Friction\n(previous)', 'Mass\n(improved)', 'Friction\n(improved)']
    values = [0.53, 0.06, r2_mass, r2_fric]
    bar_colors = ['#90CAF9', '#FFCC80', '#2196F3', '#FF9800']
    bars = ax.bar(methods, values, color=bar_colors, alpha=0.85,
                  edgecolor='black', linewidth=0.5)
    ax.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
    ax.set_ylabel('R²', fontsize=12)
    ax.set_title('Friction Improvement: Pulse Force + Free Deceleration\n'
                 f'Friction range expanded to {FRICTION_RANGE}, '
                 f'{K_PUSH} push + {K_COAST} coast steps',
                 fontsize=12, fontweight='bold')
    ax.set_ylim([-0.2, 1.0])
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f'{val:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig('friction_improved.png', dpi=150, bbox_inches='tight')
    print(f"图片已保存：friction_improved.png")
