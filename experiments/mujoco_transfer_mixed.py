"""
MuJoCo迁移：混合力范围训练
============================
每条轨迹随机选一个力范围（1-20N之间），动作存绝对力值。
训练时编码器见过各种力的大小，迁移时不需要外推。

这更接近婴儿：推东西有时轻推有时重推，力的多样性是自举的一部分。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import mujoco
import tempfile
import os
from tqdm import tqdm
from sklearn.metrics import r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)

OBS_DIM = 6; ACT_DIM = 2; K_STEPS = 10
MASS_RANGE = (0.5, 5.0); FRICTION_RANGE = (0.2, 1.5)
FORCE_RANGE = (1.0, 20.0)  # 训练时力范围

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
        """每条轨迹随机选力范围，动作存绝对力值"""
        buf = []
        for _ in tqdm(range(n), desc=f"混合F=[{force_range[0]}-{force_range[1]}]N"):
            m = np.random.uniform(*MASS_RANGE)
            f = np.random.uniform(*FRICTION_RANGE)
            if abs(m-self._cm)>1e-6 or abs(f-self._cf)>1e-6:
                self._load(m, f)
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[0] = np.random.uniform(-0.1, 0.1)
            self.data.qpos[1] = np.random.uniform(-0.1, 0.1)
            self.data.qpos[2] = 0.0
            mujoco.mj_forward(self.model, self.data)

            # 每条轨迹随机选一个力的大小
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
        """固定力范围收集（用于迁移评估）"""
        buf = []
        for _ in tqdm(range(n), desc=f"F={force}N"):
            m = np.random.uniform(*MASS_RANGE)
            f = np.random.uniform(*FRICTION_RANGE)
            if abs(m-self._cm)>1e-6 or abs(f-self._cf)>1e-6:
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


class BootStream(nn.Module):
    def __init__(self):
        super().__init__()
        dm = 64
        self.proj = nn.Linear(OBS_DIM + ACT_DIM, dm)
        self.pos = nn.Parameter(torch.randn(1, K_STEPS, dm)*0.02)
        el = nn.TransformerEncoderLayer(dm, 4, dm*4, 0.1, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(el, 2)
        self.out = nn.Sequential(nn.Linear(dm, 64), nn.LayerNorm(64))
        self.prop_head = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 2))

    def encode(self, traj, acts):
        diff = torch.zeros_like(traj)
        diff[:, 1:] = traj[:, 1:] - traj[:, :-1]
        x = self.proj(torch.cat([diff, acts], dim=-1)) + self.pos
        return self.out(self.tf(x).mean(1))

    def predict(self, traj, acts):
        z = self.encode(traj, acts)
        return self.prop_head(z), z


def train(model, buf, device, epochs=80, bs=48):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs*(len(buf)//bs+1), eta_min=1e-4)
    for epoch in range(epochs):
        model.train()
        np.random.shuffle(buf)
        tl = 0; n = 0
        for i in range(0, len(buf)-bs, bs):
            batch = buf[i:i+bs]
            traj = torch.FloatTensor(np.array([s[1] for s in batch])).to(device)
            acts = torch.FloatTensor(np.array([s[0] for s in batch])).to(device)
            true = torch.FloatTensor(np.array([
                [(s[2]-MASS_RANGE[0])/(MASS_RANGE[1]-MASS_RANGE[0]),
                 (s[3]-FRICTION_RANGE[0])/(FRICTION_RANGE[1]-FRICTION_RANGE[0])]
                for s in batch])).to(device)
            pred, _ = model.predict(traj, acts)
            loss = F.mse_loss(pred, true)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tl += loss.item(); n += 1
        if epoch % 20 == 0 or epoch == epochs-1:
            print(f"  epoch {epoch:3d} | loss={tl/n:.4f}")


def evaluate(model, buf, device):
    model.eval()
    traj = torch.FloatTensor(np.array([s[1] for s in buf])).to(device)
    acts = torch.FloatTensor(np.array([s[0] for s in buf])).to(device)
    true = np.array([[(s[2]-MASS_RANGE[0])/(MASS_RANGE[1]-MASS_RANGE[0]),
                      (s[3]-FRICTION_RANGE[0])/(FRICTION_RANGE[1]-FRICTION_RANGE[0])]
                     for s in buf])
    with torch.no_grad():
        pred, _ = model.predict(traj, acts)
        pred = pred.cpu().numpy()
    try:
        return r2_score(true[:,0], pred[:,0]), r2_score(true[:,1], pred[:,1])
    except:
        return 0.0, 0.0


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"设备：{device}")
    print(f"MuJoCo迁移：混合力范围训练 + 绝对力值输入")
    print(f"训练力范围：{FORCE_RANGE[0]}-{FORCE_RANGE[1]}N")
    print(f"{'='*60}\n")

    env = Env()

    # 训练：混合力范围
    print("收集混合力范围训练数据...")
    train_buf = env.collect_mixed(5000)
    print(f"\n训练BootStream...")
    model = BootStream().to(device)
    train(model, train_buf, device, epochs=80)

    # 训练环境评估（混合力）
    r2m, r2f = evaluate(model, train_buf, device)
    print(f"\n训练环境（混合1-20N）: R²_mass={r2m:.3f} R²_fric={r2f:.3f}")

    # 迁移：各个固定力范围
    print(f"\n{'='*60}")
    print(f"迁移测试（冻结编码器，固定力范围）")
    print(f"{'='*60}")

    results = {'混合1-20N\n(训练)': {'r2_mass': r2m, 'r2_fric': r2f}}

    for force in [0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 20.0, 30.0, 50.0]:
        test_buf = env.collect_fixed(2000, force)
        r2m_t, r2f_t = evaluate(model, test_buf, device)
        label = f"{force}N"
        in_range = FORCE_RANGE[0] <= force <= FORCE_RANGE[1]
        tag = "(域内)" if in_range else "(域外)"
        print(f"  F={force:5.1f}N {tag}: R²_mass={r2m_t:.3f} R²_fric={r2f_t:.3f}")
        results[f'{force}N'] = {'r2_mass': r2m_t, 'r2_fric': r2f_t, 'in_range': in_range}

    # 画图
    fig, ax = plt.subplots(1, 1, figsize=(14, 6))
    names = list(results.keys())
    r2s = [results[n]['r2_mass'] for n in names]
    colors = []
    for n in names:
        if '训练' in n:
            colors.append('blue')
        elif results[n].get('in_range', False):
            colors.append('green')
        else:
            colors.append('orange')

    bars = ax.bar(names, r2s, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    ax.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
    ax.set_ylabel('R² (Mass)', fontsize=12)
    ax.set_title('MuJoCo Transfer: Mixed Force Training (1-20N)\n'
                 'Blue=train, Green=in-range transfer, Orange=out-of-range transfer',
                 fontsize=13, fontweight='bold')
    ax.set_ylim([-0.5, 1.05])
    ax.tick_params(axis='x', rotation=30)

    # 标注数值
    for bar, val in zip(bars, r2s):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{val:.2f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig('mujoco_transfer_mixed.png', dpi=150, bbox_inches='tight')
    print(f"\n图片已保存：mujoco_transfer_mixed.png")

    print(f"\n{'='*60}")
    print(f"汇总")
    print(f"{'='*60}")
    for n in names:
        r = results[n]
        marker = "✓" if r['r2_mass'] > 0.3 else "△" if r['r2_mass'] > 0 else "✗"
        print(f"  {marker} {n:15s} | R²_mass={r['r2_mass']:.3f}  R²_fric={r['r2_fric']:.3f}")
