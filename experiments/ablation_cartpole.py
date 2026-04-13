"""
CartPole 架构消融实验
=====================
复用 dmcontrol_dualstream_v5.py 的环境和数据格式。
三个模型，同一批数据，SupCon损失。

1. DualStream：独立状态MLP + 独立因果Transformer + 正交+VICReg
2. SingleStream：共享Transformer，SupCon梯度直接传回backbone
3. MultiHead+GradStop：共享Transformer，SupCon头detach

评估：因果子空间的质量分类准确率（4类，随机基线25%）
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from dm_control import suite
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, silhouette_score
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(42)
np.random.seed(42)

MASS_MULTIPLIERS = [0.1, 1.0, 5.0, 20.0]
N_MASS = len(MASS_MULTIPLIERS)
K_STEPS = 10


# ============================================================
# 1. 数据收集（和v5完全一致）
# ============================================================

def get_flat_obs(time_step):
    return np.concatenate([v.flatten() for v in time_step.observation.values()])

def collect_data(num_samples=15000, k_steps=K_STEPS):
    print(f"收集数据（cartpole-swingup，{num_samples}条，{k_steps}步×4种质量）")
    env = suite.load(domain_name='cartpole', task_name='swingup')
    action_spec = env.action_spec()
    original_mass = env.physics.model.body_mass[1].copy()
    print(f"原始质量：{original_mass:.4f}，质量倍率：{MASS_MULTIPLIERS}")

    dataset = []
    time_step = env.reset()

    for i in tqdm(range(num_samples), desc="收集"):
        if time_step.last():
            time_step = env.reset()

        obs_t = get_flat_obs(time_step)
        state_snapshot = env.physics.get_state().copy()
        action_seq = np.array([
            np.random.uniform(action_spec.minimum, action_spec.maximum, action_spec.shape)
            for _ in range(k_steps)])

        traj_results = []
        for mult in MASS_MULTIPLIERS:
            env.physics.model.body_mass[1] = original_mass * mult
            env.physics.set_state(state_snapshot)
            env.physics.forward()
            traj = []
            ts = env.step(action_seq[0])
            for step in range(k_steps):
                traj.append(get_flat_obs(ts))
                if step < k_steps - 1:
                    ts = env.step(action_seq[step + 1])
            traj_results.append(traj)

        main_mass_idx = np.random.randint(0, N_MASS)
        env.physics.model.body_mass[1] = original_mass * MASS_MULTIPLIERS[main_mass_idx]
        env.physics.set_state(state_snapshot)
        env.physics.forward()
        time_step = env.step(action_seq[0])

        dataset.append((obs_t, action_seq, np.array(traj_results), main_mass_idx))

    env.physics.model.body_mass[1] = original_mass
    obs_dim = obs_t.shape[0]
    act_dim = action_spec.shape[0]
    print(f"完成：obs_dim={obs_dim}, act_dim={act_dim}")
    return dataset, obs_dim, act_dim


class CartPoleDataset(Dataset):
    def __init__(self, data):
        self.data = data
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        obs_t, action_seq, traj_results, mass_idx = self.data[idx]
        return (torch.FloatTensor(obs_t), torch.FloatTensor(action_seq),
                torch.FloatTensor(traj_results), torch.tensor(mass_idx, dtype=torch.long))


# ============================================================
# 2. 共享组件
# ============================================================

class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hid=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid), nn.LayerNorm(hid), nn.GELU(),
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU(),
            nn.Linear(hid, out_dim))
    def forward(self, x): return self.net(x)


class CausalTF(nn.Module):
    """因果Transformer编码器"""
    def __init__(self, obs_dim, act_dim, d_out=64):
        super().__init__()
        dm = 64
        self.proj = nn.Linear(obs_dim + act_dim, dm)
        self.pos = nn.Parameter(torch.randn(1, K_STEPS, dm) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            dm, 4, dm*4, 0.1, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(enc_layer, 2)
        self.out = nn.Sequential(nn.Linear(dm, d_out), nn.LayerNorm(d_out))

    def forward(self, traj, acts):
        diff = torch.zeros_like(traj)
        diff[:, 1:] = traj[:, 1:] - traj[:, :-1]
        x = self.proj(torch.cat([diff, acts], dim=-1)) + self.pos
        return self.out(self.tf(x).mean(1))


def supcon_loss(z_all, temperature=0.07):
    """SupCon Loss: z_all = (B, N_MASS, D)"""
    B, N, D = z_all.shape
    z_flat = F.normalize(z_all.reshape(B*N, D), dim=-1)
    labels = torch.arange(N, device=z_all.device).unsqueeze(0).expand(B, N).reshape(B*N)
    sim = torch.mm(z_flat, z_flat.T) / temperature
    mask_self = torch.eye(B*N, device=z_all.device).bool()
    sim = sim.masked_fill(mask_self, -1e9)
    mask_pos = (labels.unsqueeze(1) == labels.unsqueeze(0)) & ~mask_self
    exp_sim = torch.exp(sim)
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-9)
    n_pos = mask_pos.float().sum(dim=1)
    has_pos = n_pos > 0
    loss_per = -(log_prob * mask_pos).sum(dim=1) / (n_pos + 1e-9)
    return loss_per[has_pos].mean()


def variance_loss(z):
    return F.relu(1.0 - torch.sqrt(z.var(dim=0) + 1e-4)).mean()


# ============================================================
# 3. 三个模型
# ============================================================

# --- A: DualStream ---
class DualStreamModel(nn.Module):
    def __init__(self, obs_dim, act_dim, d=64):
        super().__init__()
        self.state_enc = MLP(obs_dim, d)
        self.state_pred = MLP(d, d)
        self.causal_enc = CausalTF(obs_dim, act_dim, d)
        self.target_enc = MLP(obs_dim, d)
        for p in self.target_enc.parameters(): p.requires_grad = False
    def update_ema(self, tau=0.99):
        with torch.no_grad():
            for p, tp in zip(self.state_enc.parameters(),
                             self.target_enc.parameters()):
                tp.data.mul_(tau).add_((1-tau)*p.data)


# --- B: SingleStream ---
class SingleStreamModel(nn.Module):
    def __init__(self, obs_dim, act_dim, d=64):
        super().__init__()
        self.backbone = CausalTF(obs_dim, act_dim, d)
        self.state_head = MLP(d, d)
        self.target_enc = MLP(obs_dim, d)
        for p in self.target_enc.parameters(): p.requires_grad = False
    def update_ema(self, tau=0.99):
        pass  # target_enc独立


# --- C: MultiHead+GradStop ---
class MultiHeadModel(nn.Module):
    def __init__(self, obs_dim, act_dim, d=64):
        super().__init__()
        self.backbone = CausalTF(obs_dim, act_dim, d)
        self.state_head = MLP(d, d)
        self.target_enc = MLP(obs_dim, d)
        for p in self.target_enc.parameters(): p.requires_grad = False
    def update_ema(self, tau=0.99):
        pass


# ============================================================
# 4. 训练函数
# ============================================================

def train_dualstream(model, dataloader, epochs, device):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(dataloader))
    model.to(device)

    for epoch in range(epochs):
        model.train()
        total_loss = 0; n = 0
        for obs_t, action_seq, traj_results, _ in dataloader:
            obs_t = obs_t.to(device)
            action_seq = action_seq.to(device)
            traj_results = traj_results.to(device)

            # 状态流
            zs = model.state_enc(obs_t)
            zp = F.normalize(model.state_pred(zs), dim=-1)
            with torch.no_grad():
                zt = F.normalize(torch.stack([
                    model.target_enc(traj_results[:, m, 0, :])
                    for m in range(N_MASS)], dim=1).mean(dim=1), dim=-1)
            ls = F.mse_loss(zp, zt)

            # 因果流：SupCon
            z_causal = torch.stack([
                model.causal_enc(traj_results[:, m, :, :], action_seq)
                for m in range(N_MASS)], dim=1)
            lc = supcon_loss(z_causal)

            lv = variance_loss(z_causal.reshape(-1, z_causal.shape[-1]))
            lo = F.cosine_similarity(
                F.normalize(zs, dim=-1),
                F.normalize(z_causal[:, 0], dim=-1), dim=-1).abs().mean()

            loss = ls + 0.1*lc + 0.1*lo + 0.1*lv
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); model.update_ema()
            total_loss += loss.item(); n += 1

        if epoch % 10 == 0 or epoch == epochs-1:
            print(f"  DualStream   epoch {epoch:3d} | loss={total_loss/n:.4f}")


def train_singlestream(model, dataloader, epochs, device):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(dataloader))
    model.to(device)

    for epoch in range(epochs):
        model.train()
        total_loss = 0; n = 0
        for obs_t, action_seq, traj_results, _ in dataloader:
            obs_t = obs_t.to(device)
            action_seq = action_seq.to(device)
            traj_results = traj_results.to(device)

            # 所有通过同一个backbone
            z_all = torch.stack([
                model.backbone(traj_results[:, m, :, :], action_seq)
                for m in range(N_MASS)], dim=1)  # (B, N_MASS, d)

            # 状态头
            zp = F.normalize(model.state_head(z_all[:, 0]), dim=-1)
            with torch.no_grad():
                zt = F.normalize(model.target_enc(traj_results[:, 0, 0, :]), dim=-1)
            ls = F.mse_loss(zp, zt)

            # SupCon：梯度直接传回backbone（无隔离）
            lc = supcon_loss(z_all)

            loss = ls + 0.1*lc
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            total_loss += loss.item(); n += 1

        if epoch % 10 == 0 or epoch == epochs-1:
            print(f"  SingleStream epoch {epoch:3d} | loss={total_loss/n:.4f}")


def train_multihead(model, dataloader, epochs, device):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(dataloader))
    model.to(device)

    for epoch in range(epochs):
        model.train()
        total_loss = 0; n = 0
        for obs_t, action_seq, traj_results, _ in dataloader:
            obs_t = obs_t.to(device)
            action_seq = action_seq.to(device)
            traj_results = traj_results.to(device)

            z_all = torch.stack([
                model.backbone(traj_results[:, m, :, :], action_seq)
                for m in range(N_MASS)], dim=1)

            # 状态头：正常梯度
            zp = F.normalize(model.state_head(z_all[:, 0]), dim=-1)
            with torch.no_grad():
                zt = F.normalize(model.target_enc(traj_results[:, 0, 0, :]), dim=-1)
            ls = F.mse_loss(zp, zt)

            # SupCon：detach！梯度不传回backbone
            lc = supcon_loss(z_all.detach())

            loss = ls + 0.1*lc
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            total_loss += loss.item(); n += 1

        if epoch % 10 == 0 or epoch == epochs-1:
            print(f"  MultiHead+GS epoch {epoch:3d} | loss={total_loss/n:.4f}")


# ============================================================
# 5. 评估
# ============================================================

def to_numpy(t):
    return np.array(t.detach().cpu().float().tolist())

def evaluate_model(model, model_type, dataset, device, obs_dim, act_dim):
    model.eval()
    loader = DataLoader(dataset, batch_size=128, shuffle=False)
    Z_c_list, Y_mass_list = [], []

    with torch.no_grad():
        for obs_t, action_seq, traj_results, mass_idx in loader:
            action_seq = action_seq.to(device)
            traj_results = traj_results.to(device)

            if model_type == 'dualstream':
                z_per_mass = torch.stack([
                    model.causal_enc(traj_results[:, m, :, :], action_seq)
                    for m in range(N_MASS)], dim=1)
            else:  # singlestream or multihead
                z_per_mass = torch.stack([
                    model.backbone(traj_results[:, m, :, :], action_seq)
                    for m in range(N_MASS)], dim=1)

            B = obs_t.shape[0]
            z_c = z_per_mass.reshape(B * N_MASS, -1)
            Z_c_list.append(to_numpy(z_c))
            mass_labels = np.tile(np.arange(N_MASS), B)
            Y_mass_list.append(mass_labels)

    Z_c = np.concatenate(Z_c_list)
    Y_mass = np.concatenate(Y_mass_list)

    n = len(Z_c); n_test = int(n * 0.2)
    idx = np.random.permutation(n)
    tr, te = idx[n_test:], idx[:n_test]

    acc = accuracy_score(Y_mass[te],
        LogisticRegression(max_iter=2000).fit(Z_c[tr], Y_mass[tr]).predict(Z_c[te]))

    try:
        n_sil = min(3000, len(te))
        sil = silhouette_score(Z_c[te[:n_sil]], Y_mass[te[:n_sil]])
    except:
        sil = 0.0

    return acc, sil


# ============================================================
# 6. 主程序
# ============================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--epochs",  type=int, default=60)
    parser.add_argument("--device",  default=None)
    args = parser.parse_args()

    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备：{device}")
    print(f"CartPole架构消融（SupCon损失）")

    data, obs_dim, act_dim = collect_data(args.samples)
    dataset = CartPoleDataset(data)
    dataloader = DataLoader(dataset, batch_size=128, shuffle=True, num_workers=0)

    results = {}

    # A: DualStream
    print(f"\n{'='*55}")
    print(f"  训练 DualStream")
    print(f"{'='*55}")
    model_a = DualStreamModel(obs_dim, act_dim).to(device)
    train_dualstream(model_a, dataloader, args.epochs, device)
    acc_a, sil_a = evaluate_model(model_a, 'dualstream', dataset, device, obs_dim, act_dim)
    results['DualStream'] = {'acc': acc_a, 'sil': sil_a}
    print(f"  → 准确率={acc_a*100:.1f}%  Silhouette={sil_a:.3f}")

    # B: SingleStream
    print(f"\n{'='*55}")
    print(f"  训练 SingleStream")
    print(f"{'='*55}")
    model_b = SingleStreamModel(obs_dim, act_dim).to(device)
    train_singlestream(model_b, dataloader, args.epochs, device)
    acc_b, sil_b = evaluate_model(model_b, 'singlestream', dataset, device, obs_dim, act_dim)
    results['SingleStream'] = {'acc': acc_b, 'sil': sil_b}
    print(f"  → 准确率={acc_b*100:.1f}%  Silhouette={sil_b:.3f}")

    # C: MultiHead+GradStop
    print(f"\n{'='*55}")
    print(f"  训练 MultiHead+GradStop")
    print(f"{'='*55}")
    model_c = MultiHeadModel(obs_dim, act_dim).to(device)
    train_multihead(model_c, dataloader, args.epochs, device)
    acc_c, sil_c = evaluate_model(model_c, 'multihead', dataset, device, obs_dim, act_dim)
    results['MultiHead+GradStop'] = {'acc': acc_c, 'sil': sil_c}
    print(f"  → 准确率={acc_c*100:.1f}%  Silhouette={sil_c:.3f}")

    # 汇总
    print(f"\n{'='*55}")
    print(f"  CartPole消融结果（4类，随机基线=25%）")
    print(f"{'='*55}")
    for name, r in results.items():
        print(f"  {name:25s} | 准确率={r['acc']*100:.1f}%  Silhouette={r['sil']:.3f}")
    print(f"{'='*55}")

    # 画图
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    names = list(results.keys())
    accs = [results[n]['acc']*100 for n in names]
    sils = [results[n]['sil'] for n in names]
    colors = ['blue', 'red', 'orange']

    axes[0].bar(names, accs, color=colors)
    axes[0].axhline(y=25, color='gray', linestyle='--', label='Random (25%)')
    axes[0].set_ylabel('Accuracy (%)'); axes[0].set_title('Mass Classification (4-class)')
    axes[0].legend(); axes[0].set_ylim([0, 105])

    axes[1].bar(names, sils, color=colors)
    axes[1].axhline(y=0.3, color='gray', linestyle='--', label='Meaningful (0.3)')
    axes[1].set_ylabel('Silhouette'); axes[1].set_title('Cluster Quality')
    axes[1].legend(); axes[1].set_ylim([-0.5, 1.0])

    plt.suptitle('CartPole Architecture Ablation (SupCon Loss)\n'
                 f'masses={MASS_MULTIPLIERS}', fontweight='bold')
    plt.tight_layout()
    plt.savefig('ablation_cartpole.png', dpi=150, bbox_inches='tight')
    print("图片已保存：ablation_cartpole.png")
