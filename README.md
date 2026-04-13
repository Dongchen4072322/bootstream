# BootStream: Bootstrapping Causal Physical Intuition through Random Interaction

**Paper**: [Bootstrapping Causal Physical Intuition through Random Interaction with Absolute Force Sensing](https://doi.org/10.5281/zenodo.19541011)  
**Author**: Chen Dong

## What is this?

BootStream is a minimal Transformer-based encoder (~120K parameters) that learns transferable causal representations of physical properties (mass, friction) from minutes of random interaction. It processes observation differences and absolute force values to build what we call the "bootstrapping layer" — the causal physical intuition that passive video-based world models (V-JEPA, C-JEPA) skip.

## Key Findings

1. **Self-supervised objectives don't learn causal properties.** CPC, SimCLR, and BYOL fail to encode mass (R² < 0.08) from the same data where BootStream achieves R² = 0.53.

2. **Absolute force values are necessary for transfer.** When actions are normalized to [-1, 1], out-of-distribution transfer collapses for ALL methods — including BootStream. This is the single most important factor for causal transfer.

3. **Interaction design determines what properties are extractable.** Continuous force → mass only. Pulse-coast protocol (push then release) → both mass (R² = 0.69) and friction (R² = 0.52).

## Experiments

| File | What it tests | Key result |
|------|--------------|------------|
| `experiments/mujoco_transfer_mixed.py` | Mixed-force training + cross-force transfer | 30N out-of-distribution: R² = 0.75 |
| `experiments/ablation_cartpole.py` | Architecture ablation (DualStream vs SingleStream vs GradStop) | Gradient flow matters, not architecture separation |
| `experiments/baseline_comparison.py` | BootStream vs CPC vs SimCLR vs BYOL | BootStream 0.53 vs best baseline 0.23 |
| `experiments/transfer_comparison.py` | Transfer curves across force ranges for all methods | BootStream and CPC both transfer with absolute force |
| `experiments/action_ablation.py` | Absolute force vs normalized action (2×2 design) | Absolute force is the key, not training objective |
| `experiments/friction_improved.py` | Pulse-coast protocol for multi-property extraction | Friction R² jumps from 0.06 to 0.52 |

## Quick Start

```bash
# Install dependencies
pip install torch numpy mujoco dm-control pymunk scikit-learn matplotlib tqdm

# Run the core transfer experiment (~2 hours on RTX 2080 Super)
cd experiments
python mujoco_transfer_mixed.py

# Run self-supervised baseline comparison (~2 hours)
python baseline_comparison.py --n_train 5000 --n_test 2000 --epochs 80

# Run the action input ablation — the most informative experiment (~3 hours)
python action_ablation.py --n_train 5000 --n_test 1000 --epochs 80

# Run friction improvement with pulse-coast protocol (~2 hours)
python friction_improved.py --n_train 5000 --n_test 2000 --epochs 100
```

## Requirements

- Python 3.11+
- PyTorch 2.3+
- MuJoCo (via `mujoco` package)
- dm-control (for CartPole experiments)
- scikit-learn, matplotlib, tqdm, numpy

Tested on Windows with RTX 2080 Super 8GB.

## Hardware

All experiments run on a single RTX 2080 Super (8GB). Total compute for all results in the paper: ~12 hours.

## Citation

```bibtex
@misc{dong2026bootstream,
  title={Bootstrapping Causal Physical Intuition through Random Interaction with Absolute Force Sensing},
  author={Dong, Chen},
  year={2026},
  publisher={Zenodo},
  doi={10.5281/zenodo.19541011},
  url={https://doi.org/10.5281/zenodo.19541011}
}
```

## License

MIT
