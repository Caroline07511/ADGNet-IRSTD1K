# ADGNet-IRSTD1K (`gate-fv12-scheme-c` 分支 — Fv1+Fv2 背景空间门控 + 方案 C 三维硬杂波词聚焦 CA)

本分支基于 `gate-fv12`（`bb6e817`，IRSTD-1K 720/80/201 Phase-1 对齐协议），串联两项极轻量互补模块：

1. **前置文本侧 — 方案 C（`HardClutterCrossAttn`，`+16,898` 参数）**：
   - 位于全部 4 级 `DualStreamFusion`（ADBI + AFA）入口前，激活原版闲置的目标句向量 $F_{\text{tar}}^{\text{eos}}$（升维至三维 `[B, 1, 512]` 作 `Q`）与背景词序列 $F_{\text{bg}}^{\text{word}}$（`[B, L_bg, 512]` 作 `K, V`）。
   - 在 `with` 后的真实杂波词上做 CLIP 锚定三维 Cross-Attention，自动聚焦最易触发虚警的硬杂波词，并以正交 Value 防误伤后零初始化残差注入 BS 分支全局向量 $F_{\text{bg}}^{\text{eos}}$。
2. **后置视觉侧 — Fv1+Fv2 背景空间门控（`BackgroundSpatialGate` on levels `[1, 2]`，`+34,434` 参数）**：
   - 位于 `dualFusion0`（`256×256, C=16`）与 `dualFusion1`（`128×128, C=32`）之后、解码器拼接之前，对浅层视觉跳连执行空间级背景杂波门控。

## 参数量对比

| 配置 | 模块增量 | 总可训练参数 | 相对 `main` 增幅 |
|---|---:|---:|---:|
| `main`（Baseline ADGNet） | — | `4,655,179`（`4.6552 M`） | — |
| `main + fv12`（`gate-fv12`） | `+34,434` | `4,689,613`（`4.6896 M`） | `+0.74%` |
| `main + 方案 C`（`scheme-c-hard-clutter-ca`） | `+16,898` | `4,672,077`（`4.6721 M`） | `+0.36%` |
| **`main + fv12 + 方案 C`（本分支）** | **`+51,332`** | **`4,706,511`（`4.7065 M`）** | **`+1.10%`** |

## 训练与测试（复用 `gate` 的 prepared 目录）

```bash
python experiments/run_irstd1k.py train \
  --prepared /home/yyt/adgnet_runs/irstd1k-prepared-720-80-201-gate \
  --clip /home/yyt/MM26-ADGNet/clip-vit-base-patch16 \
  --run-dir /home/yyt/adgnet_runs/irstd1k-350ep-gate-fv12-scheme-c-s42 \
  --gpu 0 --seed 42
```

```bash
python experiments/run_irstd1k.py test \
  --prepared /home/yyt/adgnet_runs/irstd1k-prepared-720-80-201-gate \
  --clip /home/yyt/MM26-ADGNet/clip-vit-base-patch16 \
  --run-dir /home/yyt/adgnet_runs/irstd1k-350ep-gate-fv12-scheme-c-s42-test \
  --gpu 0 --ckpt /path/to/best_mIoU_on_IRSTD-1K.pth.tar
```
