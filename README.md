# ADGNet-IRSTD1K (`gate-fv12-splgmamba-v2` 分支 — Fv1+Fv2 门控 + Scale-Aligned SPLGMamba-v2)

本分支基于 `main`（IRSTD-1K 720/80/201 Phase-1 baseline），同时集成了两项核心模块：

1. **Fv1+Fv2 双尺度背景空间门控（`BackgroundSpatialGate` on levels `[1, 2]`）**：
   - 在 `dualFusion0`（Fv1, `H×W`, `C=16`）和 `dualFusion1`（Fv2, `H/2×W/2`, `C=32`）之后分别应用基于干扰背景短语的 `BackgroundSpatialGate`，抑制浅层高频背景杂波。
2. **Scale-Aligned SPLGMamba-v2**：
   - `x0_0`（`256×256`, `C=16`）：直连 `conv0_0 → DualStreamFusion 0 → Gate[1]`，保护 1~3px 红外小目标；
   - `x1_0`（`128×128`, `C=32`）：`SDR' → Local Mamba' (w=16) → DualStreamFusion 1 → Gate[2]`；
   - `x2_0`（`64×64`, `C=64`）：`SDR' → Local Mamba' (w=8) → DualStreamFusion 2`；
   - `x3_0`（`32×32`, `C=128`）：`SDR' → Global Mamba' → DualStreamFusion 3`；
   - `x4_0`（`16×16`, `C=256`）：`conv4_0 → Global Mamba'`；
   - 解码器全 4 级集成零初始化 `GCSF'`（`GatedCrossScaleFusion`）；
   - 优化稳定性：`AdamW` 对 SSM/Norm/bias 设置 `weight_decay=0.0`，配合 `grad_clip=1.0` 和 10-epoch 线性 Warmup（`CosineAnnealingLRw10`）。

## 准备固定划分与背景短语

```bash
python experiments/prepare_irstd1k.py --source /home/yyt/MM26-ADGNet/datasets/IRSTD-1K --out /path/to/prepared-irstd1k
```

## 训练与测试

```bash
python experiments/run_irstd1k.py train --prepared /path/to/prepared-irstd1k --clip /home/yyt/MM26-ADGNet/clip-vit-base-patch16 --run-dir /path/to/irstd1k-gate-fv12-splgmamba-v2-train --gpu 0 --seed 42
python experiments/run_irstd1k.py test --prepared /path/to/prepared-irstd1k --clip /home/yyt/MM26-ADGNet/clip-vit-base-patch16 --run-dir /path/to/irstd1k-gate-fv12-splgmamba-v2-test --gpu 0 --ckpt /path/to/best_mIoU_on_IRSTD-1K.pth.tar
```
