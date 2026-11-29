# ADGNet-IRSTD1K (`splgmamba` 分支 — Exp 2.3: Baseline + 纯 SPLGMamba，无 Fv1)

本分支基于 `main`（IRSTD-1K 720/80/201 Phase 1 Baseline），在完全相同的确定性与防过拟合训练协议下加入 **独立 SPLGMamba（SDR + Local/Global Mamba + GatedCrossScaleFusion，关闭 Fv1 背景文字门控）**，用于验证 SPLGMamba 单模块在 IRSTD-1K 上的真实增益（Go/No-Go 诊断实验）。

## 准备固定划分

与 `main` 分支完全一致（无需 clutter captions）：

```bash
python experiments/prepare_irstd1k.py --source /home/yyt/MM26-ADGNet/datasets/IRSTD-1K --out /path/to/prepared-irstd1k
```

## 训练与测试

```bash
python experiments/run_irstd1k.py train --prepared /path/to/prepared-irstd1k --clip /home/yyt/MM26-ADGNet/clip-vit-base-patch16 --run-dir /path/to/irstd1k-splgmamba-train --gpu 0 --seed 42
python experiments/run_irstd1k.py test --prepared /path/to/prepared-irstd1k --clip /home/yyt/MM26-ADGNet/clip-vit-base-patch16 --run-dir /path/to/irstd1k-splgmamba-test --gpu 0 --ckpt /path/to/best_mIoU_on_IRSTD-1K.pth.tar
```