# ADGNet-IRSTD1K (`gate` 分支 — Exp 2.2: Baseline + Fv1 文字门控)

本分支基于 `main`（IRSTD-1K 720/80/201 Phase 1 Baseline），在完全相同的确定性与防过拟合训练协议下加入 **Fv1 背景短语空间门控（`BackgroundSpatialGate`）**，用于验证 Fv1 在 IRSTD-1K 复杂背景上的真实增益。

## 准备固定划分与 Fv1 杂波短语

```bash
python experiments/prepare_irstd1k.py --source /home/yyt/MM26-ADGNet/datasets/IRSTD-1K --out /path/to/prepared-irstd1k-gate
```

脚本会生成 720/80/201 划分并同步提取 `trainval_clutter.json` 和 `test_clutter.json`。

## 训练与测试

```bash
python experiments/run_irstd1k.py train --prepared /path/to/prepared-irstd1k-gate --clip /home/yyt/MM26-ADGNet/clip-vit-base-patch16 --run-dir /path/to/irstd1k-gate-train --gpu 0 --seed 42
python experiments/run_irstd1k.py test --prepared /path/to/prepared-irstd1k-gate --clip /home/yyt/MM26-ADGNet/clip-vit-base-patch16 --run-dir /path/to/irstd1k-gate-test --gpu 0 --ckpt /path/to/best_mIoU_on_IRSTD-1K.pth.tar
```