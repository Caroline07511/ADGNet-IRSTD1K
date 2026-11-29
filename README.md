# ADGNet-IRSTD1K

本仓库固定使用 IRSTD-1K 的 **720 张训练 / 80 张验证 / 201 张测试**三划分。保留官方 201 张测试集，训练集与验证集沿用固定划分名单（`experiments/splits/`）。

**`main` 分支是 Phase 1 Baseline**：完整原版 ADGNet，保留前景/背景文本引导，不包含新增门控或 Mamba 模块，并统一了确定性训练与防过拟合底座。

## Phase 1 训练协议

- **数据集划分**：IRSTD-1K `720 train / 80 val / 201 test`
- **优化器与调度**：`AdamW(lr=5e-4, weight_decay=1e-4)` + `CosineAnnealingLR(T_max=350, min_lr=1e-6)`
- **训练周期与早停**：`batch_size=16`，`epochs=350`，每 5 epoch 在 80 张验证集上评估，默认关闭 Early Stopping（`patience=0`，完整跑满 350 epoch 让 Cosine 充分衰减）
- **确定性设置**：固定 `seed=42`、`PYTHONHASHSEED`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、`cudnn.deterministic=True`、`cudnn.benchmark=False`、`torch.use_deterministic_algorithms(True)` 及 seed-coupled DataLoader workers
- **权重选择**：同时保存验证集 `best_mIoU_on_IRSTD-1K.pth.tar` 与 `best_nIoU_on_IRSTD-1K.pth.tar`，再在 201 张独立测试集上评估（阈值 0.5）

## 环境与输入

准备外部 IRSTD-1K 目录：`images/`、`masks/`、`img_idx/train_IRSTD-1K.txt`、`img_idx/test_IRSTD-1K.txt` 以及 `text/{train,test}_{fg,bg}.json`；另准备本地 `clip-vit-base-patch16` 目录。图像、CLIP 权重、训练权重和输出均不随 Git 上传。

## 准备固定划分

```bash
python experiments/prepare_irstd1k.py --source /home/yyt/MM26-ADGNet/datasets/IRSTD-1K --out /path/to/prepared-irstd1k
```

## 训练 Baseline

```bash
python experiments/run_irstd1k.py train --prepared /path/to/prepared-irstd1k --clip /home/yyt/MM26-ADGNet/clip-vit-base-patch16 --run-dir /path/to/irstd1k-baseline-train --gpu 0 --seed 42
```

训练完成后，`selected_checkpoint` 记录验证集 `best_mIoU` 权重路径，`selected_niou_checkpoint` 记录 `best_nIoU` 权重路径。

## 测试选出的权重

```bash
python experiments/run_irstd1k.py test --prepared /path/to/prepared-irstd1k --clip /home/yyt/MM26-ADGNet/clip-vit-base-patch16 --run-dir /path/to/irstd1k-baseline-test --gpu 0 --ckpt /path/to/best_mIoU_on_IRSTD-1K.pth.tar
```