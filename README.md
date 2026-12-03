# ADGNet-IRSTD1K (`gate-fv12-scheme-b` 分支：Fv1+Fv2 空间门控 + 方案 B 前置语义正交解耦)

本分支基于 `gate-fv12`（IRSTD-1K 720/80/201 Phase-1 对齐协议），在 **ADBI 入口前**叠加轻量化 **方案 B 双文本语义正交解耦模块（`SemanticOrthogonalDecoupler`，仅 +516 参数）**，与 **ADBI 出口后**的 **Fv1+Fv2 背景空间门控（`BackgroundSpatialGate`，+34,434 参数）**形成结构正交、功能互补的前后双阶段协同：

- **前置（ADBI 入口前，Lv1–Lv4 生效）**：`SemanticOrthogonalDecoupler`（`model/SemanticOrthogonalDecoupler.py`），直接复用原版 CLIP 双路前向产出的闲置特征 $F_{\text{bg}}^{\text{word}}$ 与 $F_{\text{tar}}^{\text{eos}}$（零额外 CLIP 前向），通过目标原型正交纯化杂波词注入 BS 分支、并在 $u_{\text{tar}}^\perp$ 二维纯背景基上对静态 FTP 执行背景排斥动态化（精确恒等初始化），主攻提升目标轮廓完整度与 IoU。
- **后置（ADBI 出口后，Lv1 & Lv2 生效）**：保留 `gate-fv12` 原版 `BackgroundSpatialGate`（`--gate-levels 1,2`），主攻浅层空间硬虚警压制（降低 Fa）。
- **总参数增量**：相对 `main` 基线 `+34,950`（相对 `gate-fv12` 仅 `+516`），且 `ADGNet.__init__` 保持与 `gate-fv12` 逐比特一致的初始权重种子序列。

## 训练与测试（直接复用 `gate` 的 prepared 目录）

```bash
python experiments/run_irstd1k.py train \
  --prepared /home/yyt/adgnet_runs/irstd1k-prepared-720-80-201-gate \
  --clip /home/yyt/MM26-ADGNet/clip-vit-base-patch16 \
  --run-dir /home/yyt/adgnet_runs/irstd1k-350ep-gate-fv12-scheme-b-s42 \
  --gpu 1 --seed 42
```

```bash
python experiments/run_irstd1k.py test \
  --prepared /home/yyt/adgnet_runs/irstd1k-prepared-720-80-201-gate \
  --clip /home/yyt/MM26-ADGNet/clip-vit-base-patch16 \
  --run-dir /home/yyt/adgnet_runs/irstd1k-350ep-gate-fv12-scheme-b-s42-test \
  --gpu 1 --ckpt /path/to/best_nIoU_on_IRSTD-1K.pth.tar
```
