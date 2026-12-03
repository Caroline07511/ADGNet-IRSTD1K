# ADGNet-IRSTD1K (`gate-fv12-splgmamba-v2-scheme-b` 分支 — Fv1+Fv2 门控 + SPLGMamba-v2 + 方案 B 前置正交解耦)

本分支基于 `gate-fv12-splgmamba-v2`（IRSTD-1K 720/80/201 Phase-1 对齐协议），集成全部三项正交互补模块：

1. **Scale-Aligned SPLGMamba-v2（跳连前置精炼 + Bottleneck + 解码器 GCSF'）**：
   - Lv1 (`256²`, `C=16`) 直连保护 1~3px 极弱小目标；Lv2–Lv4 接入 `SDR' → Local/Global Mamba'`；Bottleneck 接入 `Global Mamba'`；解码器全 4 级接入零初始化 `GCSF'`。
2. **方案 B 前置双文本语义正交解耦（`SemanticOrthogonalDecoupler`，仅 +516 参数）**：
   - 在全部 4 级 `DualStreamFusion`（ADBI + AFA）入口前统一激活并正交纯化原版闲置的 $F_{\text{bg}}^{\text{word}}$ 与 $F_{\text{tar}}^{\text{eos}}$（零额外 CLIP 前向），精确恒等初始化（Step-0 与 `gate-fv12-splgmamba-v2` 逐比特一致）。
3. **Fv1+Fv2 双尺度背景空间门控（`BackgroundSpatialGate` on levels `[1, 2]`）**：
   - 在 `dualFusion0` 与 `dualFusion1` 输出后、解码器 `GCSF'` 之前执行浅层空间硬杂波门控。

## 训练与测试（直接复用 `gate` 的 prepared 目录）

```bash
python experiments/run_irstd1k.py train \
  --prepared /home/yyt/adgnet_runs/irstd1k-prepared-720-80-201-gate \
  --clip /home/yyt/MM26-ADGNet/clip-vit-base-patch16 \
  --run-dir /home/yyt/adgnet_runs/irstd1k-350ep-gate-fv12-splgmamba-v2-scheme-b-s42 \
  --gpu 1 --seed 42
```

```bash
python experiments/run_irstd1k.py test \
  --prepared /home/yyt/adgnet_runs/irstd1k-prepared-720-80-201-gate \
  --clip /home/yyt/MM26-ADGNet/clip-vit-base-patch16 \
  --run-dir /home/yyt/adgnet_runs/irstd1k-350ep-gate-fv12-splgmamba-v2-scheme-b-s42-test \
  --gpu 1 --ckpt /path/to/best_mIoU_on_IRSTD-1K.pth.tar
```
