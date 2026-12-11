# ADGNet-IRSTD1K (`splgmamba-v2-scheme-c` 分支 — 纯净版 SPLGMamba-v2 + 方案 C 三维硬杂波 Cross-Attention)

本分支基于 `splgmamba-v2`（IRSTD-1K 720/80/201 Phase-1 对齐协议），在**不引入外部 `Clutter Phrase` 标注与 `BackgroundSpatialGate`**、**零额外 CLIP 前向开销**、**原版 `DualStreamFusion (ADBI+AFA)` 内部零改动**的前提下，将视觉侧 **Scale-Aligned SPLGMamba-v2** 与文本侧 **方案 C (`HardClutterCrossAttn`)** 正交融合：

1. **视觉侧 — Scale-Aligned SPLGMamba-v2（跳连前置精炼 + Bottleneck + 解码器 GCSF'）**：
   - `Lv1 (256², C=16)`：直连跳连（无 SDR/Mamba），保护 1~3px 极弱红外小目标；
   - `Lv2 (128², C=32)`：`SDR' (α=0) → Local Mamba' (w=16)`；
   - `Lv3 (64², C=64)`：`SDR' (α=0) → Local Mamba' (w=8)`；
   - `Lv4 (32², C=128)`：`SDR' (α=0) → Global Mamba' (L=1024)`；
   - `Lv5 Bottleneck (16², C=256)`：`Global Mamba' (L=256)`（无 SDR'）；
   - 解码器 `Lv1~Lv4`：零初始化门控跨尺度融合 `GCSF' (γ=0)`。
2. **文本侧 — 方案 C (`HardClutterCrossAttn`, `+16,898` 参数)**：
   - 激活原版冻结 CLIP 闲置的 $F_{\text{tar}}^{\text{eos}}$（升维为三维 Query `[B, 1, 512]`）与 $F_{\text{bg}}^{\text{word}}$（`with` 之后的有效杂波词作为 `K, V`），通过 CLIP 锚定共享低秩度量（`adapter_dim=32`）与温度缩放聚焦最易触发虚警的硬杂波词；
   - 默认开启 `--orth-value`（`V_⊥` 剥离目标平行分量，防止误压真值目标），经零初始化有界门控 $\tanh(\gamma)$ 残差融回 $F_{\text{bg}}^{\text{eos}}$ 并同步注入全部 4 级 ADBI 的 BS 分支；
   - 实例位于所有基线与 `SPLGMamba-v2` 模块之后，保持相同 seed 下上游权重逐比特一致且 Step-0 与 `splgmamba-v2` 精确恒等。

## 参数量

- `main` 基线 ADGNet：`4,655,179`（`4.6552 M`）
- `splgmamba-v2`（纯净版，无门控）：`6,133,995`（`6.1340 M`）
- `+ HardClutterCrossAttn`（`adapter_dim=32`）：`+16,898`（`+16.90 K`，`+0.28%`）
- **总可训练参数**：`6,150,893`（`6.1509 M`）

## 训练与测试（直接复用标准 `irstd1k-prepared-720-80-201` 目录，无需额外杂波短语）

```bash
export PYTHONPATH="/home/yyt/adgnet_runs/vmamba-l2-reference/runtime:${PYTHONPATH:-}"

python experiments/run_irstd1k.py train \
  --prepared /home/yyt/adgnet_runs/irstd1k-prepared-720-80-201 \
  --clip /home/yyt/MM26-ADGNet/clip-vit-base-patch16 \
  --run-dir /home/yyt/adgnet_runs/irstd1k-350ep-splgmamba-v2-scheme-c-s42 \
  --gpu 2 --seed 42
```

```bash
export PYTHONPATH="/home/yyt/adgnet_runs/vmamba-l2-reference/runtime:${PYTHONPATH:-}"

python experiments/run_irstd1k.py test \
  --prepared /home/yyt/adgnet_runs/irstd1k-prepared-720-80-201 \
  --clip /home/yyt/MM26-ADGNet/clip-vit-base-patch16 \
  --run-dir /home/yyt/adgnet_runs/irstd1k-350ep-splgmamba-v2-scheme-c-s42-test \
  --gpu 2 --ckpt /path/to/best_mIoU_on_IRSTD-1K.pth.tar
```

## 工程单元测试

```bash
PYTHONPATH="/home/yyt/adgnet_runs/vmamba-l2-reference/runtime:${PYTHONPATH:-}" \
  python -m unittest discover -s tests -v
```
