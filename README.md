# ADGNet-IRSTD1K (`scheme-c-ir-aca` 分支 — 方案 C 前置硬杂波聚焦 + AFA 后置轻量跨尺度门控 IR-ACA)

本分支基于 `scheme-c-hard-clutter-ca`（`5b4319a`，IRSTD-1K 720/80/201 Phase-1 对齐协议），在保留原版 4 级 `ADBI + AFA` 与前置文本侧 **方案 C (`HardClutterCrossAttn`, `+16.9K`)** 不变的前提下，于 `ADBI + AFA` 之后串联视觉侧深→浅相邻跨尺度门控 **`IR-ACA (after_afa)`**（`model/IR_ACA.py`, `+80.5K`），总新增仅约 `+97.4K` 参数、零外部标注、零额外 CLIP 前向开销。

## 运行示例

```bash
python experiments/run_irstd1k.py train --prepared /home/yyt/adgnet_runs/irstd1k-prepared-720-80-201 --clip /home/yyt/MM26-ADGNet/clip-vit-base-patch16 --run-dir /path/to/irstd1k-scheme-c-ir-aca --gpu 1 --seed 42 --epochs 350 --ir-aca --aca-pos after_afa
```

---

# ADGNet-IRSTD1K (`scheme-c-hard-clutter-ca` 分支 — 方案 C：目标引导三维硬杂波词聚焦 Cross-Attention)

本分支基于 `main`（IRSTD-1K 720/80/201 Phase-1 对齐基线），新增前置模块 **`HardClutterCrossAttn`**（`model/HardClutterCrossAttn.py`），在零额外 CLIP 前向开销的前提下，激活并利用原版 ADGNet 闲置的目标句向量 $F_{\text{tar}}^{\text{eos}}$ 与背景词向量 $F_{\text{bg}}^{\text{word}}$：

1. **三维非退化 Cross-Attention（`Q = [B, 1, 512]`, `K, V = [B, L_bg, 512]`）**：
   - 将目标句向量 $F_{\text{tar}}^{\text{eos}} \in \mathbb{R}^{B \times 512}$ 升维为三维查询 $Q \in \mathbb{R}^{B \times 1 \times 512}$，背景词序列 $F_{\text{bg}}^{\text{word}} \in \mathbb{R}^{B \times L_{\text{bg}} \times 512}$ 作为 $K, V$。
   - 相似度矩阵 $QK^\top \in \mathbb{R}^{B \times 1 \times L_{\text{bg}}}$ 上仅对 `with` 之后的有效背景杂波词做 `softmax`，自动将最高注意力权重大幅聚焦于语义上最像目标的硬杂波词（如 `bright`、`structures`、`trees` 等易致虚警描述）。
2. **CLIP 锚定共享低秩度量适配（`adapter_dim=32`，仅 `+16,898` 参数）**：
   - 在单位归一化 CLIP 余弦相似度基础上，结合 512 维坐标重加权与单层共享低秩投影（`512 → 32`，无双零链式梯度消失），Step-0 保持 CLIP 原生硬杂波语义排序，同时防 720 张小样本过拟合。
3. **正交 Value 防误伤 + 零初始化残差注入 BS 分支**：
   - 默认开启 `--orth-value`：注意力权重由目标相似度决定，但 $V$ 聚合前减去沿 $u_{\text{tar}}$ 的平行分量，聚焦压制硬杂波同时不压弱真目标（支持 `--no-orth-value` 消融）。
   - 输出 $F_{\text{bg}}^{\text{hard}}$ 经零初始化有界门控 $\tanh(\gamma)$ 残差融回 $F_{\text{bg}}^{\text{eos}}$ 后送入全部 4 级 `DualStreamFusion`（BS 分支），Step-0 与 `main` 逐比特恒等。

## 参数量

- Baseline ADGNet（`main`）：`4,655,179`（`4.6552 M`）
- `+ HardClutterCrossAttn`（`adapter_dim=32`）：`+16,898`（`+16.90 K`，`+0.36%`）
- **总可训练参数**：`4,672,077`（`4.6721 M`）

## 训练与测试

```bash
python experiments/run_irstd1k.py train \
  --prepared /home/yyt/adgnet_runs/irstd1k-prepared-720-80-201 \
  --clip /home/yyt/MM26-ADGNet/clip-vit-base-patch16 \
  --run-dir /home/yyt/adgnet_runs/irstd1k-350ep-scheme-c-hard-clutter-ca-s42 \
  --gpu 1 --seed 42
```

```bash
python experiments/run_irstd1k.py test \
  --prepared /home/yyt/adgnet_runs/irstd1k-prepared-720-80-201 \
  --clip /home/yyt/MM26-ADGNet/clip-vit-base-patch16 \
  --run-dir /home/yyt/adgnet_runs/irstd1k-350ep-scheme-c-hard-clutter-ca-s42-test \
  --gpu 1 --ckpt /path/to/best_mIoU_on_IRSTD-1K.pth.tar
```
