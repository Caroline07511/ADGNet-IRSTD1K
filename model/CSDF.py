"""Cross-Scale Dual-Text Isomorphic Fusion (CSDF).

Replaces all 4 isolated DualStreamFusion (ADBI + AFA + unused final_proj = 579.5K)
blocks on top of Scheme C (HardClutterCrossAttn) with a lighter (~436K, -24.7%),
low-degree-of-freedom, 100% CUDA-deterministic architecture designed specifically to
preserve V6 Scheme-C's strong small-sample generalization (large-target wholeness +
ultra-low Fa) while fusing all 4 encoder visual features (F_V^1..F_V^4):

  1. BiScaleVisualFusion (~22.4K, zero extra spatial kernels -> zero spatial overfitting):
     - Top-Down (F_V^4 -> F_V^3 -> F_V^2 -> F_V^1): 1x1 channel align + BN(0.1) +
       deterministic 2x nearest upsample with zero-init scalar gate tanh(alpha_td).
     - Bottom-Up (F_V^1 -> F_V^2 -> F_V^3 -> F_V^4): deterministic 2x2 MaxPool peak
       preservation + 1x1 align + BN(0.1) with zero-init scalar gate tanh(alpha_bu).
     All 4 initial visual features communicate in gentle 2x neighbor steps (avoiding
     CSPI's 16x blur and FD-CSB's multi-branch spatial overfitting).

  2. IsoDualTextFusion (replaces ADBI TL+BS + AFA across all 4 scales):
     - IsoTargetContrastBranch (replaces 334K TL_Branch & HWx20 static cross-attention):
       Preserves full-resolution Conv1x1 + spatial InstanceNorm2d contrast + vis * lang
       multiplicative gating (works identically on 2px tiny and 300px large targets),
       replacing static word cross-attention with direct full-rank 512->C hard-clutter
       repulsion using Scheme C's orthogonal F_bg^hard alongside F_tar^eos.
     - CleanBackgroundBranch (replaces BS_Branch):
       Preserves full-rank 512->C->C channel gating from Scheme C's F_bg^eos_enh while
       fixing original BS_Branch's BatchNorm2d(momentum=0.999) bug -> momentum=0.1.
     - ScaleAwareFusion (replaces AFA & deletes 44K dead final_proj):
       Preserves full-resolution Conv7x7 context aggregation (protecting >100px target
       wholeness) and upgrades rigid x*(1 + A_F) in (1, 2) with a zero-spatial-DoF
       channel suppression floor driven by BS gate_bg:
           F_D^k = F_hat^k * ((1 - eta_k * (1 - gate_bg^k)) + A_F^k)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BiScaleVisualFusion(nn.Module):
    """Low-DoF bidirectional 4-level neighbor visual fusion (pure 1x1 + MaxPool/Nearest)."""

    def __init__(self, dims=(16, 32, 64, 128)):
        super().__init__()
        self.dims = tuple(int(c) for c in dims)
        self.num_levels = len(self.dims)

        # Top-Down: F_V^{k+1} -> F_V^k (1x1 before 2x nearest upsample for speed & low VRAM)
        self.td_projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.dims[k + 1], self.dims[k], kernel_size=1, bias=False),
                nn.BatchNorm2d(self.dims[k], momentum=0.1),
            )
            for k in range(self.num_levels - 1)
        ])
        self.alpha_td = nn.Parameter(torch.zeros(self.num_levels - 1, dtype=torch.float32))
        self.alpha_td._no_weight_decay = True

        # Bottom-Up: F_V^{k-1} -> F_V^k (2x2 MaxPool peak-preserving + 1x1 align)
        self.bu_projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.dims[k - 1], self.dims[k], kernel_size=1, bias=False),
                nn.BatchNorm2d(self.dims[k], momentum=0.1),
            )
            for k in range(1, self.num_levels)
        ])
        self.alpha_bu = nn.Parameter(torch.zeros(self.num_levels - 1, dtype=torch.float32))
        self.alpha_bu._no_weight_decay = True

    def forward(self, feats):
        if len(feats) != self.num_levels:
            raise ValueError(f"BiScaleVisualFusion expects {self.num_levels} features, got {len(feats)}")

        # 1. Top-Down semantic propagation (Lv4 -> Lv3 -> Lv2 -> Lv1)
        td = list(feats)
        for k in reversed(range(self.num_levels - 1)):
            proj = self.td_projs[k](td[k + 1])
            up = F.interpolate(proj, size=td[k].shape[-2:], mode="nearest")
            td[k] = td[k] + torch.tanh(self.alpha_td[k]) * up

        # 2. Bottom-Up peak-preserving propagation (Lv1 -> Lv2 -> Lv3 -> Lv4)
        bu = list(td)
        for k in range(1, self.num_levels):
            prev = bu[k - 1]
            th, tw = bu[k].shape[-2:]
            if prev.shape[-2] == th * 2 and prev.shape[-1] == tw * 2:
                down = F.max_pool2d(prev, kernel_size=2, stride=2)
            else:
                down = F.interpolate(prev, size=(th, tw), mode="nearest")
            bu[k] = bu[k] + torch.tanh(self.alpha_bu[k - 1]) * self.bu_projs[k - 1](down)

        return bu


class IsoTargetContrastBranch(nn.Module):
    """Lightweight isomorphic replacement for ADBI TL_Branch.

    Eliminates HWx20 static FTP cross-attention while preserving spatial InstanceNorm2d
    contrast and vis * lang multiplicative gating, upgraded with full-rank 512->C
    hard-clutter repulsion using Scheme C's orthogonal F_bg^hard.
    """

    def __init__(self, visual_dim: int, text_dim: int = 512, tar_latent: int = 32):
        super().__init__()
        self.vis_project = nn.Sequential(
            nn.Conv2d(visual_dim, visual_dim, kernel_size=1, bias=True),
            nn.GELU(),
        )
        self.q_proj = nn.Sequential(
            nn.Conv2d(visual_dim, visual_dim, kernel_size=1, bias=True),
            nn.InstanceNorm2d(visual_dim, affine=False),
        )
        # Lightweight per-level head from shared static F_tar^eos latent; full-rank 512->C for dynamic F_bg^hard
        self.tar_gate = nn.Linear(tar_latent, visual_dim)
        self.hard_gate = nn.Linear(text_dim, visual_dim)
        self.gamma_hard = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))
        self.gamma_hard._no_weight_decay = True

        self.lang_out = nn.Sequential(
            nn.Conv2d(visual_dim, visual_dim, kernel_size=1, bias=True),
            nn.InstanceNorm2d(visual_dim, affine=False),
        )
        self.project_mm = nn.Sequential(
            nn.Conv2d(visual_dim, visual_dim, kernel_size=1, bias=True),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor, tar_eos: torch.Tensor, bg_hard: torch.Tensor) -> torch.Tensor:
        vis = self.vis_project(x)
        q = self.q_proj(x)

        w_tar = torch.sigmoid(self.tar_gate(tar_eos))[:, :, None, None]
        w_hard = torch.sigmoid(self.hard_gate(bg_hard))[:, :, None, None]
        q_mod = q * (w_tar - torch.tanh(self.gamma_hard) * w_hard)
        lang = self.lang_out(q_mod)

        return self.project_mm(vis * lang)


class CleanBackgroundBranch(nn.Module):
    """Full-rank 512->C->C channel background suppression (fixes BN momentum=0.999 -> 0.1)."""

    def __init__(self, visual_dim: int, text_dim: int = 512):
        super().__init__()
        self.mapping_visu = nn.Sequential(
            nn.Conv2d(visual_dim, visual_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(visual_dim, eps=1e-5, momentum=0.1, affine=True),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.text_gate = nn.Sequential(
            nn.Linear(text_dim, visual_dim),
            nn.ReLU(inplace=True),
            nn.Linear(visual_dim, visual_dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, bg_eos_enh: torch.Tensor):
        vis = self.mapping_visu(x)
        gate = self.text_gate(bg_eos_enh)[:, :, None, None]
        return vis * gate, gate


class ScaleAwareFusion(nn.Module):
    """Isomorphic replacement for AFA with zero-spatial-DoF channel suppression floor."""

    def __init__(self, dim: int):
        super().__init__()
        half = dim // 2
        self.conv1 = nn.Conv2d(dim, half, kernel_size=1)
        self.conv2 = nn.Conv2d(dim, half, kernel_size=1)
        self.conv_squeeze = nn.Conv2d(2, 2, kernel_size=7, padding=3)
        self.conv_out = nn.Conv2d(half, dim, kernel_size=1)
        # Learnable channel suppression bound eta = 0.5 * sigmoid(theta_sup), starts gently (~0.038)
        self.theta_sup = nn.Parameter(torch.tensor(-2.5, dtype=torch.float32))
        self.theta_sup._no_weight_decay = True

    def forward(
        self,
        x_anchor: torch.Tensor,
        bs_feat: torch.Tensor,
        tl_feat: torch.Tensor,
        gate_bg: torch.Tensor,
    ) -> torch.Tensor:
        a1 = self.conv1(bs_feat)
        a2 = self.conv2(tl_feat)
        cat = torch.cat([a1, a2], dim=1)
        avg_attn = torch.mean(cat, dim=1, keepdim=True)
        max_attn, _ = torch.max(cat, dim=1, keepdim=True)
        sig = torch.sigmoid(self.conv_squeeze(torch.cat([avg_attn, max_attn], dim=1)))
        fused = a1 * sig[:, 0:1] + a2 * sig[:, 1:2]
        a_f = torch.sigmoid(self.conv_out(fused))

        # Channel-wise suppression floor in (0.5, 1.0) on clutter channels; target response up to 2.0
        eta = 0.5 * torch.sigmoid(self.theta_sup)
        floor = 1.0 - eta * (1.0 - gate_bg)
        return x_anchor * (floor + a_f)


class CSDF_Bridge(nn.Module):
    """Unified 4-scale Cross-Scale Dual-Text Isomorphic Fusion replacing 4x (ADBI + AFA)."""

    def __init__(
        self,
        dims=(16, 32, 64, 128),
        text_dim: int = 512,
        enable_cross_scale: bool = True,
    ):
        super().__init__()
        self.dims = tuple(int(c) for c in dims)
        self.num_levels = len(self.dims)
        self.enable_cross_scale = bool(enable_cross_scale)

        self.cross_scale = BiScaleVisualFusion(self.dims) if self.enable_cross_scale else None
        self.tar_shared = nn.Sequential(
            nn.Linear(text_dim, 32),
            nn.ReLU(inplace=True),
        )
        self.tl_branches = nn.ModuleList([
            IsoTargetContrastBranch(c, text_dim=text_dim, tar_latent=32)
            for c in self.dims
        ])
        self.bs_branches = nn.ModuleList([
            CleanBackgroundBranch(c, text_dim=text_dim)
            for c in self.dims
        ])
        self.fusions = nn.ModuleList([
            ScaleAwareFusion(c)
            for c in self.dims
        ])

    def forward(
        self,
        feats,
        bg_eos_enh: torch.Tensor,
        bg_hard: torch.Tensor,
        tar_eos: torch.Tensor,
    ):
        if len(feats) != self.num_levels:
            raise ValueError(f"CSDF_Bridge expects {self.num_levels} features, got {len(feats)}")
        if bg_eos_enh.dim() == 3:
            bg_eos_enh = bg_eos_enh.squeeze(1)
        if bg_hard.dim() == 3:
            bg_hard = bg_hard.squeeze(1)
        if tar_eos.dim() == 3:
            tar_eos = tar_eos.squeeze(1)

        fused_vis = self.cross_scale(feats) if self.cross_scale is not None else list(feats)
        tar_lat = self.tar_shared(tar_eos)

        outputs = []
        for k, x_k in enumerate(fused_vis):
            bs_k, gate_bg_k = self.bs_branches[k](x_k, bg_eos_enh)
            tl_k = self.tl_branches[k](x_k, tar_lat, bg_hard)
            out_k = self.fusions[k](x_k, bs_k, tl_k, gate_bg_k)
            outputs.append(out_k)
        return outputs
