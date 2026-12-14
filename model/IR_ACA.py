"""Lightweight, memory-efficient, CUDA-deterministic IRSTD Adjacent Cross Attention (IR-ACA).

Design notes:
- Replaces DMMNet's dilated RDiB and fixed-grid Local-Global MLP with non-dilated
  multi-scale depthwise convolutions (3x3 + 5x5) + global channel SE so that tiny
  infrared targets (1-5 px) avoid gridding artifacts and arbitrary padded validation
  or test resolutions work without divisibility constraints.
- Runs context extraction at the coarser adjacent scale (H_d, W_d) after 2x2 max
  pooling (preserving small-target peaks) and smooths the upsampled Deep->Shallow
  gate logits with a single 3x3 depthwise conv (eliminating nearest-upsample
  blockiness while cutting activation VRAM and FLOPs by ~4x).
- Uses strictly CUDA-deterministic ops (nearest upsample, 2x2 max_pool2d, spatial
  mean) so torch.use_deterministic_algorithms(True) passes without errors.
- Zero-initialized gate/compensation heads yield an exact identity map at step 0,
  preserving baseline initialization stability and RNG parity.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _downsample_max_det(x: torch.Tensor, target_hw):
    """Deterministic 2x max pooling (with deterministic nearest fallback for non-2x)."""
    th, tw = int(target_hw[0]), int(target_hw[1])
    if x.shape[2] == th * 2 and x.shape[3] == tw * 2:
        return F.max_pool2d(x, kernel_size=2, stride=2)
    return F.interpolate(x, size=(th, tw), mode="nearest")


class LocalContextExtractor(nn.Module):
    """Non-dilated multi-scale depthwise context + global channel SE."""

    def __init__(self, channels: int):
        super().__init__()
        self.dw3 = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, groups=channels, bias=False
        )
        self.dw5 = nn.Conv2d(
            channels, channels, kernel_size=5, padding=2, groups=channels, bias=False
        )
        self.pw = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )
        mid = max(channels // 4, 8)
        self.se = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([self.dw3(x), self.dw5(x)], dim=1)
        feat = self.pw(feat)
        w = self.se(feat.mean(dim=(2, 3), keepdim=True))
        return feat * w


class AdjacentIRACA(nn.Module):
    """Bidirectional adjacent-scale cross-gating block (Shallow <-> Deep)."""

    def __init__(self, c_shallow: int, c_deep: int):
        super().__init__()
        self.align_s = nn.Sequential(
            nn.Conv2d(c_shallow, c_shallow, kernel_size=1, bias=False),
            nn.BatchNorm2d(c_shallow),
            nn.ReLU(inplace=True),
        )
        self.align_d = nn.Sequential(
            nn.Conv2d(c_deep, c_shallow, kernel_size=1, bias=False),
            nn.BatchNorm2d(c_shallow),
            nn.ReLU(inplace=True),
        )
        self.ctx_s = LocalContextExtractor(c_shallow)
        self.ctx_d = LocalContextExtractor(c_shallow)

        # Deep -> Shallow bounded clutter suppression / target enhancement gate
        # Computed at deep resolution, upsampled, and refined via 3x3 depthwise smooth conv
        self.gate_d_to_s = nn.Conv2d(c_shallow, c_shallow, kernel_size=1, bias=True)
        self.gate_d_smooth = nn.Conv2d(
            c_shallow, c_shallow, kernel_size=3, padding=1, groups=c_shallow, bias=False
        )
        # Shallow -> Deep bounded gate + max-pooled small-target peak compensation
        self.gate_s_to_d = nn.Conv2d(c_shallow, c_deep, kernel_size=1, bias=True)
        self.comp_s_to_d = nn.Conv2d(c_shallow, c_deep, kernel_size=1, bias=True)

        # Initialize smooth conv as 3x3 box-like centered filter (preserves zero logit at init)
        nn.init.zeros_(self.gate_d_smooth.weight)
        with torch.no_grad():
            self.gate_d_smooth.weight[:, 0, 1, 1] = 1.0

        # Exact identity initialization: 2*sigmoid(0) = 1.0, comp = 0.0
        for module in (self.gate_d_to_s, self.gate_s_to_d, self.comp_s_to_d):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x_s: torch.Tensor, x_d: torch.Tensor):
        # 1. Extract bidirectional context at deep scale (H_d, W_d)
        #    MaxPool preserves tiny bright infrared target peaks from shallow level.
        s_down = _downsample_max_det(x_s, x_d.shape[2:])
        s_ctx = self.ctx_s(self.align_s(s_down))
        d_ctx = self.ctx_d(self.align_d(x_d))

        # 2. Deep -> Shallow: upsample gate logits + 3x3 DW smooth -> bounded (0, 2) gate
        g_d_coarse = self.gate_d_to_s(d_ctx)
        g_d_logit = self.gate_d_smooth(
            F.interpolate(g_d_coarse, size=x_s.shape[2:], mode="nearest")
        )
        g_d = 2.0 * torch.sigmoid(g_d_logit)
        x_s_out = x_s * g_d

        # 3. Shallow -> Deep: bounded gate in (0, 2) + cleaned peak compensation
        g_s = 2.0 * torch.sigmoid(self.gate_s_to_d(s_ctx))
        s_clean_down = _downsample_max_det(x_s_out, x_d.shape[2:])
        d_comp = self.comp_s_to_d(s_clean_down)
        x_d_out = x_d * g_s + d_comp

        return x_s_out, x_d_out


class IR_ACA_Pyramid(nn.Module):
    """4-level deep-to-shallow adjacent cross-attention pyramid for ADGNet skips."""

    def __init__(self, dims=(16, 32, 64, 128), apply_top: bool = True):
        super().__init__()
        if len(dims) != 4:
            raise ValueError(f"IR_ACA_Pyramid expects 4 feature levels, got {dims}")
        self.apply_top = apply_top
        self.aca_23 = AdjacentIRACA(dims[2], dims[3])
        self.aca_12 = AdjacentIRACA(dims[1], dims[2])
        self.aca_01 = AdjacentIRACA(dims[0], dims[1]) if apply_top else None

    def forward(
        self,
        f0: torch.Tensor,
        f1: torch.Tensor,
        f2: torch.Tensor,
        f3: torch.Tensor,
    ):
        f2, f3 = self.aca_23(f2, f3)
        f1, f2 = self.aca_12(f1, f2)
        if self.aca_01 is not None:
            f0, f1 = self.aca_01(f0, f1)
        return f0, f1, f2, f3
