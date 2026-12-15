"""Frequency-Decoupled Cross-Scale & Dual-Text Bridge (FD-CSB).

Replaces all 4 isolated DualStreamFusion (ADBI + AFA) blocks on top of Scheme C
(HardClutterCrossAttn) with a unified, lighter, 100% CUDA-deterministic wavelet-domain
bridge that fuses all 4 encoder visual features (F_V^1..F_V^4) and injects all 3
Scheme-C text vectors (F_bg^eos_enh, orthogonal F_bg^hard, F_tar^eos):

  Stage 1 — Lossless 2D Haar DWT Decomposition (0 params, HWD / WTConv inspired):
      Splits each F_V^k [B, C_k, H_k, W_k] into low-frequency L^k and 3 directional
      high-frequency subbands (H_LH^k, H_HL^k, H_HH^k) at half resolution (H_k/2, W_k/2).
      Raw 3-direction subbands take a lossless residual highway straight to Stage 3/4.
  Stage 2 — Asymmetric Cross-Scale Frequency Fusion (PQGNet / HDNet / HCF-Net / FMISeg):
      - Low-Frequency Top-Down (L^4 -> L^3 -> L^2 -> L^1 via nearest + DW3x3):
        propagates global scene/background layout to shallow levels in 2x steps
        (never violently compressing 256^2 to 16^2).
      - High-Frequency Bottom-Up (H^1 -> H^2 -> H^3 -> H^4 via 2x2 MaxPool):
        preserves 1-3px dim target peaks into deep semantic levels.
      - Intra-scale LF -> HF cross-band gate (FFBI-inspired): suppresses clutter-interior
        false high-frequency responses before text modulation.
  Stage 3 — Dual-Text Spectral Conditional Modulation (FMISeg / ViTexNet / FiLM / BGM):
      - Shared CLIP-space text bottleneck (512 -> 64) + 3 role adapters -> z_bg, z_hard, z_tar.
      - LF Branch (replaces BS_Branch, fixes BN momentum=0.999): z_bg FiLM + spatial
        suppression gate L_hat = L_tilde * (1 - rho_L * M_sup), rho_L in (0, 0.7).
      - HF Branch (replaces TL_Branch, eliminates HWx20 static cross-attention):
        InstanceNorm2d local contrast + K-basis Text-Guided Dynamic 3x3 DWConv routed
        in parallel by z_tar (target enhancement) and orthogonal z_hard (hard-clutter
        suppression), followed by factorized 3-direction (LH/HL/HH) subband restoration.
  Stage 4 — Lossless 2D Haar IDWT + Lightweight Full-Res Channel Refine (replaces AFA):
      Reconstructs F_rec^k [B, C_k, H_k, W_k] with machine-precision invertibility
      (< 1e-6) and applies a zero-initialized 1x1 channel refinement block.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def haar_dwt2d(x: torch.Tensor):
    """Parameter-free, lossless, 100% CUDA-deterministic 2D Haar DWT."""
    B, C, H, W = x.shape
    pad_h = H % 2
    pad_w = W % 2
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    x00 = x[:, :, 0::2, 0::2]
    x01 = x[:, :, 0::2, 1::2]
    x10 = x[:, :, 1::2, 0::2]
    x11 = x[:, :, 1::2, 1::2]
    ll = 0.5 * (x00 + x01 + x10 + x11)
    lh = 0.5 * (-x00 - x01 + x10 + x11)
    hl = 0.5 * (-x00 + x01 - x10 + x11)
    hh = 0.5 * (x00 - x01 - x10 + x11)
    return ll, lh, hl, hh, (H, W)


def haar_idwt2d(
    ll: torch.Tensor,
    lh: torch.Tensor,
    hl: torch.Tensor,
    hh: torch.Tensor,
    orig_hw,
) -> torch.Tensor:
    """Parameter-free, lossless, 100% CUDA-deterministic 2D Haar IDWT."""
    B, C, h, w = ll.shape
    y00 = 0.5 * (ll - lh - hl + hh)
    y01 = 0.5 * (ll - lh + hl - hh)
    y10 = 0.5 * (ll + lh - hl - hh)
    y11 = 0.5 * (ll + lh + hl + hh)
    row0 = torch.stack([y00, y01], dim=-1)     # [B, C, h, w, 2]
    row1 = torch.stack([y10, y11], dim=-1)     # [B, C, h, w, 2]
    grid = torch.stack([row0, row1], dim=-3)   # [B, C, h, 2, w, 2]
    out = grid.reshape(B, C, h * 2, w * 2)
    H, W = int(orig_hw[0]), int(orig_hw[1])
    return out[:, :, :H, :W]


class TextGuidedDynamicDWConv(nn.Module):
    """Dual-text routed dynamic 3x3 depthwise convolution (ViTexNet / CondConv style).

    Computes K parallel deterministic depthwise basis convolutions once and blends them
    per-sample via two independent text routers (z_tar for target peaks, orthogonal z_hard
    for hard-clutter structures). Strictly CUDA-deterministic and low-FLOPs.
    """

    def __init__(self, channels: int, text_latent_dim: int = 64, num_bases: int = 4, kernel_size: int = 3):
        super().__init__()
        self.num_bases = int(num_bases)
        self.bases = nn.ModuleList([
            nn.Conv2d(
                channels, channels, kernel_size=kernel_size,
                padding=kernel_size // 2, groups=channels, bias=False,
            )
            for _ in range(self.num_bases)
        ])
        self.router_tar = nn.Linear(text_latent_dim, self.num_bases)
        self.router_hard = nn.Linear(text_latent_dim, self.num_bases)

    def forward(self, x: torch.Tensor, z_tar: torch.Tensor, z_hard: torch.Tensor):
        feats = torch.stack([conv(x) for conv in self.bases], dim=1)       # [B, K, C, h, w]
        w_tar = F.softmax(self.router_tar(z_tar), dim=-1)[:, :, None, None, None]
        w_hard = F.softmax(self.router_hard(z_hard), dim=-1)[:, :, None, None, None]
        r_tar = (feats * w_tar).sum(dim=1)
        r_hard = (feats * w_hard).sum(dim=1)
        return r_tar, r_hard


class FD_CSB(nn.Module):
    """Frequency-Decoupled Cross-Scale & Dual-Text Bridge replacing 4x (ADBI + AFA)."""

    def __init__(
        self,
        dims=(16, 32, 64, 128),
        text_dim: int = 512,
        text_latent: int = 64,
        num_bases: int = 4,
        enable_cross_scale: bool = True,
        rho_lf_max: float = 0.70,
        rho_hf_max: float = 0.65,
    ):
        super().__init__()
        self.dims = tuple(int(c) for c in dims)
        self.num_levels = len(self.dims)
        self.text_latent = int(text_latent)
        self.num_bases = int(num_bases)
        self.enable_cross_scale = bool(enable_cross_scale)
        self.rho_lf_max = float(rho_lf_max)
        self.rho_hf_max = float(rho_hf_max)

        # Shared CLIP-space text bottleneck (512 -> text_latent) + 3 role adapters
        self.text_shared = nn.Sequential(
            nn.Linear(text_dim, self.text_latent, bias=False),
            nn.LayerNorm(self.text_latent),
            nn.GELU(),
        )
        self.role_bg_eos = nn.Linear(self.text_latent, self.text_latent)
        self.role_bg_hard = nn.Linear(self.text_latent, self.text_latent)
        self.role_tar_eos = nn.Linear(self.text_latent, self.text_latent)

        # Stage 1: Factorized direction-aware HF aggregator (per-channel 3->1 + 1x1 mix)
        self.hf_dir_mix = nn.ModuleList([
            nn.Conv2d(3 * c, c, kernel_size=1, groups=c, bias=False)
            for c in self.dims
        ])
        self.hf_in = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, c, kernel_size=1, bias=False),
                nn.BatchNorm2d(c, momentum=0.1),
                nn.GELU(),
            )
            for c in self.dims
        ])

        # Stage 2A & 2B: Asymmetric Cross-Scale Frequency Fusion (Top-Down LF, Bottom-Up HF)
        if self.enable_cross_scale:
            self.lf_td = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(self.dims[k + 1], self.dims[k], kernel_size=1, bias=False),
                    nn.BatchNorm2d(self.dims[k], momentum=0.1),
                    nn.Conv2d(self.dims[k], self.dims[k], kernel_size=3, padding=1, groups=self.dims[k], bias=False),
                    nn.BatchNorm2d(self.dims[k], momentum=0.1),
                )
                for k in range(self.num_levels - 1)
            ])
            self.alpha_lf = nn.Parameter(torch.zeros(self.num_levels - 1, dtype=torch.float32))
            self.alpha_lf._no_weight_decay = True

            self.hf_bu = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(self.dims[k - 1], self.dims[k], kernel_size=1, bias=False),
                    nn.BatchNorm2d(self.dims[k], momentum=0.1),
                    nn.GELU(),
                )
                for k in range(1, self.num_levels)
            ])
            self.alpha_hf = nn.Parameter(torch.zeros(self.num_levels - 1, dtype=torch.float32))
            self.alpha_hf._no_weight_decay = True
        else:
            self.lf_td = None
            self.hf_bu = None
            self.register_parameter("alpha_lf", None)
            self.register_parameter("alpha_hf", None)

        # Stage 2C: Intra-scale LF -> HF cross-band clutter suppression gate (FFBI-inspired)
        self.lf_to_hf = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, c, kernel_size=3, padding=1, groups=c, bias=False),
                nn.Conv2d(c, c, kernel_size=1, bias=True),
            )
            for c in self.dims
        ])
        for mod in self.lf_to_hf:
            nn.init.zeros_(mod[1].weight)
            nn.init.zeros_(mod[1].bias)

        # Stage 3A: LF z_bg FiLM + spatial background suppression (replaces BS_Branch)
        self.lf_film = nn.ModuleList([nn.Linear(self.text_latent, 2 * c) for c in self.dims])
        self.lf_spatial_sup = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, c, kernel_size=3, padding=1, groups=c, bias=False),
                nn.BatchNorm2d(c, momentum=0.1),
                nn.GELU(),
                nn.Conv2d(c, c, kernel_size=1, bias=True),
            )
            for c in self.dims
        ])
        self.theta_lf = nn.Parameter(torch.full((self.num_levels,), -2.0, dtype=torch.float32))
        self.theta_lf._no_weight_decay = True

        # Stage 3B: HF InstanceNorm local contrast + Dual-Text Dynamic DWConv (replaces TL_Branch)
        self.hf_norm = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, c, kernel_size=1, bias=False),
                nn.InstanceNorm2d(c, affine=True),
                nn.GELU(),
            )
            for c in self.dims
        ])
        self.hf_dyn = nn.ModuleList([
            TextGuidedDynamicDWConv(c, self.text_latent, self.num_bases, kernel_size=3)
            for c in self.dims
        ])
        self.hf_gate_tar = nn.ModuleList([nn.Conv2d(c, c, kernel_size=1) for c in self.dims])
        self.hf_gate_hard = nn.ModuleList([nn.Conv2d(c, c, kernel_size=1) for c in self.dims])
        self.lambda_hf_pos = nn.Parameter(torch.full((self.num_levels,), 0.2, dtype=torch.float32))
        self.lambda_hf_pos._no_weight_decay = True
        self.theta_hf_neg = nn.Parameter(torch.full((self.num_levels,), -2.0, dtype=torch.float32))
        self.theta_hf_neg._no_weight_decay = True

        # Factorized 3-direction (LH/HL/HH) subband gate + small-init residual for healthy step-0 grad
        self.hf_dir_gate = nn.ModuleList([nn.Conv2d(c, 3, kernel_size=1, bias=True) for c in self.dims])
        for mod in self.hf_dir_gate:
            nn.init.zeros_(mod.weight)
            nn.init.zeros_(mod.bias)
        self.hf_chan_proj = nn.ModuleList([nn.Conv2d(c, c, kernel_size=1, bias=False) for c in self.dims])
        self.hf_sub_res = nn.ModuleList([
            nn.Conv2d(c, 3 * c, kernel_size=1, groups=c, bias=True)
            for c in self.dims
        ])
        for mod in self.hf_sub_res:
            nn.init.normal_(mod.weight, mean=0.0, std=0.01)
            nn.init.zeros_(mod.bias)

        # Stage 4: Lightweight full-resolution channel refinement (replaces AFA)
        self.refine = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, c, kernel_size=1, bias=False),
                nn.BatchNorm2d(c, momentum=0.1),
                nn.GELU(),
                nn.Conv2d(c, c, kernel_size=1, bias=False),
                nn.BatchNorm2d(c, momentum=0.1),
            )
            for c in self.dims
        ])
        self.beta_ref = nn.Parameter(torch.zeros(self.num_levels, dtype=torch.float32))
        self.beta_ref._no_weight_decay = True

    def forward(
        self,
        feats,
        bg_eos_enh: torch.Tensor,
        bg_hard: torch.Tensor,
        tar_eos: torch.Tensor,
    ):
        if len(feats) != self.num_levels:
            raise ValueError(f"FD_CSB expects {self.num_levels} feature maps, got {len(feats)}")
        if bg_eos_enh.dim() == 3:
            bg_eos_enh = bg_eos_enh.squeeze(1)
        if bg_hard.dim() == 3:
            bg_hard = bg_hard.squeeze(1)
        if tar_eos.dim() == 3:
            tar_eos = tar_eos.squeeze(1)

        # Shared CLIP-space text projection -> 3 role-specific 64-d conditioning vectors
        z_bg = self.role_bg_eos(self.text_shared(bg_eos_enh))
        z_hard = self.role_bg_hard(self.text_shared(bg_hard))
        z_tar = self.role_tar_eos(self.text_shared(tar_eos))

        # Stage 1: Lossless 2D Haar DWT across all 4 encoder levels
        L_list, H_tri_list, H_list, hw_list = [], [], [], []
        for k, f_k in enumerate(feats):
            ll, lh, hl, hh, hw = haar_dwt2d(f_k)
            L_list.append(ll)
            H_tri_list.append((lh, hl, hh))
            B, C, h, w = ll.shape
            h_inter = torch.stack([lh, hl, hh], dim=2).reshape(B, 3 * C, h, w)
            H_list.append(self.hf_in[k](self.hf_dir_mix[k](h_inter)))
            hw_list.append(hw)

        # Stage 2A & 2B: Asymmetric cross-scale frequency fusion (2x neighbor steps only)
        L_fused = list(L_list)
        H_fused = list(H_list)
        if self.enable_cross_scale:
            # Top-Down LF: L^4 -> L^3 -> L^2 -> L^1
            for k in reversed(range(self.num_levels - 1)):
                up = F.interpolate(L_fused[k + 1], size=L_fused[k].shape[-2:], mode="nearest")
                L_fused[k] = L_fused[k] + torch.tanh(self.alpha_lf[k]) * self.lf_td[k](up)

            # Bottom-Up HF: H^1 -> H^2 -> H^3 -> H^4 (deterministic MaxPool peak-preserving)
            for k in range(1, self.num_levels):
                prev = H_fused[k - 1]
                th, tw = H_fused[k].shape[-2:]
                if prev.shape[-2] == th * 2 and prev.shape[-1] == tw * 2:
                    down = F.max_pool2d(prev, kernel_size=2, stride=2)
                else:
                    down = F.interpolate(prev, size=(th, tw), mode="nearest")
                H_fused[k] = H_fused[k] + torch.tanh(self.alpha_hf[k - 1]) * self.hf_bu[k - 1](down)

        # Stage 2C + Stage 3 + Stage 4 per level
        outputs = []
        for k in range(self.num_levels):
            # Stage 2C: Intra-scale LF -> HF clutter gate (2*sigmoid(0) = 1.0 at step 0)
            lf_ctx_gate = 2.0 * torch.sigmoid(self.lf_to_hf[k](L_fused[k]))
            h_ctx = H_fused[k] * lf_ctx_gate

            # Stage 3A: LF z_bg FiLM + bounded spatial background attenuation
            gb = self.lf_film[k](z_bg)
            gamma_l, beta_l = gb.chunk(2, dim=-1)
            l_film = (
                L_fused[k] * (1.0 + 0.5 * torch.tanh(gamma_l)[:, :, None, None])
                + 0.1 * beta_l[:, :, None, None]
            )
            m_sup_l = torch.sigmoid(self.lf_spatial_sup[k](l_film))
            rho_l = self.rho_lf_max * torch.sigmoid(self.theta_lf[k])
            L_hat = L_fused[k] * (1.0 - rho_l * m_sup_l)

            # Stage 3B: HF InstanceNorm local contrast + dual-text dynamic DWConv
            h_in = self.hf_norm[k](h_ctx)
            r_tar, r_hard = self.hf_dyn[k](h_in, z_tar, z_hard)
            g_pos = torch.sigmoid(self.hf_gate_tar[k](r_tar))
            g_neg = torch.sigmoid(self.hf_gate_hard[k](r_hard))
            pos_s = F.softplus(self.lambda_hf_pos[k])
            neg_s = self.rho_hf_max * torch.sigmoid(self.theta_hf_neg[k])
            h_mod = h_in * (1.0 + pos_s * g_pos - neg_s * g_neg)

            # Factorized 3-direction subband gate + residual applied to raw lossless (LH, HL, HH)
            g_dir = 2.0 * torch.sigmoid(self.hf_dir_gate[k](h_mod))  # [B, 3, h, w]
            B, C, h, w = h_mod.shape
            h_res = self.hf_sub_res[k](self.hf_chan_proj[k](h_mod)).reshape(B, C, 3, h, w)
            lh, hl, hh = H_tri_list[k]
            lh_hat = lh * g_dir[:, 0:1] + h_res[:, :, 0]
            hl_hat = hl * g_dir[:, 1:2] + h_res[:, :, 1]
            hh_hat = hh * g_dir[:, 2:3] + h_res[:, :, 2]

            # Stage 4: Lossless 2D Haar IDWT + full-res zero-init channel refine
            rec = haar_idwt2d(L_hat, lh_hat, hl_hat, hh_hat, hw_list[k])
            out = rec + torch.tanh(self.beta_ref[k]) * self.refine[k](rec)
            outputs.append(out)

        return outputs
