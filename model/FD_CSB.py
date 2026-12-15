"""Frequency-Decoupled Cross-Scale & Dual-Text Bridge v2 (FD-CSB v2).

Upgrades FD-CSB v1 based on forensic error analysis on IRSTD-1K (where v1 improved
tiny targets <=20px by +2.49% nIoU / +2.73% pixRec and surpassed Scheme C on val
end-state, but hollowed out >100px large-target interiors due to one-sided LF
suppression and left HF hard-clutter suppression under-activated):

  Fix 1 — Stage 3A Shielded Dual-Text LF Modulation (eliminates large-target hollowing):
      Adds a z_tar-conditioned low-frequency target-core shield G_{L,tar}^k in (0, 1)
      alongside the z_bg background suppression map M_{L,sup}^k:
          L_hat = L_tilde * (1 + lambda_L^+ * G_{L,tar} - rho_L * (1 - G_{L,tar}) * M_{L,sup})
      Smooth low-frequency interiors of >100px targets are shielded & boosted while
      non-target sky/cloud/ground backgrounds remain attenuated down to 0.3x.
  Fix 2 — Bottleneck F_V^5 -> L^4 Semantic Anchor (restores global object wholeness):
      F_V^5 [B, 256, H/16, W/16] shares exact spatial resolution with L^4 [B, 128, H/16, W/16].
      Injecting F_V^5 into L^4 before Stage 2A Top-Down (L^4 -> L^3 -> L^2 -> L^1)
      grounds all 4 scales in full-image semantic context.
  Fix 3 — Direct 1-Hop HF Hard-Clutter Subband Suppression (reduces Fa back toward ~5):
      Raises theta_hf_neg init from -2.0 to -0.5, adds a direct 1-hop directional
      subband suppression head from r_hard onto raw (LH, HL, HH) bypasses, and bounds
      the additive HF subband residual with a learnable scalar tanh(gamma_hf_res).

100% CUDA-deterministic (PyTorch use_deterministic_algorithms(True) compliant).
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
    """Dual-text routed dynamic 3x3 depthwise convolution (ViTexNet / CondConv style)."""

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
    """Frequency-Decoupled Cross-Scale & Dual-Text Bridge v2 replacing 4x (ADBI + AFA)."""

    def __init__(
        self,
        dims=(16, 32, 64, 128),
        bottleneck_dim: int = 256,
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
        self.bottleneck_dim = int(bottleneck_dim)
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

        # Fix 2: Bottleneck F_V^5 [256, H/16, W/16] -> L^4 [128, H/16, W/16] global semantic anchor
        if self.enable_cross_scale and self.bottleneck_dim > 0:
            self.bot_proj = nn.Sequential(
                nn.Conv2d(self.bottleneck_dim, self.dims[-1], kernel_size=1, bias=False),
                nn.BatchNorm2d(self.dims[-1], momentum=0.1),
                nn.GELU(),
            )
            self.alpha_bot = nn.Parameter(torch.zeros(1, dtype=torch.float32))
            self.alpha_bot._no_weight_decay = True
        else:
            self.bot_proj = None
            self.register_parameter("alpha_bot", None)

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

        # Stage 3A (Fix 1): Shielded Dual-Text LF Modulation (z_tar target-core shield + z_bg background suppression)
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
        self.lf_tar_film = nn.ModuleList([nn.Linear(self.text_latent, 2 * c) for c in self.dims])
        self.lf_spatial_tar = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, c, kernel_size=3, padding=1, groups=c, bias=False),
                nn.BatchNorm2d(c, momentum=0.1),
                nn.GELU(),
                nn.Conv2d(c, c, kernel_size=1, bias=True),
            )
            for c in self.dims
        ])
        self.lambda_lf_pos = nn.Parameter(torch.full((self.num_levels,), -1.0, dtype=torch.float32))
        self.lambda_lf_pos._no_weight_decay = True
        self.theta_lf = nn.Parameter(torch.full((self.num_levels,), -1.0, dtype=torch.float32))
        self.theta_lf._no_weight_decay = True

        # Stage 3B (Fix 3): HF InstanceNorm local contrast + Dual-Text Dynamic DWConv + 1-hop subband kill-switch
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
        # Fix 3: higher initial leverage (-0.5 -> ~0.245) so hard-clutter suppression gets strong gradient
        self.theta_hf_neg = nn.Parameter(torch.full((self.num_levels,), -0.5, dtype=torch.float32))
        self.theta_hf_neg._no_weight_decay = True

        # Factorized 3-direction (LH/HL/HH) gate + direct 1-hop r_hard directional kill-switch + bounded residual
        self.hf_dir_gate = nn.ModuleList([nn.Conv2d(c, 3, kernel_size=1, bias=True) for c in self.dims])
        for mod in self.hf_dir_gate:
            nn.init.zeros_(mod.weight)
            nn.init.zeros_(mod.bias)
        self.hf_dir_sup = nn.ModuleList([nn.Conv2d(c, 3, kernel_size=1, bias=True) for c in self.dims])
        for mod in self.hf_dir_sup:
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)
            nn.init.constant_(mod.bias, -1.0)

        self.hf_chan_proj = nn.ModuleList([nn.Conv2d(c, c, kernel_size=1, bias=False) for c in self.dims])
        self.hf_sub_res = nn.ModuleList([
            nn.Conv2d(c, 3 * c, kernel_size=1, groups=c, bias=True)
            for c in self.dims
        ])
        for mod in self.hf_sub_res:
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)
            nn.init.zeros_(mod.bias)
        self.gamma_hf_res = nn.Parameter(torch.full((self.num_levels,), 0.15, dtype=torch.float32))
        self.gamma_hf_res._no_weight_decay = True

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
        f5: torch.Tensor = None,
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
            # Fix 2: Inject full-image Bottleneck F_V^5 into L^4 (both at H/16 x W/16)
            if self.bot_proj is not None and f5 is not None:
                f5_aligned = f5
                if f5_aligned.shape[-2:] != L_fused[-1].shape[-2:]:
                    f5_aligned = F.interpolate(f5_aligned, size=L_fused[-1].shape[-2:], mode="nearest")
                L_fused[-1] = L_fused[-1] + torch.tanh(self.alpha_bot) * self.bot_proj(f5_aligned)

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

            # Stage 3A (Fix 1): Shielded Dual-Text LF Modulation
            gb_bg = self.lf_film[k](z_bg)
            gamma_bg, beta_bg = gb_bg.chunk(2, dim=-1)
            l_bg_film = (
                L_fused[k] * (1.0 + 0.5 * torch.tanh(gamma_bg)[:, :, None, None])
                + 0.1 * beta_bg[:, :, None, None]
            )
            m_sup_l = torch.sigmoid(self.lf_spatial_sup[k](l_bg_film))

            gb_tar = self.lf_tar_film[k](z_tar)
            gamma_tar, beta_tar = gb_tar.chunk(2, dim=-1)
            l_tar_film = (
                L_fused[k] * (1.0 + 0.5 * torch.tanh(gamma_tar)[:, :, None, None])
                + 0.1 * beta_tar[:, :, None, None]
            )
            g_tar_l = torch.sigmoid(self.lf_spatial_tar[k](l_tar_film))

            pos_l = 0.5 * F.softplus(self.lambda_lf_pos[k])
            rho_l = self.rho_lf_max * torch.sigmoid(self.theta_lf[k])
            # Target-core shield (1 - g_tar_l) protects >100px target interiors from background attenuation
            L_hat = L_fused[k] * (1.0 + pos_l * g_tar_l - rho_l * (1.0 - g_tar_l) * m_sup_l)

            # Stage 3B (Fix 3): HF InstanceNorm local contrast + dual-text dynamic DWConv
            h_in = self.hf_norm[k](h_ctx)
            r_tar, r_hard = self.hf_dyn[k](h_in, z_tar, z_hard)
            g_pos = torch.sigmoid(self.hf_gate_tar[k](r_tar))
            g_neg = torch.sigmoid(self.hf_gate_hard[k](r_hard))
            pos_s = F.softplus(self.lambda_hf_pos[k])
            neg_s = self.rho_hf_max * torch.sigmoid(self.theta_hf_neg[k])
            h_mod = h_in * (1.0 + pos_s * g_pos - neg_s * g_neg)

            # Direct 1-hop directional subband suppression from r_hard + bounded residual
            g_dir = 2.0 * torch.sigmoid(self.hf_dir_gate[k](h_mod))         # [B, 3, h, w]
            g_dir_sup = torch.sigmoid(self.hf_dir_sup[k](r_hard))           # [B, 3, h, w]
            g_eff = g_dir * (1.0 - neg_s * g_dir_sup)                       # [B, 3, h, w]

            B, C, h, w = h_mod.shape
            res_scale = torch.tanh(self.gamma_hf_res[k])
            h_res = res_scale * self.hf_sub_res[k](self.hf_chan_proj[k](h_mod)).reshape(B, C, 3, h, w)
            lh, hl, hh = H_tri_list[k]
            lh_hat = lh * g_eff[:, 0:1] + h_res[:, :, 0]
            hl_hat = hl * g_eff[:, 1:2] + h_res[:, :, 1]
            hh_hat = hh * g_eff[:, 2:3] + h_res[:, :, 2]

            # Stage 4: Lossless 2D Haar IDWT + full-res zero-init channel refine
            rec = haar_idwt2d(L_hat, lh_hat, hl_hat, hh_hat, hw_list[k])
            out = rec + torch.tanh(self.beta_ref[k]) * self.refine[k](rec)
            outputs.append(out)

        return outputs
