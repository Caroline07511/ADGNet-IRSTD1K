"""Cross-Scale Dual-Text Isomorphic Fusion v5 (CSDF v5 — Full 4-CLIP Text Utilization).

Directly resolves every causal text-utilization bottleneck exposed by our V15 (CSDF v4)
counterfactual audit while staying leaner than V6 (~4.54M vs 4.67M) with zero extra spatial convs:

  1. Text-Routed BiScaleVisualFusion (unlocks F_bg^eos_enh on initial 4 visual features):
       - Counterfactual audit proved F_bg^eos_enh is the strongest dynamic semantic driver
         (-4.88% mIoU / +21.79 Fa when replaced by mean), yet v2-v4 BiScale was text-blind.
       - v5 adds a lightweight zero-centered text router (512->16->6) from F_bg^eos_enh that
         dynamically adjusts Top-Down bilinear smoothing vs Bottom-Up Max/Avg peak transfer
         per scene (complex bright clutter -> stronger TD; clean sky -> stronger BU).

  2. Anti-Collapse Centered F_bg^word + Decoupled Generic BG + Clutter Value (V-) Subtraction:
       - Audit revealed raw CLIP F_bg^word sits in an anisotropic cone (cross-img cos=0.850),
         which v4's shared_k + L_align collapsed to 0.975 (shuffle F_bg^word in TL had 0 effect)
         while discarding F_bg^word's Value completely.
       - v5 removes the frozen CLIP cone via a training-only EMA buffer bg_word_mean (dropping
         forest-vs-sea cosine from 0.771 -> ~0.00 with zero test leakage), offloads generic dark
         background to an explicit learnable prototype p_bg_generic per level, enforces batch
         decorrelation L_decorr on k_neg_s, and utilizes F_bg^word Value (V-) for channel-specific
         spatial clutter subtraction:
             lang_feat = tanh(lang_out(alpha+ V+)) * P_tar - beta * tanh(clut_out(alpha- V-)) * M_word.

  3. Scene-Conditioned Target Prompt Modulation (activates F_tar^eos + F_tar^word):
       - Audit showed static F_tar^word added +2.2~4.3 Fa vs single F_tar^eos.
       - v5 prepends F_tar^eos as an explicit target anchor token [F_tar^eos, F_tar^word] and
         modulates target keys/values via bounded FiLM conditioned on F_bg^eos_enh so target
         prototypes adapt away from each image's specific background clutter.

  4. Large-Target-Safe Alignment Supervision (fixes XDU997 interior split in v4 ep99):
       - Self-normalized hard-positive weighting (1 + 3*(1-p_tar)^2) protects dim large-target
         interiors, paired with gentler OHEM Top-K=(64,32,16,8), weight=0.06, and L_decorr.

All 4 CLIP outputs utilized across routing, BS, TL Keys, and TL Values; 100% CUDA deterministic.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class TextRoutedBiScaleFusion(nn.Module):
    """Low-DoF text-routed bidirectional 4-level visual fusion (bilinear TD + mixed Max/Avg BU)."""

    def __init__(self, dims=(16, 32, 64, 128), text_dim: int = 512, init_alpha: float = 0.15):
        super().__init__()
        self.dims = tuple(int(c) for c in dims)
        self.num_levels = len(self.dims)
        n_edges = self.num_levels - 1

        self.td_projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.dims[k + 1], self.dims[k], kernel_size=1, bias=False),
                nn.BatchNorm2d(self.dims[k], momentum=0.1),
                nn.GELU(),
            )
            for k in range(n_edges)
        ])
        self.alpha_td = nn.Parameter(torch.full((n_edges,), float(init_alpha), dtype=torch.float32))
        self.alpha_td._no_weight_decay = True

        self.bu_projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.dims[k - 1], self.dims[k], kernel_size=1, bias=False),
                nn.BatchNorm2d(self.dims[k], momentum=0.1),
                nn.GELU(),
            )
            for k in range(1, self.num_levels)
        ])
        self.alpha_bu = nn.Parameter(torch.full((n_edges,), float(init_alpha), dtype=torch.float32))
        self.alpha_bu._no_weight_decay = True

        # Scene-adaptive cross-scale router driven by F_bg^eos_enh (zero spatial DoF)
        self.route_mlp = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, 16),
            nn.GELU(),
            nn.Linear(16, 2 * n_edges),
        )
        nn.init.normal_(self.route_mlp[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.route_mlp[-1].bias)

    def forward(self, feats, bg_eos_enh: torch.Tensor):
        if len(feats) != self.num_levels:
            raise ValueError(f"TextRoutedBiScaleFusion expects {self.num_levels} features, got {len(feats)}")

        n_edges = self.num_levels - 1
        delta = 0.25 * torch.tanh(self.route_mlp(bg_eos_enh))  # [B, 2 * n_edges]
        a_td = torch.tanh(self.alpha_td[None, :] + delta[:, :n_edges])  # [B, n_edges]
        a_bu = torch.tanh(self.alpha_bu[None, :] + delta[:, n_edges:])  # [B, n_edges]

        # 1. Top-Down smooth semantic propagation (Lv4 -> Lv3 -> Lv2 -> Lv1)
        td = list(feats)
        for k in reversed(range(n_edges)):
            proj = self.td_projs[k](td[k + 1])
            up = F.interpolate(proj, size=td[k].shape[-2:], mode="bilinear", align_corners=False)
            td[k] = td[k] + a_td[:, k, None, None, None] * up

        # 2. Bottom-Up balanced peak+smooth propagation (Lv1 -> Lv2 -> Lv3 -> Lv4)
        bu = list(td)
        for k in range(1, self.num_levels):
            prev = bu[k - 1]
            th, tw = bu[k].shape[-2:]
            if prev.shape[-2] == th * 2 and prev.shape[-1] == tw * 2:
                down = 0.5 * F.max_pool2d(prev, kernel_size=2, stride=2) + 0.5 * F.avg_pool2d(prev, kernel_size=2, stride=2)
            else:
                down = F.interpolate(prev, size=(th, tw), mode="bilinear", align_corners=False)
            bu[k] = bu[k] + a_bu[:, k - 1, None, None, None] * self.bu_projs[k - 1](down)

        return bu


class DecoupledDualWordTL(nn.Module):
    """3-way competitive target-vs-(generic BG + centered dynamic clutter words) TL with V- subtraction."""

    def __init__(
        self,
        visual_dim: int,
        text_latent: int = 32,
        init_scale: float = 4.0,
        max_scale: float = 20.0,
        init_bias: float = -1.0,
    ):
        super().__init__()
        self.visual_dim = int(visual_dim)
        self.max_scale = float(max_scale)
        self.sqrt_c = math.sqrt(float(visual_dim))

        self.vis_project = nn.Sequential(
            nn.Conv2d(visual_dim, visual_dim, kernel_size=1, bias=True),
            nn.GELU(),
        )
        self.q_proj = nn.Sequential(
            nn.Conv2d(visual_dim, visual_dim, kernel_size=1, bias=True),
            nn.InstanceNorm2d(visual_dim, affine=False),
        )

        # Metric-aligned Key projection (shared for T+ and T-) + separate Value projections (V+ and V-)
        self.k_proj = nn.Linear(text_latent, visual_dim, bias=False)
        self.v_pos_proj = nn.Linear(text_latent, visual_dim, bias=True)
        self.v_neg_proj = nn.Linear(text_latent, visual_dim, bias=True)

        # Explicit learnable generic background prototype (frees F_bg^word from dark-sky collapse)
        self.p_bg_generic = nn.Parameter(torch.randn(1, 1, visual_dim, dtype=torch.float32) * (1.0 / self.sqrt_c))
        self.p_bg_generic._no_weight_decay = True

        self.log_scale = nn.Parameter(torch.tensor(math.log(float(init_scale)), dtype=torch.float32))
        self.log_scale._no_weight_decay = True
        self.bg_bias = nn.Parameter(torch.tensor(float(init_bias), dtype=torch.float32))
        self.bg_bias._no_weight_decay = True
        self.clut_bias = nn.Parameter(torch.tensor(float(init_bias), dtype=torch.float32))
        self.clut_bias._no_weight_decay = True
        self.beta_clut = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))
        self.beta_clut._no_weight_decay = True

        self.lang_out = nn.Sequential(
            nn.Conv2d(visual_dim, visual_dim, kernel_size=1, bias=True),
            nn.InstanceNorm2d(visual_dim, affine=False),
        )
        self.clut_out = nn.Sequential(
            nn.Conv2d(visual_dim, visual_dim, kernel_size=1, bias=True),
            nn.InstanceNorm2d(visual_dim, affine=False),
        )
        self.project_mm = nn.Sequential(
            nn.Conv2d(visual_dim, visual_dim, kernel_size=1, bias=True),
            nn.GELU(),
        )

    def forward(
        self,
        x: torch.Tensor,
        k_pos_s: torch.Tensor,
        v_pos_s: torch.Tensor,
        mask_pos: torch.Tensor,
        log_n_pos: torch.Tensor,
        k_neg_s: torch.Tensor,
        v_neg_s: torch.Tensor,
        mask_neg: torch.Tensor,
        log_n_neg: torch.Tensor,
    ):
        B, C, H, W = x.shape
        vis = self.vis_project(x)
        q = self.q_proj(x)
        q_flat = q.flatten(2).transpose(1, 2)  # [B, HW, C]

        # Soft-bounded cosine query norm: ||q_bounded||_2 < 1 strictly, calm on dark bg
        q_norm = torch.linalg.vector_norm(q_flat, ord=2, dim=-1, keepdim=True)
        q_bounded = q_flat / (q_norm + self.sqrt_c)

        k_pos = F.normalize(self.k_proj(k_pos_s), p=2, dim=-1, eps=1e-6)  # [B, 1+L_fg, C]
        k_neg = F.normalize(self.k_proj(k_neg_s), p=2, dim=-1, eps=1e-6)  # [B, L_bg, C]
        k_bg_gen = F.normalize(self.p_bg_generic, p=2, dim=-1, eps=1e-6)  # [1, 1, C]

        v_pos = self.v_pos_proj(v_pos_s)  # [B, 1+L_fg, C]
        v_neg = self.v_neg_proj(v_neg_s)  # [B, L_bg, C]

        scale = self.log_scale.exp().clamp(min=0.5, max=self.max_scale)

        # 1. Target tokens T+
        sim_pos = torch.bmm(q_bounded, k_pos.transpose(1, 2)) * scale
        logits_pos = (sim_pos - log_n_pos).masked_fill(mask_pos[:, None, :] <= 0.0, -1e4)
        log_z_pos = torch.logsumexp(logits_pos, dim=-1, keepdim=True)  # [B, HW, 1]

        # 2. Generic dark-background prototype p_bg_generic
        logit_bg_gen = torch.matmul(q_bounded, k_bg_gen.transpose(1, 2)) * scale + self.bg_bias  # [B, HW, 1]

        # 3. Centered per-image dynamic clutter words T- (F_bg^word)
        sim_clut = torch.bmm(q_bounded, k_neg.transpose(1, 2)) * scale
        logits_clut = (sim_clut - log_n_neg + self.clut_bias).masked_fill(mask_neg[:, None, :] <= 0.0, -1e4)
        log_z_clut = torch.logsumexp(logits_clut, dim=-1, keepdim=True)  # [B, HW, 1]

        # Joint negative log-partition (balanced against neutral baseline with -log(2))
        log_z_neg = torch.logaddexp(logit_bg_gen, log_z_clut) - math.log(2.0)

        logit_tar_flat = log_z_pos - log_z_neg
        p_tar_flat = torch.sigmoid(logit_tar_flat)
        m_bg_flat = torch.sigmoid(-logit_tar_flat)
        # Specific clutter-word match probability (drives channel-specific V- subtraction)
        m_word_flat = torch.sigmoid(log_z_clut - log_z_pos)

        alpha_pos = F.softmax(logits_pos, dim=-1)
        lang_pos = torch.bmm(alpha_pos, v_pos).transpose(1, 2).reshape(B, C, H, W)

        alpha_clut = F.softmax(logits_clut, dim=-1)
        lang_clut = torch.bmm(alpha_clut, v_neg).transpose(1, 2).reshape(B, C, H, W)

        p_tar_map = p_tar_flat.transpose(1, 2).reshape(B, 1, H, W)
        m_bg_map = m_bg_flat.transpose(1, 2).reshape(B, 1, H, W)
        m_word_map = m_word_flat.transpose(1, 2).reshape(B, 1, H, W)
        logit_tar_map = logit_tar_flat.transpose(1, 2).reshape(B, 1, H, W)

        beta = 0.5 * torch.sigmoid(self.beta_clut)
        lang_feat = (
            torch.tanh(self.lang_out(lang_pos)) * p_tar_map
            - beta * torch.tanh(self.clut_out(lang_clut)) * m_word_map
        )
        tl_out = self.project_mm(vis * lang_feat)
        return tl_out, m_bg_map, logit_tar_map


class CleanBackgroundBranch(nn.Module):
    """Full-rank 512->C->C channel background suppression on Scheme C's F_bg^eos_enh."""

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
    """Isomorphic replacement for AFA with unlocked channel floor + active spatial clutter gate."""

    def __init__(self, dim: int, init_theta_sup: float = -0.5, init_theta_clut: float = -0.8):
        super().__init__()
        half = dim // 2
        self.conv1 = nn.Conv2d(dim, half, kernel_size=1)
        self.conv2 = nn.Conv2d(dim, half, kernel_size=1)
        self.conv_squeeze = nn.Conv2d(2, 2, kernel_size=7, padding=3)
        self.conv_out = nn.Conv2d(half, dim, kernel_size=1)

        self.theta_sup = nn.Parameter(torch.tensor(float(init_theta_sup), dtype=torch.float32))
        self.theta_sup._no_weight_decay = True

        self.theta_clut = nn.Parameter(torch.tensor(float(init_theta_clut), dtype=torch.float32))
        self.theta_clut._no_weight_decay = True

    def forward(
        self,
        x_anchor: torch.Tensor,
        bs_feat: torch.Tensor,
        tl_feat: torch.Tensor,
        gate_bg: torch.Tensor,
        m_clutter: torch.Tensor,
    ) -> torch.Tensor:
        a1 = self.conv1(bs_feat)
        a2 = self.conv2(tl_feat)
        cat = torch.cat([a1, a2], dim=1)
        avg_attn = torch.mean(cat, dim=1, keepdim=True)
        max_attn, _ = torch.max(cat, dim=1, keepdim=True)
        sig = torch.sigmoid(self.conv_squeeze(torch.cat([avg_attn, max_attn], dim=1)))
        fused = a1 * sig[:, 0:1] + a2 * sig[:, 1:2]
        a_f = torch.sigmoid(self.conv_out(fused))

        eta = 0.85 * torch.sigmoid(self.theta_sup)
        floor = 1.0 - eta * (1.0 - gate_bg)

        lam = 0.90 * torch.sigmoid(self.theta_clut)
        spatial_keep = 1.0 - lam * m_clutter

        return x_anchor * (floor + a_f) * spatial_keep


class CSDF_Bridge(nn.Module):
    """Unified 4-scale Cross-Scale Dual-Text Isomorphic Fusion v5 replacing 4x (ADBI + AFA)."""

    def __init__(
        self,
        dims=(16, 32, 64, 128),
        text_dim: int = 512,
        text_latent: int = 32,
        enable_cross_scale: bool = True,
    ):
        super().__init__()
        self.dims = tuple(int(c) for c in dims)
        self.num_levels = len(self.dims)
        self.enable_cross_scale = bool(enable_cross_scale)

        self.cross_scale = (
            TextRoutedBiScaleFusion(self.dims, text_dim=text_dim)
            if self.enable_cross_scale
            else None
        )

        # Training-only EMA buffer removing frozen CLIP F_bg^word anisotropic common cone
        self.register_buffer("bg_word_mean", torch.zeros(text_dim, dtype=torch.float32))
        self.register_buffer("bg_word_mean_inited", torch.tensor(0, dtype=torch.long))

        # Shared 512->d_t semantic projections (Keys shared for metric alignment; dedicated V+ and V-)
        self.shared_k = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, text_latent, bias=False),
        )
        self.shared_v_pos = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, text_latent, bias=True),
        )
        self.shared_v_neg = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, text_latent, bias=True),
        )

        # Scene-conditioned FiLM adapting static target tokens [F_tar^eos, F_tar^word] per scene
        self.tar_scene_film = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, text_latent),
            nn.GELU(),
            nn.Linear(text_latent, 4 * text_latent),
        )
        nn.init.normal_(self.tar_scene_film[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.tar_scene_film[-1].bias)

        self.tl_branches = nn.ModuleList([
            DecoupledDualWordTL(c, text_latent=text_latent)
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
        tar_word: torch.Tensor,
        tar_mask: torch.Tensor,
        tar_eos: torch.Tensor,
        bg_word: torch.Tensor,
        bg_mask: torch.Tensor,
        bg_eos_enh: torch.Tensor,
        *,
        return_aux: bool = False,
    ):
        if len(feats) != self.num_levels:
            raise ValueError(f"CSDF_Bridge expects {self.num_levels} features, got {len(feats)}")
        if tar_eos.dim() == 3:
            tar_eos = tar_eos.squeeze(1)
        if bg_eos_enh.dim() == 3:
            bg_eos_enh = bg_eos_enh.squeeze(1)
        if tar_mask.dim() == 3:
            tar_mask = tar_mask.squeeze(-1)
        if bg_mask.dim() == 3:
            bg_mask = bg_mask.squeeze(-1)

        # Prepend F_tar^eos as explicit target anchor token alongside F_tar^word
        tar_tokens = torch.cat([tar_eos.unsqueeze(1), tar_word], dim=1)  # [B, 1+L_fg, 512]
        ones_eos = torch.ones((tar_mask.shape[0], 1), device=tar_mask.device, dtype=tar_word.dtype)
        mask_pos = torch.cat([ones_eos, (tar_mask > 0).to(dtype=tar_word.dtype)], dim=1)
        mask_neg = (bg_mask > 0).to(dtype=bg_word.dtype)

        log_n_pos = torch.log(mask_pos.sum(dim=1).clamp(min=1.0))[:, None, None]
        log_n_neg = torch.log(mask_neg.sum(dim=1).clamp(min=1.0))[:, None, None]

        # Update training-only CLIP cone EMA mean from valid train clutter tokens (zero test leakage)
        if self.training:
            valid_sel = mask_neg > 0.5
            if valid_sel.any():
                batch_mean = bg_word.detach()[valid_sel].mean(dim=0)
                if int(self.bg_word_mean_inited.item()) == 0:
                    self.bg_word_mean.copy_(batch_mean)
                    self.bg_word_mean_inited.fill_(1)
                else:
                    self.bg_word_mean.mul_(0.9).add_(batch_mean, alpha=0.1)

        # Center F_bg^word (breaks 0.850 CLIP cone) + orthogonalize against u_tar
        bg_centered = bg_word - self.bg_word_mean[None, None, :]
        u_tar = F.normalize(tar_eos, p=2, dim=-1, eps=1e-6).unsqueeze(1)
        bg_clut = bg_centered - (bg_centered * u_tar).sum(dim=-1, keepdim=True) * u_tar

        # Scene-conditioned FiLM modulation of target prototypes from F_bg^eos_enh
        film = 0.30 * torch.tanh(self.tar_scene_film(bg_eos_enh))  # [B, 4*d_t]
        gk, bk, gv, bv = film.chunk(4, dim=-1)
        k_pos_s = self.shared_k(tar_tokens) * (1.0 + gk.unsqueeze(1)) + bk.unsqueeze(1)
        v_pos_s = self.shared_v_pos(tar_tokens) * (1.0 + gv.unsqueeze(1)) + bv.unsqueeze(1)

        # Centered dynamic clutter word keys and values
        k_neg_s = self.shared_k(bg_clut)
        v_neg_s = self.shared_v_neg(bg_clut)

        # Text-routed 4-scale initial visual fusion
        fused_vis = (
            self.cross_scale(feats, bg_eos_enh)
            if self.cross_scale is not None
            else list(feats)
        )

        outputs = []
        align_logits = []
        for k, x_k in enumerate(fused_vis):
            bs_k, gate_bg_k = self.bs_branches[k](x_k, bg_eos_enh)
            tl_k, m_bg_k, logit_tar_k = self.tl_branches[k](
                x_k,
                k_pos_s, v_pos_s, mask_pos, log_n_pos,
                k_neg_s, v_neg_s, mask_neg, log_n_neg,
            )
            out_k = self.fusions[k](x_k, bs_k, tl_k, gate_bg_k, m_bg_k)
            outputs.append(out_k)
            if return_aux:
                align_logits.append(logit_tar_k)

        if return_aux:
            mask_neg_f = mask_neg.unsqueeze(-1)
            k_neg_img = (k_neg_s * mask_neg_f).sum(dim=1) / mask_neg_f.sum(dim=1).clamp(min=1.0)
            k_neg_img = F.normalize(k_neg_img, p=2, dim=-1, eps=1e-6)
            return outputs, align_logits, k_neg_img
        return outputs
