import math
import torch
from torch import nn
from torch.nn import functional as F


def build_bg_token_mask(
    text_ids_bg,
    l_mask_bg,
    *,
    scope="clutter",
    bos_token_id=49406,
    eos_token_id=49407,
    with_token_id=593,
    boilerplate_token_ids=(550, 14957, 2867, 593),
):
    """Build a [B, L] float mask selecting semantic background tokens from DBP.

    Args:
        text_ids_bg: [B, L] (or [B, 1, L]) token IDs from CLIPTokenizer.
        l_mask_bg: [B, L] (or [B, 1, L]) attention mask (1 for non-padding).
        scope:
            - "clutter": valid non-special tokens strictly after the first "with"
              token in "an infrared [S] image with [C]" (falls back to non-boilerplate
              valid tokens if "with" is absent or trailing).
            - "content": all valid non-special tokens excluding template boilerplate
              words ("an", "infrared", "image", "with"), keeping both [S] and [C].
            - "valid": all non-special tokens (excluding BOS/EOS/padding).
    """
    if text_ids_bg.dim() == 3:
        text_ids_bg = text_ids_bg.squeeze(1)
    if l_mask_bg.dim() == 3:
        l_mask_bg = l_mask_bg.squeeze(1)

    valid = (l_mask_bg > 0) & (text_ids_bg != bos_token_id) & (text_ids_bg != eos_token_id)

    if scope == "valid":
        selected = valid
    else:
        non_boiler = valid.clone()
        for tid in boilerplate_token_ids:
            if tid is not None:
                non_boiler = non_boiler & (text_ids_bg != int(tid))
        non_boiler = torch.where(non_boiler.any(dim=1, keepdim=True), non_boiler, valid)

        if scope == "content":
            selected = non_boiler
        elif scope == "clutter":
            B, L = text_ids_bg.shape
            pos = torch.arange(L, device=text_ids_bg.device).unsqueeze(0).expand(B, L)
            is_with = (text_ids_bg == int(with_token_id)) & valid
            first_with = torch.where(is_with, pos, torch.full_like(pos, L)).min(dim=1, keepdim=True).values
            after_with = valid & (pos > first_with)
            selected = torch.where(after_with.any(dim=1, keepdim=True), after_with, non_boiler)
        else:
            raise ValueError(f"Unsupported bg token scope: {scope}")

    return selected.to(dtype=torch.float32)


class HardClutterCrossAttn(nn.Module):
    """Scheme C: Target-Guided 3D Hard-Clutter Cross-Attention.

    Activates ADGNet's two unused frozen-CLIP outputs (F_tar^eos and F_bg^word) via a
    non-degenerate 3D Cross-Attention before the four DualStreamFusion (ADBI + AFA) blocks:

      1. Lift target sentence vector F_tar^eos [B, d] -> 3D Query q_3d [B, 1, d].
         Keep background word sequence F_bg^word [B, L_bg, d] as 3D Key / Value.
      2. Compute 3D Cross-Attention similarity in [B, 1, L_bg] with a symmetric,
         1-hop-differentiable CLIP-anchored metric (no chained zero-init vanishing):
           sim = (q_norm * (1 + w_dim)) @ k_norm^T + (W(LN(q)) @ W(LN(k))^T) / sqrt(d_h)
         At step 0, w_dim=0 and W has small init (std=0.01), preserving CLIP's native
         semantic ranking (e.g., "bright" > "dark"/"cloud") while keeping 1-hop gradients
         healthy for every parameter.
      3. Apply clutter-token mask & temperature-scaled softmax over L_bg background words
         (never degenerate since L_bg > 1), focusing attention on hard-clutter words most
         semantically confusable with the target.
      4. Aggregate F_bg^hard = alpha @ V in R^{B x 1 x d} -> [B, d].
         When orth_value=True (default), V removes the component parallel to u_tar = L2Norm(F_tar^eos)
         before aggregation so hard-clutter suppression cannot dim the true target direction.
      5. Zero-initialized bounded residual fusion into BS Branch global background vector:
         F_bg^eos_out = F_bg^eos + tanh(raw_gamma) * F_bg^hard
         (exact bit-for-bit baseline identity at initialization).
    """

    def __init__(
        self,
        text_dim=512,
        adapter_dim=32,
        init_scale=10.0,
        max_scale=50.0,
        orth_value=True,
        eps=1e-6,
    ):
        super().__init__()
        if adapter_dim < 0:
            raise ValueError(f"adapter_dim must be non-negative, got {adapter_dim}")
        if init_scale <= 0 or max_scale < 1.0:
            raise ValueError(f"Invalid attention scale bounds: init={init_scale}, max={max_scale}")

        self.text_dim = int(text_dim)
        self.adapter_dim = int(adapter_dim)
        self.max_scale = float(max_scale)
        self.orth_value = bool(orth_value)
        self.eps = float(eps)

        # Diagonal metric reweighting on the 512 CLIP axes (zero-init -> exact CLIP cosine at step 0)
        self.qk_dim_weight = nn.Parameter(torch.zeros(self.text_dim, dtype=torch.float32))

        # Shared single-layer low-rank cross-dimension projection (std=0.002 on LN inputs yields
        # ~0.002 step-0 logit std << 0.039 CLIP cosine signal, preserving CLIP ranking at step 0
        # while giving direct 1-hop gradients without double-zero vanishing).
        if self.adapter_dim > 0:
            self.qk_proj = nn.Linear(self.text_dim, self.adapter_dim, bias=False)
            nn.init.normal_(self.qk_proj.weight, mean=0.0, std=0.002)
            self.proj_scale = 1.0 / math.sqrt(self.adapter_dim)
        else:
            self.qk_proj = None
            self.proj_scale = 0.0

        # Learnable log-temperature (CLIP-style cosine scaling); init_scale=10.0 sharpens
        # IRSTD-1K within-sentence cosine std (~0.04) into clean hard-clutter focus.
        self.logit_scale = nn.Parameter(torch.tensor(math.log(float(init_scale)), dtype=torch.float32))
        self.logit_scale._no_weight_decay = True

        # Bounded tanh residual gate initialized at 0.0 -> exact baseline identity at step 0.
        self.raw_gamma = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.raw_gamma._no_weight_decay = True

    def forward(
        self,
        fg_eot,
        bg_seq,
        bg_token_mask,
        bg_eot,
        return_details=False,
    ):
        """
        Args:
            fg_eot: F_tar^eos [B, 512] or [B, 1, 512]
            bg_seq: F_bg^word [B, L_bg, 512]
            bg_token_mask: [B, L_bg] (or [B, L_bg, 1]) float/bool mask for valid background words
            bg_eot: F_bg^eos [B, 512] or [B, 1, 512]

        Returns:
            bg_eot_out: Hard-clutter-focused background global vector [B, 512]
        """
        if fg_eot.dim() == 2:
            q_3d = fg_eot.unsqueeze(1)  # [B, 1, 512]
        elif fg_eot.dim() == 3:
            q_3d = fg_eot
        else:
            raise ValueError(f"Expected fg_eot dim 2 or 3, got shape {tuple(fg_eot.shape)}")

        if bg_eot.dim() == 3:
            bg_eot = bg_eot.squeeze(1)
        if bg_token_mask.dim() == 3:
            bg_token_mask = bg_token_mask.squeeze(-1)

        dtype = bg_seq.dtype

        # 1. CLIP-anchored 3D cosine similarity + shared low-rank metric adaptation
        q_norm = F.normalize(q_3d, dim=-1, eps=self.eps)                     # [B, 1, 512]
        k_norm = F.normalize(bg_seq, dim=-1, eps=self.eps)                   # [B, L_bg, 512]

        dim_scale = (1.0 + self.qk_dim_weight).view(1, 1, self.text_dim)
        sim = torch.bmm(q_norm * dim_scale, k_norm.transpose(1, 2))          # [B, 1, L_bg]

        if self.qk_proj is not None:
            q_ln = F.layer_norm(q_3d, (self.text_dim,), eps=self.eps)        # [B, 1, 512]
            k_ln = F.layer_norm(bg_seq, (self.text_dim,), eps=self.eps)      # [B, L_bg, 512]
            q_sub = self.qk_proj(q_ln)                                       # [B, 1, d_h]
            k_sub = self.qk_proj(k_ln)                                       # [B, L_bg, d_h]
            sim = sim + torch.bmm(q_sub, k_sub.transpose(1, 2)) * self.proj_scale

        # 2. Non-degenerate 3D Cross-Attention over L_bg background words: [B, 1, L_bg]
        scale = self.logit_scale.exp().clamp(min=1.0, max=self.max_scale)
        attn_logits = sim * scale                                            # [B, 1, L_bg]

        mask_bool = bg_token_mask > 0.5                                      # [B, L_bg]
        has_valid_bg = mask_bool.any(dim=1)                                  # [B]
        safe_mask = mask_bool.clone()
        if not bool(has_valid_bg.all()):
            safe_mask[~has_valid_bg, 0] = True

        attn_logits = attn_logits.masked_fill(~safe_mask.unsqueeze(1), -1e4)
        attn_weights = F.softmax(attn_logits, dim=-1) * mask_bool.to(dtype).unsqueeze(1)  # [B, 1, L_bg]

        # 3. Value preparation & weighted aggregation: [B, 1, L_bg] x [B, L_bg, 512] -> [B, 1, 512]
        if self.orth_value:
            proj_v_tar = (bg_seq * q_norm).sum(dim=-1, keepdim=True) * q_norm
            v_3d = bg_seq - proj_v_tar
        else:
            v_3d = bg_seq

        bg_hard = torch.bmm(attn_weights, v_3d).squeeze(1)                   # [B, 512]

        # 4. Zero-init gated residual fusion into F_bg^eos for BS Branch
        gamma = torch.tanh(self.raw_gamma)
        bg_eot_out = bg_eot + gamma * bg_hard

        if return_details:
            return bg_eot_out, {
                "attn_weights": attn_weights.squeeze(1),
                "bg_hard": bg_hard,
                "gamma": float(gamma.detach().item()),
                "scale": float(scale.detach().item()),
            }
        return bg_eot_out
