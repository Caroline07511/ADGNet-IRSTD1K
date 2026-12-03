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


class SemanticOrthogonalDecoupler(nn.Module):
    """Scheme B: Pre-ADBI Dual-Text Semantic Orthogonal Decoupling.

    Activates ADGNet's two unused frozen-CLIP text representations (F_bg^word and F_tar^eos)
    in the text space before DualStreamFusion (ADBI + AFA), without softmax-length-1 degeneracy:

      1. Target-Orthogonal Background Word Purification (F_bg^word + F_tar^eos):
         Projects each valid DBP clutter token orthogonal to unit target anchor u_tar = L2Norm(F_tar^eos),
         then pools them by temperature-scaled geometric purity sin(theta_l) + standardized token score
         into a fine-grained pure-clutter vector F_bg^{word-pure} (guaranteed orthogonal to u_tar).
      2. Purified & Word-Enriched Background EOS (for BS Branch):
         F_bg^eos_out = F_bg^eos - lambda_bg * proj_{u_tar}(F_bg^eos) + gamma_bg * F_bg^{word-pure}.
      3. Background-Repelled Dynamic Target Words (for TL Branch):
         Builds an exact 2D orthonormal pure-background basis {e1, e2} in u_tar^perp from
         (F_bg^eos_orth, F_bg^{word-pure}), and repels each FTP word token F_tar^word_i away from
         span(e1, e2). This turns the previously static FTP into an image-adaptive, background-orthogonal
         target query while leaving the target prototype direction u_tar untouched.

    All four gating scalars use tanh(raw) initialized at 0.0 (exact bit-for-bit baseline identity at step 0,
    unit gradient at 0, and bounded in [-1, 1]).
    """

    def __init__(self, text_dim=512, token_tau=0.2, eps=1e-6):
        super().__init__()
        if token_tau <= 0:
            raise ValueError(f"token_tau must be positive, got {token_tau}")
        self.text_dim = int(text_dim)
        self.token_tau = float(token_tau)
        self.eps = float(eps)

        # Lightweight token scorer initialized to zero so step-0 pooling uses pure geometric sin(theta_l).
        # Applied on non-affine LayerNorm(bg_seq_orth) (unit coordinate variance) so gradients stay
        # well above AdamW's eps=1e-8 floor; bias=False because softmax over tokens is shift-invariant.
        self.bg_token_scorer = nn.Linear(self.text_dim, 1, bias=False)
        nn.init.zeros_(self.bg_token_scorer.weight)

        # Bounded tanh gates initialized at 0.0 -> exact baseline identity at initialization.
        self.raw_lambda_bg = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.raw_gamma_bg = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.raw_lambda_tar_scene = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.raw_lambda_tar_clutter = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        for p in (
            self.raw_lambda_bg,
            self.raw_gamma_bg,
            self.raw_lambda_tar_scene,
            self.raw_lambda_tar_clutter,
        ):
            p._no_weight_decay = True

    def forward(
        self,
        fg_seq,
        l_mask_fg,
        fg_eot,
        bg_seq,
        bg_token_mask,
        bg_eot,
        return_details=False,
    ):
        """
        Args:
            fg_seq: F_tar^word [B, L_fg, 512]
            l_mask_fg: [B, L_fg] (or [B, L_fg, 1]) attention mask for FTP
            fg_eot: F_tar^eos [B, 512] (or [B, 1, 512])
            bg_seq: F_bg^word [B, L_bg, 512]
            bg_token_mask: [B, L_bg] float/bool mask for DBP clutter/content tokens
            bg_eot: F_bg^eos [B, 512] (or [B, 1, 512])

        Returns:
            fg_seq_out: Background-repelled dynamic F_tar^word [B, L_fg, 512]
            bg_eot_out: Target-orthogonal & word-enriched F_bg^eos [B, 512]
        """
        if fg_eot.dim() == 3:
            fg_eot = fg_eot.squeeze(1)
        if bg_eot.dim() == 3:
            bg_eot = bg_eot.squeeze(1)
        if l_mask_fg.dim() == 3:
            l_mask_fg = l_mask_fg.squeeze(-1)
        if bg_token_mask.dim() == 3:
            bg_token_mask = bg_token_mask.squeeze(-1)

        dtype = fg_seq.dtype

        # 1. Unit target semantic anchor u_tar from F_tar^eos
        u_tar = F.normalize(fg_eot, dim=-1, eps=self.eps)  # [B, 512]

        # 2. Orthogonalize DBP word tokens against u_tar & pool pure-clutter word summary
        proj_word_tar = (bg_seq * u_tar.unsqueeze(1)).sum(dim=-1, keepdim=True) * u_tar.unsqueeze(1)
        bg_seq_orth = bg_seq - proj_word_tar  # [B, L_bg, 512], orthogonal to u_tar

        # Geometric orthogonality purity sin(theta_l) in [0, 1]
        bg_word_norm = bg_seq.norm(dim=-1).clamp_min(self.eps)
        bg_orth_norm = bg_seq_orth.norm(dim=-1)
        purity = (bg_orth_norm / bg_word_norm).clamp(0.0, 1.0)  # [B, L_bg]

        # Non-parametric LayerNorm keeps unit coordinate variance (~1.0) for healthy Linear gradients
        bg_seq_orth_std = F.layer_norm(bg_seq_orth, (self.text_dim,), eps=self.eps)
        token_scores = (purity + self.bg_token_scorer(bg_seq_orth_std).squeeze(-1)) / self.token_tau

        mask_bool = bg_token_mask > 0.5  # [B, L_bg]
        has_valid_bg = mask_bool.any(dim=1)  # [B]
        safe_mask = mask_bool.clone()
        if not bool(has_valid_bg.all()):
            safe_mask[~has_valid_bg, 0] = True

        token_logits = token_scores.masked_fill(~safe_mask, -1e4)
        alpha = F.softmax(token_logits, dim=-1) * mask_bool.to(dtype)  # [B, L_bg]
        bg_word_pure = (alpha.unsqueeze(-1) * bg_seq_orth).sum(dim=1)  # [B, 512], orthogonal to u_tar

        # 3. Target-orthogonal global DBP & word-enriched BS Branch input
        proj_bg_tar = (bg_eot * u_tar).sum(dim=-1, keepdim=True) * u_tar
        bg_eot_orth = bg_eot - proj_bg_tar  # [B, 512], orthogonal to u_tar

        lambda_bg = torch.tanh(self.raw_lambda_bg)
        gamma_bg = torch.tanh(self.raw_gamma_bg)
        bg_eot_out = bg_eot - lambda_bg * proj_bg_tar + gamma_bg * bg_word_pure

        # 4. Exact 2D orthonormal pure-background subspace {e1, e2} inside u_tar^perp
        e1_norm = bg_eot_orth.norm(dim=-1, keepdim=True)
        e1 = torch.where(e1_norm > 1e-5, bg_eot_orth / e1_norm.clamp_min(self.eps), torch.zeros_like(bg_eot_orth))

        e2_raw = bg_word_pure - (bg_word_pure * e1).sum(dim=-1, keepdim=True) * e1
        e2_norm = e2_raw.norm(dim=-1, keepdim=True)
        e2 = torch.where(e2_norm > 1e-5, e2_raw / e2_norm.clamp_min(self.eps), torch.zeros_like(e2_raw))
        e2 = e2 * has_valid_bg.to(dtype).unsqueeze(-1)

        # 5. Background-repelled dynamic FTP word features for TL Branch
        proj_fg_e1 = (fg_seq * e1.unsqueeze(1)).sum(dim=-1, keepdim=True) * e1.unsqueeze(1)
        proj_fg_e2 = (fg_seq * e2.unsqueeze(1)).sum(dim=-1, keepdim=True) * e2.unsqueeze(1)

        lambda_tar_scene = torch.tanh(self.raw_lambda_tar_scene)
        lambda_tar_clutter = torch.tanh(self.raw_lambda_tar_clutter)
        fg_valid = (l_mask_fg > 0).to(dtype).unsqueeze(-1)  # [B, L_fg, 1]

        fg_seq_out = fg_seq - fg_valid * (
            lambda_tar_scene * proj_fg_e1 + lambda_tar_clutter * proj_fg_e2
        )

        if return_details:
            return fg_seq_out, bg_eot_out, {
                "alpha": alpha,
                "bg_word_pure": bg_word_pure,
                "e1": e1,
                "e2": e2,
                "gates": {
                    "lambda_bg": float(lambda_bg.detach().item()),
                    "gamma_bg": float(gamma_bg.detach().item()),
                    "lambda_tar_scene": float(lambda_tar_scene.detach().item()),
                    "lambda_tar_clutter": float(lambda_tar_clutter.detach().item()),
                },
            }
        return fg_seq_out, bg_eot_out
