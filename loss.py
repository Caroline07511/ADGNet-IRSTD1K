import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import *


class SoftIoULoss(nn.Module):
    def __init__(self):
        super(SoftIoULoss, self).__init__()

    def forward(self, preds, gt_masks):
        if isinstance(preds, list) or isinstance(preds, tuple):
            loss_total = 0
            for i in range(len(preds)):
                pred = preds[i]
                smooth = 1
                intersection = pred * gt_masks
                loss = (intersection.sum() + smooth) / (pred.sum() + gt_masks.sum() - intersection.sum() + smooth)
                loss = 1 - loss.mean()
                loss_total = loss_total + loss
            return loss_total / len(preds)
        else:
            pred = preds
            smooth = 1
            intersection = pred * gt_masks
            loss = (intersection.sum() + smooth) / (pred.sum() + gt_masks.sum() - intersection.sum() + smooth)
            loss = 1 - loss.mean()
            return loss


class WordPixelAlignLoss(nn.Module):
    """Cross-modal word-pixel competitive alignment loss (training-only, 0 inference overhead).

    Supervises each scale's CompetitiveDualTokenTL pre-sigmoid logit (logZ+ - logZ-) using:
      - Positive target pixels (max-pooled gt_k > 0.5, preserving 1px targets): push P_tar -> 1.
      - Top-K hardest background pixels per image (OHEM over gt_k <= 0.5): push M_clutter -> 1.
    Prevents sign inversion across scales and focuses gradient exclusively on hard bright clutter.
    """

    def __init__(self, ohem_ks=(128, 64, 32, 16)):
        super(WordPixelAlignLoss, self).__init__()
        self.ohem_ks = tuple(int(k) for k in ohem_ks)

    def forward(self, align_logits, gt_masks):
        gt_bin = (gt_masks > 0.5).to(dtype=align_logits[0].dtype)
        total = align_logits[0].new_tensor(0.0)
        n_levels = len(align_logits)

        for lvl, logit in enumerate(align_logits):
            _, _, Hk, Wk = logit.shape
            _, _, H, W = gt_bin.shape
            if Hk == H and Wk == W:
                gt_k = gt_bin
            elif H % Hk == 0 and W % Wk == 0:
                gt_k = F.max_pool2d(gt_bin, kernel_size=(H // Hk, W // Wk), stride=(H // Hk, W // Wk))
            else:
                gt_k = F.adaptive_max_pool2d(gt_bin, output_size=(Hk, Wk))

            pos_mask = (gt_k > 0.5).to(dtype=logit.dtype)
            pos_count = pos_mask.sum()

            # 1. Target positive alignment: force P_tar -> 1 (M_clutter -> 0) on every target pixel
            if pos_count.item() > 0:
                bce_pos = F.binary_cross_entropy_with_logits(
                    logit, torch.ones_like(logit), reduction="none"
                )
                l_pos = (bce_pos * pos_mask).sum() / pos_count
            else:
                l_pos = None

            # 2. OHEM Top-K hard-negative alignment: force M_clutter -> 1 on hardest clutter pixels
            flat_logit = logit.flatten(1)
            flat_pos = gt_k.flatten(1) > 0.5
            neg_scores = flat_logit.masked_fill(flat_pos, -1e4)
            k_cfg = self.ohem_ks[lvl] if lvl < len(self.ohem_ks) else self.ohem_ks[-1]
            k_eff = min(k_cfg, flat_logit.shape[1])
            hard_vals = torch.topk(neg_scores, k=k_eff, dim=1, largest=True, sorted=False).values
            valid_neg = (hard_vals > -1e3).to(dtype=logit.dtype)
            bce_neg = F.binary_cross_entropy_with_logits(
                hard_vals, torch.zeros_like(hard_vals), reduction="none"
            )
            l_neg = (bce_neg * valid_neg).sum() / valid_neg.sum().clamp(min=1.0)

            lvl_loss = 0.5 * (l_pos + l_neg) if l_pos is not None else l_neg
            total = total + lvl_loss

        return total / max(n_levels, 1)
