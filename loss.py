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
    """Large-target-safe word-pixel alignment + clutter-key anti-collapse loss (training-only).

    1. Self-normalized hard-positive BCE (weight in [1, 4]) protects dim large-target interiors
       (preventing XDU997 splitting while keeping L_pos balanced against L_neg).
    2. Gentler OHEM Top-K=(64,32,16,8) focuses negative gradients on hard bright clutter blobs.
    3. Cross-image decorrelation penalty L_decorr on scene-mean k_neg_s prevents F_bg^word
       from collapsing back into a static universal background vector.
    """

    def __init__(self, ohem_ks=(64, 32, 16, 8), decorr_weight: float = 0.25):
        super(WordPixelAlignLoss, self).__init__()
        self.ohem_ks = tuple(int(k) for k in ohem_ks)
        self.decorr_weight = float(decorr_weight)

    def forward(self, align_logits, gt_masks, k_neg_img=None):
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

            # 1. Hard-positive protected alignment (weight in [1.0, 4.0]: rescues dim large-target interiors)
            if pos_count.item() > 0:
                bce_pos = F.binary_cross_entropy_with_logits(
                    logit, torch.ones_like(logit), reduction="none"
                )
                p_tar_det = torch.sigmoid(logit).detach()
                hard_pos_w = 1.0 + 3.0 * (1.0 - p_tar_det).pow(2)
                l_pos = (bce_pos * hard_pos_w * pos_mask).sum() / pos_count
            else:
                l_pos = None

            # 2. Gentler OHEM Top-K hard-negative alignment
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

        loss = total / max(n_levels, 1)

        # 3. Anti-collapse decorrelation on per-image centered clutter keys across batch
        if k_neg_img is not None and k_neg_img.shape[0] > 1 and self.decorr_weight > 0.0:
            B_k = k_neg_img.shape[0]
            gram = torch.matmul(k_neg_img, k_neg_img.transpose(0, 1))
            eye = torch.eye(B_k, device=gram.device, dtype=gram.dtype)
            l_decorr = (gram.pow(2) * (1.0 - eye)).sum() / (B_k * (B_k - 1))
            loss = loss + self.decorr_weight * l_decorr

        return loss
