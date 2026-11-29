import torch
from torch import nn
from torch.nn import functional as F


class BackgroundSpatialGate(nn.Module):
    """Match a clutter phrase to each position and softly attenuate that skip."""

    def __init__(self, visual_dim, text_dim=512, match_dim=32):
        super().__init__()
        self.visual_projection = nn.Conv2d(visual_dim, match_dim, kernel_size=1)
        self.text_projection = nn.Linear(text_dim, match_dim)
        self.bias = nn.Parameter(torch.tensor(-3.0))

    def forward(self, features, phrase, phrase_present=None):
        visual = F.normalize(self.visual_projection(features), dim=1)
        query = F.normalize(self.text_projection(phrase), dim=1)
        match = (visual * query[:, :, None, None]).sum(dim=1, keepdim=True)
        clutter_map = torch.sigmoid(4.0 * match + self.bias)
        if phrase_present is not None:
            clutter_map = clutter_map * phrase_present.reshape(-1, 1, 1, 1)

        # Keep at least half of the original skip at every position.
        return features * (1.0 - 0.5 * clutter_map), clutter_map
