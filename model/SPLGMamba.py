"""SPLGMamba-v2 visual modules: scale-aligned, boundary-preserving, identity-initialized.

Key refinements over v1:
- BatchNorm2d replaces GroupNorm(1, C) in conv blocks to align with ADGNet's backbone.
- SmoothDetailRecalibration (SDR') uses Avg+Max dual-pool channel attention with
  hidden=max(C//4, 8) and a zero-initialized outer residual (alpha=0) for exact
  identity initialization.
- LocalGlobalMamba splits (s, z) via in_proj, runs full-map 3x3 DWConv+SiLU on s
  BEFORE window partitioning (preserving cross-window IR target continuity),
  enforces dt_rank >= 4, removes the redundant 2x FFN, and adds DropPath.
- GatedCrossScaleFusion (GCSF') projects coarse Top via 1x1 conv for [L, Proj(T)]
  gating, avoids redundant upsampling, and uses a zero-initialized learnable scale
  gamma=0 for exact identity initialization while external concat keeps unprojected T.
- SSM core parameters (A_log, D, dt_proj_bias) and residual scales are tagged with
  ``_no_weight_decay = True`` for AdamW parameter grouping.
"""

import math
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F


def _mark_no_weight_decay(*params):
    for param in params:
        param._no_weight_decay = True


def _conv_norm_act(in_channels, out_channels, kernel_size=3):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size,
                  padding=kernel_size // 2, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(),
    )


class DropPath(nn.Module):
    """Stochastic depth per sample for residual branches."""

    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * random_tensor


class DualPoolChannelAttention(nn.Module):
    """Avg+Max channel attention that preserves tiny high-contrast IR targets."""

    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 8)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.SiLU(),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

    def forward(self, x):
        # Use mean/max reductions instead of adaptive_max_pool2d for strict
        # CUDA compatibility with torch.use_deterministic_algorithms(True).
        avg_out = self.mlp(x.mean(dim=(-2, -1), keepdim=True))
        max_out = self.mlp(x.flatten(2).max(dim=2, keepdim=True)[0].unsqueeze(-1))
        return torch.sigmoid(avg_out + max_out)


class SmoothDetailRecalibration(nn.Module):
    """Smooth/detail recalibration with BN, dual-pool CA, and zero-init outer residual."""

    def __init__(self, channels):
        super().__init__()
        self.smooth = _conv_norm_act(channels, channels)
        self.detail = _conv_norm_act(channels, channels)
        self.fuse = _conv_norm_act(2 * channels, channels, kernel_size=1)
        self.channel_attention = DualPoolChannelAttention(channels)
        self.refine = _conv_norm_act(channels, channels)
        self.res_scale = nn.Parameter(torch.zeros(1, channels, 1, 1))
        _mark_no_weight_decay(self.res_scale)

    def forward(self, x):
        lowpass = F.avg_pool2d(x, 2, stride=2, ceil_mode=True,
                               count_include_pad=False)
        lowpass = F.interpolate(lowpass, size=x.shape[-2:], mode="bilinear",
                                align_corners=False)
        smooth = self.smooth(lowpass)
        detail = self.detail(x - lowpass)
        fused = self.fuse(torch.cat((smooth, detail), dim=1))
        out = self.refine(fused * self.channel_attention(fused))
        return x + self.res_scale * out


def selective_scan_torch(u, delta, A, B, C, D):
    """Reference selective scan with *positive* delta and real negative A.

    ``u, delta``: [batch, channels, length]; ``A``: [channels, state].
    ``B, C``: [batch, groups, state, length] (or one group without the
    groups axis); ``D``: [channels]. Each contiguous channel group shares
    its input-dependent B/C. The recurrence and its accumulation use fp32.
    No state is shared across batch items or independent local windows.
    """
    if B.ndim == 3:
        B = B.unsqueeze(1)
    if C.ndim == 3:
        C = C.unsqueeze(1)
    if u.ndim != 3 or delta.shape != u.shape:
        raise ValueError("u and delta must have equal [batch, channels, length] shapes")
    batch, channels, length = u.shape
    if B.ndim != 4 or C.shape != B.shape:
        raise ValueError("B and C must have equal [batch, groups, state, length] shapes")
    groups = B.shape[1]
    if (groups < 1 or channels % groups or B.shape[0] != batch
            or B.shape[-1] != length or A.shape != (channels, B.shape[2])
            or D.shape != (channels,) or length < 1):
        raise ValueError("Incompatible grouped selective-scan dimensions")
    dtype = u.dtype
    per_group, state_dim = channels // groups, A.shape[1]
    inputs = u.float().reshape(batch, groups, per_group, length)
    steps = delta.float().reshape(batch, groups, per_group, length)
    transition = A.float().reshape(groups, per_group, state_dim)
    skip = D.float().reshape(groups, per_group)
    B, C = B.float(), C.float()
    state = torch.zeros(batch, groups, per_group, state_dim,
                        device=u.device, dtype=torch.float32)
    outputs = []
    for index in range(length):
        dt = steps[..., index, None]
        signal = inputs[..., index]
        state = (torch.exp(dt * transition) * state
                 + dt * B[..., index].unsqueeze(2) * signal.unsqueeze(-1))
        outputs.append((state * C[..., index].unsqueeze(2)).sum(-1)
                       + skip * signal)
    return torch.stack(outputs, dim=-1).reshape(batch, channels, length).to(dtype)


@lru_cache(maxsize=1)
def _cuda_selective_scan():
    try:
        import selective_scan_cuda  # noqa: F401: verify the optional binary exists
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "CUDA SPLGMamba requires a matching mamba-ssm selective-scan "
            "extension. In the existing Linux/CUDA training environment run: "
            "MAMBA_KEEP_CUDA_BUILD=TRUE python -m pip install --no-build-isolation "
            "-r requirements-mamba.txt. Use backend='torch' only for small reference checks."
        ) from exc
    return selective_scan_fn


def _deterministic_replicate_pad(x, pad_h, pad_w):
    if pad_h == 0 and pad_w == 0:
        return x
    padded = x
    if pad_w > 0:
        padded = torch.cat((padded, padded[..., -1:].expand(*padded.shape[:-1], pad_w)), dim=-1)
    if pad_h > 0:
        padded = torch.cat((padded, padded[..., -1:, :].expand(*padded.shape[:-2], pad_h, padded.shape[-1])), dim=-2)
    return padded


def window_partition(x, window_size):
    """Partition NCHW into independent windows; return windows and crop metadata."""
    batch, channels, height, width = x.shape
    pad_h = (-height) % window_size
    pad_w = (-width) % window_size
    # Replication avoids introducing an artificial dark frame at image borders
    # while staying compatible with torch.use_deterministic_algorithms(True).
    padded = _deterministic_replicate_pad(x, pad_h, pad_w)
    padded_h, padded_w = padded.shape[-2:]
    windows = (padded.reshape(batch, channels, padded_h // window_size,
                              window_size, padded_w // window_size, window_size)
               .permute(0, 2, 4, 1, 3, 5)
               .reshape(-1, channels, window_size, window_size))
    return windows, (batch, channels, height, width, padded_h, padded_w)


def window_reverse(windows, window_size, metadata):
    batch, channels, height, width, padded_h, padded_w = metadata
    merged = (windows.reshape(batch, padded_h // window_size,
                              padded_w // window_size, channels,
                              window_size, window_size)
              .permute(0, 3, 1, 4, 2, 5)
              .reshape(batch, channels, padded_h, padded_w))
    return merged[..., :height, :width].contiguous()


class LocalGlobalMamba(nn.Module):
    """Four-direction visual selective-state block, windowed or full-map.

    ``in_proj`` splits the normalized input into signal ``s`` and gate ``z``.
    A full-map 3x3 depthwise convolution + SiLU runs ONLY on ``s`` BEFORE
    window partitioning so local windows retain cross-boundary continuity.
    """

    def __init__(self, channels, local, window_size=8, d_state=8, expand=1,
                 drop_path=0.0, backend="auto"):
        super().__init__()
        if backend not in ("auto", "torch", "cuda"):
            raise ValueError("backend must be 'auto', 'torch', or 'cuda'")
        if min(channels, window_size, d_state, expand) < 1:
            raise ValueError("channels, window_size, d_state, and expand must be positive")
        self.local = local
        self.window_size = window_size
        self.backend = backend
        self.inner = int(channels * expand)
        self.d_state = d_state
        self.dt_rank = max(math.ceil(channels / 16), 4)
        self.norm = nn.LayerNorm(channels)
        self.in_proj = nn.Conv2d(channels, 2 * self.inner, 1, bias=False)
        self.depthwise = nn.Conv2d(self.inner, self.inner, 3, padding=1,
                                   groups=self.inner)
        # Independent input-selective projections for each scan direction.
        self.x_proj_weight = nn.Parameter(torch.empty(
            4, self.dt_rank + 2 * d_state, self.inner))
        self.dt_proj_weight = nn.Parameter(torch.empty(4, self.inner, self.dt_rank))
        self.dt_proj_bias = nn.Parameter(torch.empty(4, self.inner))
        self.A_log = nn.Parameter(torch.arange(1, d_state + 1, dtype=torch.float32)
                                  .log().repeat(4, self.inner, 1))
        self.D = nn.Parameter(torch.ones(4, self.inner))
        self.out_norm = nn.LayerNorm(self.inner)
        self.out_proj = nn.Conv2d(self.inner, channels, 1, bias=False)
        self.drop_path = DropPath(drop_path)
        # A modest nonzero residual scale preserves early gradient flow.
        self.scan_scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))
        _mark_no_weight_decay(self.A_log, self.D, self.dt_proj_bias, self.scan_scale)
        self.reset_scan_parameters()

    def reset_scan_parameters(self):
        for direction in range(4):
            nn.init.kaiming_uniform_(self.x_proj_weight[direction], a=math.sqrt(5))
        nn.init.uniform_(self.dt_proj_weight, -self.dt_rank ** -0.5,
                         self.dt_rank ** -0.5)
        dt = torch.exp(torch.rand_like(self.dt_proj_bias)
                       * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        with torch.no_grad():
            self.dt_proj_bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    @staticmethod
    def _norm_map(x, norm):
        return norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()

    def _scan(self, x):
        batch, channels, height, width = x.shape
        length = height * width
        row = x.flatten(2)
        column = x.transpose(2, 3).contiguous().flatten(2)
        sequences = torch.stack((row, column, row.flip(-1), column.flip(-1)), dim=1)
        projected = torch.einsum("bkdl,kod->bkol", sequences, self.x_proj_weight)
        dt, B, C = projected.split((self.dt_rank, self.d_state, self.d_state), dim=2)
        delta = torch.einsum("bkrl,kdr->bkdl", dt, self.dt_proj_weight)
        delta = F.softplus(delta.float() + self.dt_proj_bias.float()[None, :, :, None])
        u = sequences.reshape(batch, 4 * channels, length).float().contiguous()
        delta = delta.reshape(batch, 4 * channels, length).contiguous()
        A = -self.A_log.float().exp().reshape(4 * channels, self.d_state)
        D = self.D.float().reshape(4 * channels)
        use_cuda = self.backend == "cuda" or (self.backend == "auto" and x.is_cuda)
        if use_cuda:
            if not x.is_cuda:
                raise RuntimeError("backend='cuda' requires CUDA input tensors")
            outputs = _cuda_selective_scan()(
                u, delta, A, B.float().contiguous(), C.float().contiguous(), D,
                delta_softplus=False)
        else:
            outputs = selective_scan_torch(u, delta, A, B, C, D)
        outputs = outputs.reshape(batch, 4, channels, length)
        row_forward = outputs[:, 0].reshape(batch, channels, height, width)
        col_forward = outputs[:, 1].reshape(batch, channels, width, height).transpose(2, 3)
        row_backward = outputs[:, 2].flip(-1).reshape(batch, channels, height, width)
        col_backward = (outputs[:, 3].flip(-1).reshape(batch, channels, width, height)
                        .transpose(2, 3))
        return ((row_forward + col_forward + row_backward + col_backward) * 0.25).to(x.dtype)

    def forward(self, x):
        normalized = self._norm_map(x, self.norm)
        signal, gate = self.in_proj(normalized).chunk(2, dim=1)
        # Full-map 3x3 DWConv runs on signal s BEFORE window partitioning.
        signal = F.silu(self.depthwise(signal))
        if self.local:
            windows, metadata = window_partition(signal, self.window_size)
            scanned = window_reverse(self._scan(windows), self.window_size, metadata)
        else:
            scanned = self._scan(signal)
        scanned = self._norm_map(scanned, self.out_norm)
        out = self.out_proj(scanned * F.silu(gate))
        return x + self.drop_path(self.scan_scale * out)


class GatedCrossScaleFusion(nn.Module):
    """Calibrate lateral feature L with [L, Proj(T)] gated residual (gamma=0 init).

    The caller performs a single bilinear upsample on T and concatenates the
    returned L' with the UNPROJECTED T before the existing decoder ConvBlock.
    """

    def __init__(self, lateral_channels, top_channels):
        super().__init__()
        self.top_projection = _conv_norm_act(top_channels, lateral_channels,
                                             kernel_size=1)
        self.candidate = _conv_norm_act(2 * lateral_channels, lateral_channels)
        self.gate = nn.Conv2d(2 * lateral_channels, lateral_channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1, lateral_channels, 1, 1))
        _mark_no_weight_decay(self.gamma)

    def forward(self, lateral, top):
        if top.shape[-2:] != lateral.shape[-2:]:
            top = F.interpolate(top, size=lateral.shape[-2:], mode="bilinear",
                                align_corners=False)
        proj_top = self.top_projection(top)
        joint = torch.cat((lateral, proj_top), dim=1)
        return lateral + self.gamma * (self.gate(joint).sigmoid() * self.candidate(joint))
