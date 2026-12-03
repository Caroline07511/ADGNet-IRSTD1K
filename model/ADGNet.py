import torch
import torch.nn as nn
import torch.nn.functional as F
from .BackgroundSpatialGate import BackgroundSpatialGate
from .DualStreamFusion import DualStreamFusion
from .SPLGMamba import SmoothDetailRecalibration, LocalGlobalMamba, GatedCrossScaleFusion
from .SemanticOrthogonalDecoupler import SemanticOrthogonalDecoupler

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        
        self.fc1   = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2   = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        
        if self.training:   
            avg_out = self.fc2(self.relu1(self.fc1(nn.functional.avg_pool2d(x, kernel_size=(x.shape[2], x.shape[3])))))
            max_out = self.fc2(self.relu1(self.fc1(nn.functional.max_pool2d(x, kernel_size=(x.shape[2], x.shape[3])))))
        else:
            avg_out = self.fc2(self.relu1(self.fc1(x.flatten(2).mean(dim=2, keepdim=True).unsqueeze(3))))
            max_out = self.fc2(self.relu1(self.fc1(x.flatten(2).max(dim=2, keepdim=True)[0].unsqueeze(3))))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)



class Res_CBAM_block(nn.Module):
    def __init__(self, in_channels, out_channels, stride = 1):
        super(Res_CBAM_block, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size = 3, stride = stride, padding = 1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace = True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size = 3, padding = 1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or out_channels != in_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size = 1, stride = stride),
                nn.BatchNorm2d(out_channels))
        else:
            self.shortcut = None

        self.ca = ChannelAttention(out_channels)
        self.sa = SpatialAttention()

    def forward(self, x):
        residual = x
        if self.shortcut is not None:
            residual = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = self.ca(out) * out
        out = self.sa(out) * out
        
        out += residual

        out = self.relu(out)
        return out




class ADGNet(nn.Module):
    def __init__(self, num_classes=1, input_channels=1, block=Res_CBAM_block, # Res_CBAM_block, 
                 num_blocks=[2, 2, 2, 2], nb_filter=[16, 32, 64, 128, 256], *, background_gate=False, gate_levels=(1,),
                 splgmamba=False, mamba_window_size=8, mamba_state_dim=8,
                 mamba_drop_path=0.1, mamba_backend='auto', semantic_orth=False):
        super(ADGNet, self).__init__()
        self.relu = nn.ReLU(inplace = True)

        self.pool  = nn.MaxPool2d(2, 2)
        self.up    = nn.Upsample(scale_factor=2)
        self.up4   = nn.Upsample(scale_factor=4)
        self.up8   = nn.Upsample(scale_factor=8)
        self.up16  = nn.Upsample(scale_factor=16)

        self.conv0_0 = self._make_layer(block, input_channels, nb_filter[0])
        self.conv1_0 = self._make_layer(block, nb_filter[0],  nb_filter[1], num_blocks[0])
        self.conv2_0 = self._make_layer(block, nb_filter[1],  nb_filter[2], num_blocks[1])
        self.conv3_0 = self._make_layer(block, nb_filter[2],  nb_filter[3], num_blocks[2])
        self.conv4_0 = self._make_layer(block, nb_filter[3],  nb_filter[4], num_blocks[3])

        self.conv4_1 = self._make_layer(block, nb_filter[3] + nb_filter[4], nb_filter[3], num_blocks[2])
        self.conv3_1 = self._make_layer(block, nb_filter[2] + nb_filter[3], nb_filter[2], num_blocks[1])
        self.conv2_1 = self._make_layer(block, nb_filter[1] + nb_filter[2], nb_filter[1], num_blocks[0])
        self.conv1_1 = self._make_layer(block, nb_filter[0] + nb_filter[1], nb_filter[0])

        self.conv0_1 = self._make_layer(block, nb_filter[0], nb_filter[0])

        self.conv0_4_1x1 = nn.Conv2d(nb_filter[4], nb_filter[0], kernel_size=1, stride=1)
        self.conv0_3_1x1 = nn.Conv2d(nb_filter[3], nb_filter[0], kernel_size=1, stride=1)
        self.conv0_2_1x1 = nn.Conv2d(nb_filter[2], nb_filter[0], kernel_size=1, stride=1)
        self.conv0_1_1x1 = nn.Conv2d(nb_filter[1], nb_filter[0], kernel_size=1, stride=1)

        self.final  = nn.Conv2d (nb_filter[0], num_classes, kernel_size=1)

        
        dim = nb_filter
        # Cross-modal Alignment Branch
        self.dualFusion0 = DualStreamFusion(
                        visual_dim=dim[0],  # both the visual input and for combining, num of channels
                        text_dim=512,  # l_in
                        fusion_dim=dim[0],  # key and value
                        dropout_global=0.1,
                        dropout_local=0.0
        )

        self.dualFusion1 = DualStreamFusion(
                        visual_dim=dim[1],  # both the visual input and for combining, num of channels
                        text_dim=512,  # l_in
                        fusion_dim=dim[1],  # key and value
                        dropout_global=0.1,
                        dropout_local=0.0
        )

        self.dualFusion2 = DualStreamFusion(
                        visual_dim=dim[2],  # both the visual input and for combining, num of channels
                        text_dim=512,  # l_in
                        fusion_dim=dim[2],  # key and value
                        dropout_global=0.1,
                        dropout_local=0.0
        )

        self.dualFusion3 = DualStreamFusion(
                        visual_dim=dim[3],  # both the visual input and for combining, num of channels
                        text_dim=512,  # l_in
                        fusion_dim=dim[3],  # key and value
                        dropout_global=0.1,
                        dropout_local=0.0
        )

        if background_gate:
            levels = tuple(sorted(set(int(lvl) for lvl in gate_levels)))
            if not levels or any(lvl not in (1, 2, 3, 4) for lvl in levels):
                raise ValueError(f"gate_levels must be a non-empty subset of (1, 2, 3, 4), got {gate_levels}")
            self.gate_levels = levels
            self.background_gates = nn.ModuleDict({
                str(lvl): BackgroundSpatialGate(dim[lvl - 1])
                for lvl in self.gate_levels
            })
        else:
            self.gate_levels = ()
            self.background_gates = None
        # Refine the skip path only: the original encoder still feeds its next stage.
        # Scale-aligned v2 hierarchy:
        # - Level 0 (x0_0, H, C=16): direct skip (Identity) to preserve 1-3px IR targets
        # - Level 1 (x1_0, H/2, C=32): SDR' -> Local Mamba' (w = 2 * mamba_window_size, default 16)
        # - Level 2 (x2_0, H/4, C=64): SDR' -> Local Mamba' (w = mamba_window_size, default 8)
        # - Level 3 (x3_0, H/8, C=128): SDR' -> Global Mamba'
        # - Bottleneck (x4_0, H/16, C=256): Global Mamba' (no SDR')
        self.splgmamba = splgmamba
        if splgmamba:
            self.splg_skips = nn.ModuleList([
                nn.Identity(),
                nn.Sequential(
                    SmoothDetailRecalibration(dim[1]),
                    LocalGlobalMamba(dim[1], local=True,
                                     window_size=2 * mamba_window_size,
                                     d_state=mamba_state_dim,
                                     drop_path=mamba_drop_path,
                                     backend=mamba_backend)),
                nn.Sequential(
                    SmoothDetailRecalibration(dim[2]),
                    LocalGlobalMamba(dim[2], local=True,
                                     window_size=mamba_window_size,
                                     d_state=mamba_state_dim,
                                     drop_path=mamba_drop_path,
                                     backend=mamba_backend)),
                nn.Sequential(
                    SmoothDetailRecalibration(dim[3]),
                    LocalGlobalMamba(dim[3], local=False,
                                     window_size=mamba_window_size,
                                     d_state=mamba_state_dim,
                                     drop_path=mamba_drop_path,
                                     backend=mamba_backend)),
            ])
            self.splg_bottleneck = LocalGlobalMamba(
                dim[4], local=False, window_size=mamba_window_size,
                d_state=mamba_state_dim, drop_path=mamba_drop_path,
                backend=mamba_backend)
            self.cross_scale_fusions = nn.ModuleList([
                GatedCrossScaleFusion(dim[level], dim[level + 1])
                for level in (3, 2, 1, 0)
            ])

        # Instantiated AFTER all gate-fv12-splgmamba-v2 modules so every existing layer
        # receives bit-for-bit identical RNG initialization under the same seed.
        self.semantic_decoupler = SemanticOrthogonalDecoupler(text_dim=512) if semantic_orth else None

    def _make_layer(self, block, input_channels,  output_channels, num_blocks=1):
        layers = []
        layers.append(block(input_channels, output_channels))
        for i in range(num_blocks-1):
            layers.append(block(output_channels, output_channels))
        return nn.Sequential(*layers)

    def forward(self, input, text_sequence,l_mask_fg,text_eot,l_mask_bg, *,
                clutter_text=None, clutter_present=None, return_clutter_map=False,
                bg_sequence=None, bg_token_mask=None, fg_eot=None):
        x0_0 = self.conv0_0(input)#[b, c, h, w]
        x1_0 = self.conv1_0(self.pool(x0_0))
        x2_0 = self.conv2_0(self.pool(x1_0))
        x3_0 = self.conv3_0(self.pool(x2_0))


        skips = [x0_0, x1_0, x2_0, x3_0]
        if self.splgmamba:
            skips = [refine(x) for refine, x in zip(self.splg_skips, skips)]

        # Scheme B: Purify and orthogonally decouple FTP/DBP text streams before all 4 ADBI skips
        if self.semantic_decoupler is not None and bg_sequence is not None and fg_eot is not None:
            mask = bg_token_mask if bg_token_mask is not None else l_mask_bg
            text_sequence, text_eot = self.semantic_decoupler(
                text_sequence, l_mask_fg, fg_eot, bg_sequence, mask, text_eot
            )

        # Text alignment and the background gate follow visual recalibration.
        x0_0_skip = self.dualFusion0(skips[0], text_sequence, text_eot, l_mask_fg,l_mask_bg)#[b, c, h, w]
        x1_0_skip = self.dualFusion1(skips[1], text_sequence, text_eot, l_mask_fg,l_mask_bg)#[b, c, h, w]
        x2_0_skip = self.dualFusion2(skips[2], text_sequence, text_eot, l_mask_fg,l_mask_bg)#[b, c, h, w]
        x3_0_skip = self.dualFusion3(skips[3], text_sequence, text_eot, l_mask_fg,l_mask_bg)#[b, c, h, w]

        clutter_maps = []
        if self.background_gates is not None and clutter_text is not None:
            if '1' in self.background_gates:
                x0_0_skip, cmap = self.background_gates['1'](x0_0_skip, clutter_text, clutter_present)
                clutter_maps.append(cmap)
            if '2' in self.background_gates:
                x1_0_skip, cmap = self.background_gates['2'](x1_0_skip, clutter_text, clutter_present)
                clutter_maps.append(cmap)
            if '3' in self.background_gates:
                x2_0_skip, cmap = self.background_gates['3'](x2_0_skip, clutter_text, clutter_present)
                clutter_maps.append(cmap)
            if '4' in self.background_gates:
                x3_0_skip, cmap = self.background_gates['4'](x3_0_skip, clutter_text, clutter_present)
                clutter_maps.append(cmap)


        x4_0 = self.conv4_0(self.pool(x3_0))
        if self.splgmamba:
            x4_0 = self.splg_bottleneck(x4_0)

        xu3 = self.conv0_4_1x1(self.up16(x4_0))

        x3_1 = self._decode(self.conv4_1, x3_0_skip, x4_0, 0)
        xu2 = self.conv0_3_1x1(self.up8(x3_1))

        x2_1 = self._decode(self.conv3_1, x2_0_skip, x3_1, 1)
        xu1 = self.conv0_2_1x1(self.up4(x2_1))

        x1_1 = self._decode(self.conv2_1, x1_0_skip, x2_1, 2)
        xu0 = self.conv0_1_1x1(self.up(x1_1))

        x0_1 = self._decode(self.conv1_1, x0_0_skip, x1_1, 3)

        
        xf = self.conv0_1(xu3 + xu2 + xu1 + xu0 + x0_1)

        output = self.final(xf).sigmoid()
        if return_clutter_map:
            if not clutter_maps:
                clutter_map = torch.zeros_like(output[:, :1]).detach()
            else:
                target_hw = output.shape[-2:]
                aligned = [
                    cm.detach() if cm.shape[-2:] == target_hw
                    else F.interpolate(cm.detach(), size=target_hw, mode='bilinear', align_corners=False)
                    for cm in clutter_maps
                ]
                clutter_map = torch.stack(aligned, dim=0).mean(dim=0)
            return output, clutter_map
        return output

    def _decode(self, decoder, lateral, top, level):
        if self.splgmamba:
            # Single bilinear upsample feeds both GCSF' (internally projected) and
            # external Concat[L', T] (unprojected T) to avoid nearest+bilinear duplication.
            top = F.interpolate(top, size=lateral.shape[-2:], mode='bilinear',
                                align_corners=False)
            lateral = self.cross_scale_fusions[level](lateral, top)
        else:
            top = self.up(top)
        # Preserve the decoder widths and 5-way multi-scale aggregation.
        return decoder(torch.cat([lateral, top], dim=1))
