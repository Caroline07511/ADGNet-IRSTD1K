from torch import nn
from model.ADGNet import ADGNet
from loss import *

class Net(nn.Module):
    def __init__(self, *, background_gate=False, gate_levels=(1,), semantic_orth=False):
        super(Net, self).__init__()

        self.cal_loss = SoftIoULoss()
        self.model = ADGNet(
            background_gate=background_gate,
            gate_levels=gate_levels,
            semantic_orth=semantic_orth,
        )

    def forward(self, img, text_sequence, l_mask_fg, text_eot, l_mask_bg, *,
                clutter_text=None, clutter_present=None, return_clutter_map=False,
                bg_sequence=None, bg_token_mask=None, fg_eot=None):
        return self.model(img, text_sequence, l_mask_fg, text_eot, l_mask_bg,
                          clutter_text=clutter_text, clutter_present=clutter_present,
                          return_clutter_map=return_clutter_map,
                          bg_sequence=bg_sequence, bg_token_mask=bg_token_mask, fg_eot=fg_eot)

    def load_pretrained(self, state_dict):
        merged = dict(state_dict)
        for attr, prefix in (
            ('background_gates', 'model.background_gates.'),
            ('semantic_decoupler', 'model.semantic_decoupler.'),
        ):
            mod = getattr(self.model, attr, None)
            if mod is not None:
                for name, value in mod.state_dict().items():
                    key = prefix + name
                    if key not in merged:
                        merged[key] = value
        self.load_state_dict(merged, strict=True)

    def loss(self, pred, gt_mask, epoch=None):
        if epoch is not None:
            loss = self.cal_loss(pred, gt_mask, epoch)
        else:
            loss = self.cal_loss(pred, gt_mask)
        return loss
