from torch import nn
from model.ADGNet import ADGNet
from loss import *

class Net(nn.Module):
    def __init__(self, *, background_gate=False, gate_levels=(1,)):
        super(Net, self).__init__()

        self.cal_loss = SoftIoULoss()
        self.model = ADGNet(background_gate=background_gate, gate_levels=gate_levels)

    def forward(self, img, text_sequence, l_mask_fg, text_eot, l_mask_bg, *,
                clutter_text=None, clutter_present=None, return_clutter_map=False):
        return self.model(img, text_sequence, l_mask_fg, text_eot, l_mask_bg,
                          clutter_text=clutter_text, clutter_present=clutter_present,
                          return_clutter_map=return_clutter_map)

    def load_pretrained(self, state_dict):
        gates = self.model.background_gates
        prefix = 'model.background_gates.'
        if gates is not None:
            missing_weights = {
                prefix + name: value
                for name, value in gates.state_dict().items()
                if (prefix + name) not in state_dict
            }
            if missing_weights:
                state_dict = {**state_dict, **missing_weights}
        self.load_state_dict(state_dict, strict=True)

    def loss(self, pred, gt_mask, epoch=None):
        if epoch is not None:
            loss = self.cal_loss(pred, gt_mask, epoch)
        else:
            loss = self.cal_loss(pred, gt_mask)
        return loss
