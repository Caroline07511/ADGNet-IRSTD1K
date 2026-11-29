from torch import nn
from model.ADGNet import ADGNet
from loss import *

class Net(nn.Module):
    def __init__(self, *, background_gate=False):
        super(Net, self).__init__()

        self.cal_loss = SoftIoULoss()
        self.model = ADGNet(background_gate=background_gate)

    def forward(self, img, text_sequence, l_mask_fg, text_eot, l_mask_bg, *,
                clutter_text=None, clutter_present=None, return_clutter_map=False):
        return self.model(img, text_sequence, l_mask_fg, text_eot, l_mask_bg,
                          clutter_text=clutter_text, clutter_present=clutter_present,
                          return_clutter_map=return_clutter_map)

    def load_pretrained(self, state_dict):
        gate = self.model.background_gate
        prefix = 'model.background_gate.'
        if gate is not None and not any(name.startswith(prefix) for name in state_dict):
            new_weights = {prefix + name: value for name, value in gate.state_dict().items()}
            state_dict = {**state_dict, **new_weights}
        self.load_state_dict(state_dict, strict=True)

    def loss(self, pred, gt_mask, epoch=None):
        if epoch is not None:
            loss = self.cal_loss(pred, gt_mask, epoch)
        else:
            loss = self.cal_loss(pred, gt_mask)
        return loss
