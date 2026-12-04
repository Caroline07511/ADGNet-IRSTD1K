from torch import nn
from model.ADGNet import ADGNet
from loss import *


class Net(nn.Module):
    def __init__(self, *, background_gate=False, gate_levels=(1,),
                 hard_clutter_ca=False, ca_adapter_dim=32, ca_orth_value=True):
        super(Net, self).__init__()

        self.cal_loss = SoftIoULoss()
        self.model = ADGNet(
            background_gate=background_gate,
            gate_levels=gate_levels,
            hard_clutter_ca=hard_clutter_ca,
            ca_adapter_dim=ca_adapter_dim,
            ca_orth_value=ca_orth_value,
        )
        self.model_config = dict(
            background_gate=bool(background_gate),
            hard_clutter_ca=bool(hard_clutter_ca),
        )
        if background_gate:
            self.model_config['gate_levels'] = list(self.model.gate_levels)
        if hard_clutter_ca:
            self.model_config['ca_adapter_dim'] = int(ca_adapter_dim)
            self.model_config['ca_orth_value'] = bool(ca_orth_value)

    def forward(self, img, text_sequence, l_mask_fg, text_eot, l_mask_bg, *,
                clutter_text=None, clutter_present=None, return_clutter_map=False,
                bg_sequence=None, bg_token_mask=None, fg_eot=None):
        return self.model(
            img, text_sequence, l_mask_fg, text_eot, l_mask_bg,
            clutter_text=clutter_text, clutter_present=clutter_present,
            return_clutter_map=return_clutter_map,
            bg_sequence=bg_sequence, bg_token_mask=bg_token_mask, fg_eot=fg_eot,
        )

    def validate_checkpoint_config(self, config, *, allow_missing_hard_clutter_ca=False):
        if config is None:
            if self.model.hard_clutter_ca is not None and not allow_missing_hard_clutter_ca:
                raise ValueError(
                    'gate-fv12-scheme-c resume/test requires checkpoint model_config; '
                    'use --pretrained to initialize from a legacy baseline or gate-fv12 checkpoint.'
                )
            return
        expected = {k: (list(v) if k == 'gate_levels' else v) for k, v in self.model_config.items()}
        actual = {k: (list(v) if k == 'gate_levels' else v) for k, v in config.items()}
        if allow_missing_hard_clutter_ca and not actual.get('hard_clutter_ca', False):
            for key in ('hard_clutter_ca', 'ca_adapter_dim', 'ca_orth_value'):
                actual.pop(key, None)
                expected.pop(key, None)
        if actual != expected:
            raise ValueError(f'Checkpoint architecture differs: saved={actual}, requested={expected}')

    def load_pretrained(self, state_dict, model_config=None):
        self.validate_checkpoint_config(model_config, allow_missing_hard_clutter_ca=True)
        merged = dict(state_dict)
        for attr, prefix in (
            ('background_gates', 'model.background_gates.'),
            ('hard_clutter_ca', 'model.hard_clutter_ca.'),
        ):
            mod = getattr(self.model, attr, None)
            if mod is not None:
                added = False
                for name, value in mod.state_dict().items():
                    key = prefix + name
                    if key not in merged:
                        merged[key] = value
                        added = True
                if added:
                    print(f'Initialized {attr} from scratch (identity step-0).')
        self.load_state_dict(merged, strict=True)

    def loss(self, pred, gt_mask, epoch=None):
        if epoch is not None:
            loss = self.cal_loss(pred, gt_mask, epoch)
        else:
            loss = self.cal_loss(pred, gt_mask)
        return loss
