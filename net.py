from torch import nn
from model.ADGNet import ADGNet
from loss import *


class Net(nn.Module):
    def __init__(
        self,
        *,
        hard_clutter_ca=False,
        ca_adapter_dim=32,
        ca_orth_value=True,
        ir_aca=False,
        aca_pos='after_afa',
        apply_top_aca=True,
    ):
        super(Net, self).__init__()

        self.cal_loss = SoftIoULoss()
        self.model = ADGNet(
            hard_clutter_ca=hard_clutter_ca,
            ca_adapter_dim=ca_adapter_dim,
            ca_orth_value=ca_orth_value,
            ir_aca=ir_aca,
            aca_pos=aca_pos,
            apply_top_aca=apply_top_aca,
        )
        self.model_config = dict(
            hard_clutter_ca=bool(hard_clutter_ca),
            ir_aca=bool(ir_aca),
        )
        if hard_clutter_ca:
            self.model_config['ca_adapter_dim'] = int(ca_adapter_dim)
            self.model_config['ca_orth_value'] = bool(ca_orth_value)
        if ir_aca:
            self.model_config['aca_pos'] = str(aca_pos)
            self.model_config['apply_top_aca'] = bool(apply_top_aca)

    def forward(
        self,
        img,
        text_sequence,
        l_mask_fg,
        text_eot,
        l_mask_bg,
        *,
        bg_sequence=None,
        bg_token_mask=None,
        fg_eot=None,
    ):
        return self.model(
            img,
            text_sequence,
            l_mask_fg,
            text_eot,
            l_mask_bg,
            bg_sequence=bg_sequence,
            bg_token_mask=bg_token_mask,
            fg_eot=fg_eot,
        )

    def validate_checkpoint_config(self, config, *, allow_missing_addons=False):
        if config is None:
            if (self.model.hard_clutter_ca is not None or self.model.ir_aca is not None) and not allow_missing_addons:
                raise ValueError(
                    'Scheme-C + IR-ACA resume/test requires checkpoint model_config; '
                    'use --pretrained to initialize from a legacy checkpoint.'
                )
            return
        expected = dict(self.model_config)
        actual = dict(config)
        if allow_missing_addons and not actual.get('hard_clutter_ca', False):
            for key in ('hard_clutter_ca', 'ca_adapter_dim', 'ca_orth_value'):
                actual.pop(key, None)
                expected.pop(key, None)
        if allow_missing_addons and not actual.get('ir_aca', False):
            for key in ('ir_aca', 'aca_pos', 'apply_top_aca'):
                actual.pop(key, None)
                expected.pop(key, None)
        if actual != expected:
            raise ValueError(f'Checkpoint architecture differs: saved={actual}, requested={expected}')

    def load_pretrained(self, state_dict, model_config=None):
        self.validate_checkpoint_config(model_config, allow_missing_addons=True)
        merged = dict(state_dict)
        for attr, label in (('hard_clutter_ca', 'HardClutterCrossAttn'), ('ir_aca', 'IR_ACA_Pyramid')):
            mod = getattr(self.model, attr)
            if mod is not None:
                prefix = f'model.{attr}.'
                added = False
                for name, value in mod.state_dict().items():
                    key = prefix + name
                    if key not in merged:
                        merged[key] = value
                        added = True
                if added:
                    print(f'Initialized {label} from scratch (identity step-0).')
        self.load_state_dict(merged, strict=True)

    def loss(self, pred, gt_mask, epoch=None):
        if epoch is not None:
            loss = self.cal_loss(pred, gt_mask, epoch)
        else:
            loss = self.cal_loss(pred, gt_mask)
        return loss
