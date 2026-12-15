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
        fusion_type='adbi_afa',
        fdcsb_text_latent=64,
        fdcsb_num_bases=4,
        fdcsb_cross_scale=True,
    ):
        super(Net, self).__init__()

        self.cal_loss = SoftIoULoss()
        self.model = ADGNet(
            hard_clutter_ca=hard_clutter_ca,
            ca_adapter_dim=ca_adapter_dim,
            ca_orth_value=ca_orth_value,
            fusion_type=fusion_type,
            fdcsb_text_latent=fdcsb_text_latent,
            fdcsb_num_bases=fdcsb_num_bases,
            fdcsb_cross_scale=fdcsb_cross_scale,
        )
        self.model_config = dict(
            hard_clutter_ca=bool(hard_clutter_ca),
            fusion_type=str(fusion_type),
        )
        if hard_clutter_ca:
            self.model_config['ca_adapter_dim'] = int(ca_adapter_dim)
            self.model_config['ca_orth_value'] = bool(ca_orth_value)
        if fusion_type == 'fdcsb':
            self.model_config['fdcsb_version'] = 'v2'
            self.model_config['fdcsb_text_latent'] = int(fdcsb_text_latent)
            self.model_config['fdcsb_num_bases'] = int(fdcsb_num_bases)
            self.model_config['fdcsb_cross_scale'] = bool(fdcsb_cross_scale)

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

    def validate_checkpoint_config(self, config, *, allow_missing_hard_clutter_ca=False):
        if config is None:
            if (self.model.hard_clutter_ca is not None or self.model.fusion_type != 'adbi_afa') and not allow_missing_hard_clutter_ca:
                raise ValueError(
                    'Scheme-C / FD-CSB resume/test requires checkpoint model_config; '
                    'use --pretrained to initialize from a legacy baseline checkpoint.'
                )
            return
        expected = dict(self.model_config)
        actual = dict(config)
        actual.setdefault('fusion_type', 'adbi_afa')
        if allow_missing_hard_clutter_ca and not actual.get('hard_clutter_ca', False):
            for key in ('hard_clutter_ca', 'ca_adapter_dim', 'ca_orth_value'):
                actual.pop(key, None)
                expected.pop(key, None)
        if actual != expected:
            raise ValueError(f'Checkpoint architecture differs: saved={actual}, requested={expected}')

    def load_pretrained(self, state_dict, model_config=None):
        if self.model.fusion_type == 'fdcsb':
            # Load compatible encoder/decoder/scheme-c weights when initializing FD-CSB from baseline/scheme-c
            model_sd = self.state_dict()
            compatible = {
                k: v for k, v in state_dict.items()
                if k in model_sd and model_sd[k].shape == v.shape
            }
            missing, unexpected = self.load_state_dict(compatible, strict=False)
            print(f'Loaded {len(compatible)} compatible tensors into FD-CSB model (missing={len(missing)}, unexpected={len(unexpected)}).')
            return
        self.validate_checkpoint_config(model_config, allow_missing_hard_clutter_ca=True)
        merged = dict(state_dict)
        mod = self.model.hard_clutter_ca
        if mod is not None:
            prefix = 'model.hard_clutter_ca.'
            added = False
            for name, value in mod.state_dict().items():
                key = prefix + name
                if key not in merged:
                    merged[key] = value
                    added = True
            if added:
                print('Initialized HardClutterCrossAttn from scratch (identity step-0).')
        self.load_state_dict(merged, strict=True)

    def loss(self, pred, gt_mask, epoch=None):
        if epoch is not None:
            loss = self.cal_loss(pred, gt_mask, epoch)
        else:
            loss = self.cal_loss(pred, gt_mask)
        return loss
