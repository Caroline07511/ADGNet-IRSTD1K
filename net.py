from torch import nn
from model.ADGNet import ADGNet
from loss import *


class Net(nn.Module):
    def __init__(self, *, background_gate=False, splgmamba=False,
                 mamba_window_size=8, mamba_state_dim=8, mamba_drop_path=0.1,
                 mamba_backend='auto',
                 hard_clutter_ca=False, ca_adapter_dim=32, ca_orth_value=True):
        super(Net, self).__init__()

        self.cal_loss = SoftIoULoss()
        self.model_config = dict(
            background_gate=bool(background_gate),
            splgmamba=bool(splgmamba),
            hard_clutter_ca=bool(hard_clutter_ca),
        )
        if splgmamba:
            self.model_config.update(
                splgmamba_version='v2',
                mamba_window_size=int(mamba_window_size),
                mamba_state_dim=int(mamba_state_dim),
                mamba_drop_path=float(mamba_drop_path),
                mamba_backend=mamba_backend,
            )
        if hard_clutter_ca:
            self.model_config.update(
                ca_adapter_dim=int(ca_adapter_dim),
                ca_orth_value=bool(ca_orth_value),
            )
        self.model = ADGNet(
            background_gate=background_gate,
            splgmamba=splgmamba,
            mamba_window_size=mamba_window_size,
            mamba_state_dim=mamba_state_dim,
            mamba_drop_path=mamba_drop_path,
            mamba_backend=mamba_backend,
            hard_clutter_ca=hard_clutter_ca,
            ca_adapter_dim=ca_adapter_dim,
            ca_orth_value=ca_orth_value,
        )

    def forward(self, img, text_sequence, l_mask_fg, text_eot, l_mask_bg, *,
                clutter_text=None, clutter_present=None, return_clutter_map=False,
                bg_sequence=None, bg_token_mask=None, fg_eot=None):
        return self.model(
            img, text_sequence, l_mask_fg, text_eot, l_mask_bg,
            clutter_text=clutter_text, clutter_present=clutter_present,
            return_clutter_map=return_clutter_map,
            bg_sequence=bg_sequence, bg_token_mask=bg_token_mask, fg_eot=fg_eot,
        )

    def validate_checkpoint_config(
        self,
        config,
        *,
        allow_missing_hard_clutter_ca=False,
        allow_missing_splgmamba=False,
    ):
        if config is None:
            need_splg = self.model.splgmamba and not allow_missing_splgmamba
            need_ca = (self.model.hard_clutter_ca is not None) and not allow_missing_hard_clutter_ca
            if need_splg or need_ca:
                raise ValueError(
                    'SPLGMamba/Scheme-C resume/test requires checkpoint model_config; '
                    'use --pretrained to initialize from a legacy checkpoint.'
                )
            return
        # The CPU reference and CUDA kernel implement the same recurrence.
        expected = {k: v for k, v in self.model_config.items() if k != 'mamba_backend'}
        actual = {k: v for k, v in config.items() if k != 'mamba_backend'}
        if allow_missing_hard_clutter_ca and not actual.get('hard_clutter_ca', False):
            for key in ('hard_clutter_ca', 'ca_adapter_dim', 'ca_orth_value'):
                actual.pop(key, None)
                expected.pop(key, None)
        if allow_missing_splgmamba and not actual.get('splgmamba', False):
            for key in ('splgmamba', 'splgmamba_version', 'mamba_window_size',
                        'mamba_state_dim', 'mamba_drop_path'):
                actual.pop(key, None)
                expected.pop(key, None)
            if 'background_gate' not in actual and not expected.get('background_gate', False):
                actual['background_gate'] = False
        if actual != expected:
            raise ValueError(f'Checkpoint architecture differs: saved={actual}, requested={expected}')

    def load_pretrained(self, state_dict, model_config=None):
        splg_prefixes = ('model.splg_skips.', 'model.splg_bottleneck.', 'model.cross_scale_fusions.')
        ca_prefix = 'model.hard_clutter_ca.'
        has_splg = any(name.startswith(splg_prefixes) for name in state_dict)
        has_ca = any(name.startswith(ca_prefix) for name in state_dict)

        cfg_has_splg = (model_config is not None) and bool(model_config.get('splgmamba', False))
        cfg_has_ca = (model_config is not None) and bool(model_config.get('hard_clutter_ca', False))
        allow_missing_splg = (not has_splg) and (not cfg_has_splg)
        allow_missing_ca = (not has_ca) and (not cfg_has_ca)

        if model_config is not None or has_splg or has_ca:
            self.validate_checkpoint_config(
                model_config,
                allow_missing_hard_clutter_ca=allow_missing_ca,
                allow_missing_splgmamba=allow_missing_splg,
            )

        merged = dict(state_dict)
        if self.model.splgmamba and allow_missing_splg:
            # Only a wholly absent new architecture may be freshly initialized.
            new_weights = {name: value for name, value in self.state_dict().items()
                           if name.startswith(splg_prefixes)}
            merged.update(new_weights)
            print('Initialized SDR, local/global Mamba and cross-scale fusion from scratch.')

        ca_mod = self.model.hard_clutter_ca
        if ca_mod is not None and allow_missing_ca:
            for name, value in ca_mod.state_dict().items():
                merged[ca_prefix + name] = value
            print('Initialized HardClutterCrossAttn from scratch (identity step-0).')

        gate = self.model.background_gate
        gate_prefix = 'model.background_gate.'
        if gate is not None and not any(name.startswith(gate_prefix) for name in merged):
            for name, value in gate.state_dict().items():
                merged[gate_prefix + name] = value

        self.load_state_dict(merged, strict=True)

    def loss(self, pred, gt_mask, epoch=None):
        if epoch is not None:
            loss = self.cal_loss(pred, gt_mask, epoch)
        else:
            loss = self.cal_loss(pred, gt_mask)
        return loss
