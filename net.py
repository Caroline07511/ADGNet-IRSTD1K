from torch import nn
from model.ADGNet import ADGNet
from loss import *

class Net(nn.Module):
    def __init__(self, *, background_gate=False, gate_levels=(1,), splgmamba=False,
                 mamba_window_size=8, mamba_state_dim=8, mamba_drop_path=0.1,
                 mamba_backend='auto'):
        super(Net, self).__init__()

        self.cal_loss = SoftIoULoss()
        self.model = ADGNet(background_gate=background_gate, gate_levels=gate_levels,
                            splgmamba=splgmamba, mamba_window_size=mamba_window_size,
                            mamba_state_dim=mamba_state_dim, mamba_drop_path=mamba_drop_path,
                            mamba_backend=mamba_backend)
        self.model_config = dict(background_gate=background_gate, splgmamba=splgmamba)
        if background_gate:
            self.model_config['gate_levels'] = list(self.model.gate_levels)
        if splgmamba:
            self.model_config.update(splgmamba_version='v2',
                                     mamba_window_size=mamba_window_size,
                                     mamba_state_dim=mamba_state_dim,
                                     mamba_drop_path=mamba_drop_path,
                                     mamba_backend=mamba_backend)

    def forward(self, img, text_sequence, l_mask_fg, text_eot, l_mask_bg, *,
                clutter_text=None, clutter_present=None, return_clutter_map=False):
        return self.model(img, text_sequence, l_mask_fg, text_eot, l_mask_bg,
                          clutter_text=clutter_text, clutter_present=clutter_present,
                          return_clutter_map=return_clutter_map)

    def validate_checkpoint_config(self, config):
        if config is None:
            if self.model.splgmamba:
                raise ValueError('SPLGMamba resume/test requires checkpoint model_config; '
                                 'use --pretrained to initialize from a legacy gate checkpoint.')
            return
        # The CPU reference and CUDA kernel implement the same recurrence.
        expected = {k: (list(v) if k == 'gate_levels' else v)
                    for k, v in self.model_config.items() if k != 'mamba_backend'}
        actual = {k: (list(v) if k == 'gate_levels' else v)
                  for k, v in config.items() if k != 'mamba_backend'}
        if actual != expected:
            raise ValueError(f'Checkpoint architecture differs: saved={actual}, requested={expected}')

    def load_pretrained(self, state_dict, model_config=None):
        splg_prefixes = ('model.splg_skips.', 'model.splg_bottleneck.', 'model.cross_scale_fusions.')
        has_splg = any(name.startswith(splg_prefixes) for name in state_dict)
        if has_splg or (model_config is not None and model_config.get('splgmamba')):
            self.validate_checkpoint_config(model_config)
        elif self.model.splgmamba:
            # Only a wholly absent new architecture may be freshly initialized.
            new_weights = {name: value for name, value in self.state_dict().items()
                           if name.startswith(splg_prefixes)}
            state_dict = {**state_dict, **new_weights}
            print('Initialized SDR, local/global Mamba and cross-scale fusion from scratch.')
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
