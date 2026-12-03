from torch import nn
from model.ADGNet import ADGNet
from loss import *

class Net(nn.Module):
    def __init__(self, *, background_gate=False, gate_levels=(1,), splgmamba=False,
                 mamba_window_size=8, mamba_state_dim=8, mamba_drop_path=0.1,
                 mamba_backend='auto', semantic_orth=False):
        super(Net, self).__init__()

        self.cal_loss = SoftIoULoss()
        self.model = ADGNet(background_gate=background_gate, gate_levels=gate_levels,
                            splgmamba=splgmamba, mamba_window_size=mamba_window_size,
                            mamba_state_dim=mamba_state_dim, mamba_drop_path=mamba_drop_path,
                            mamba_backend=mamba_backend, semantic_orth=semantic_orth)
        self.model_config = dict(
            background_gate=background_gate,
            splgmamba=splgmamba,
            semantic_orth=semantic_orth,
        )
        if background_gate:
            self.model_config['gate_levels'] = list(self.model.gate_levels)
        if splgmamba:
            self.model_config.update(splgmamba_version='v2',
                                     mamba_window_size=mamba_window_size,
                                     mamba_state_dim=mamba_state_dim,
                                     mamba_drop_path=mamba_drop_path,
                                     mamba_backend=mamba_backend)

    def forward(self, img, text_sequence, l_mask_fg, text_eot, l_mask_bg, *,
                clutter_text=None, clutter_present=None, return_clutter_map=False,
                bg_sequence=None, bg_token_mask=None, fg_eot=None):
        return self.model(img, text_sequence, l_mask_fg, text_eot, l_mask_bg,
                          clutter_text=clutter_text, clutter_present=clutter_present,
                          return_clutter_map=return_clutter_map,
                          bg_sequence=bg_sequence, bg_token_mask=bg_token_mask, fg_eot=fg_eot)

    def validate_checkpoint_config(self, config, *, allow_missing_semantic_orth=False):
        if config is None:
            if self.model.splgmamba or self.model.semantic_decoupler is not None:
                raise ValueError('SPLGMamba/Scheme-B resume/test requires checkpoint model_config; '
                                 'use --pretrained to initialize from a legacy checkpoint.')
            return
        # The CPU reference and CUDA kernel implement the same recurrence.
        expected = {k: (list(v) if k == 'gate_levels' else v)
                    for k, v in self.model_config.items() if k != 'mamba_backend'}
        actual = {k: (list(v) if k == 'gate_levels' else v)
                  for k, v in config.items() if k != 'mamba_backend'}
        if allow_missing_semantic_orth and not actual.get('semantic_orth', False):
            actual.pop('semantic_orth', None)
            expected.pop('semantic_orth', None)
        if actual != expected:
            raise ValueError(f'Checkpoint architecture differs: saved={actual}, requested={expected}')

    def load_pretrained(self, state_dict, model_config=None):
        splg_prefixes = ('model.splg_skips.', 'model.splg_bottleneck.', 'model.cross_scale_fusions.')
        has_splg = any(name.startswith(splg_prefixes) for name in state_dict)
        if has_splg or (model_config is not None and model_config.get('splgmamba')):
            self.validate_checkpoint_config(model_config, allow_missing_semantic_orth=True)
        elif self.model.splgmamba:
            # Only a wholly absent new architecture may be freshly initialized.
            new_weights = {name: value for name, value in self.state_dict().items()
                           if name.startswith(splg_prefixes)}
            state_dict = {**state_dict, **new_weights}
            print('Initialized SDR, local/global Mamba and cross-scale fusion from scratch.')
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
