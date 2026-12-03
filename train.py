import argparse
import time
import timeit
import torch.nn as nn
from torch.utils.data import DataLoader
from net import Net
from dataset import *
from metrics import *
from model.SemanticOrthogonalDecoupler import build_bg_token_mask
import numpy as np
import os
import json as _json
from transformers import CLIPTextModel, CLIPTokenizer

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

from torch.utils.tensorboard import SummaryWriter


class TextEncoder(nn.Module):
    def __init__(self):
        super(TextEncoder, self).__init__()
        self.textEncoder = CLIPTextModel.from_pretrained('./clip-vit-base-patch16')

    def forward(self, text, l_mask):
        with torch.no_grad():
            outputs = self.textEncoder(input_ids=text, attention_mask=l_mask)
            sequence_output = outputs.last_hidden_state
            eot_output = outputs.pooler_output
            return sequence_output, eot_output


def save_checkpoint(state, save_path):
    if not os.path.exists(os.path.dirname(save_path)):
        os.makedirs(os.path.dirname(save_path))
    torch.save(state, save_path)
    return save_path


class Trainer(object):
    def __init__(self, opt):
        assert opt.mode == 'train' or opt.mode == 'test'

        self.mode = opt.mode
        self.train_gate_only = opt.train_gate_only
        clutter_captions = {}
        if opt.clutter_captions:
            with open(opt.clutter_captions, encoding='utf-8') as file:
                clutter_captions = _json.load(file)
            if not isinstance(clutter_captions, dict) or any(
                not isinstance(phrases, dict) or any(not isinstance(phrase, str) for phrase in phrases.values())
                for phrases in clutter_captions.values()
            ):
                raise ValueError('Clutter captions must map dataset names to {image_id: phrase} objects.')

        seed = opt.seed
        os.environ['PYTHONHASHSEED'] = str(seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=opt.deterministic_warn_only)

        def seed_worker(worker_id):
            worker_seed = torch.initial_seed() % (2 ** 32)
            random.seed(worker_seed)
            np.random.seed(worker_seed)
            torch.manual_seed(worker_seed)

        train_generator = torch.Generator()
        train_generator.manual_seed(seed)

        self.trainset = opt.trainset
        if self.mode == 'train':
            train_phrases = clutter_captions.get(opt.trainset, {}) if opt.background_gate else None
            train_set = DataSetLoader(dataset_dir=opt.dataset_dir, dataset_name=opt.trainset,
                                      mode='train', img_norm_cfg=opt.img_norm_cfg,
                                      clutter_captions=train_phrases)
            if train_phrases is not None:
                captioned_files = [name for name in train_set.files if train_phrases.get(name, '').strip()]
                if not captioned_files:
                    raise ValueError(f'No clutter captions match the training split of {opt.trainset}.')
                if self.train_gate_only:
                    train_set.files = captioned_files
            print(f'Actual training images: {len(train_set)}. Batch size: {opt.batchSize}.', flush=True)
            self.train_loader = DataLoader(dataset=train_set, num_workers=opt.num_workers,
                                           batch_size=opt.batchSize, shuffle=True,
                                           worker_init_fn=seed_worker, generator=train_generator)

        self.val_loaders = {}
        self.best_metric_mIoU = {}
        self.best_metric_nIoU = {}
        self.best_epoch_mIoU = {}
        for dkey in opt.testset:
            valset = DataSetLoader(dataset_dir=opt.dataset_dir, dataset_name=dkey,
                                   mode='val' if dkey == opt.trainset else 'test',
                                   img_norm_cfg=opt.img_norm_cfg,
                                   clutter_captions=clutter_captions.get(dkey, {}) if opt.background_gate else None)
            val_generator = torch.Generator()
            val_generator.manual_seed(seed)
            self.val_loaders[dkey] = DataLoader(valset, 1, drop_last=False,
                                                num_workers=opt.num_workers, shuffle=False,
                                                worker_init_fn=seed_worker, generator=val_generator)
            self.best_metric_mIoU[dkey] = 0.
            self.best_metric_nIoU[dkey] = 0.
            self.best_epoch_mIoU[dkey] = -1

        device = torch.device('cuda')
        self.device = device
        self.model = Net(background_gate=opt.background_gate, gate_levels=opt.gate_levels,
                         splgmamba=opt.splgmamba,
                         mamba_window_size=opt.mamba_window_size, mamba_state_dim=opt.mamba_state_dim,
                         mamba_drop_path=opt.mamba_drop_path,
                         mamba_backend=opt.mamba_backend,
                         semantic_orth=opt.semantic_orth).to(device)
        print(f'Model configuration: {self.model.model_config}', flush=True)
        self.text_encoder = TextEncoder().to(device)

        # Resolve CLIP special/template token IDs once for deterministic DBP word masking
        tokenizer = CLIPTokenizer.from_pretrained('./clip-vit-base-patch16')
        self.bos_token_id = tokenizer.bos_token_id
        self.eos_token_id = tokenizer.eos_token_id
        with_ids = tokenizer.encode('with', add_special_tokens=False)
        self.with_token_id = with_ids[0] if with_ids else 593
        boilerplate_ids = []
        for word in ('an', 'infrared', 'image', 'with'):
            ids = tokenizer.encode(word, add_special_tokens=False)
            if len(ids) == 1:
                boilerplate_ids.append(ids[0])
        self.boilerplate_token_ids = tuple(boilerplate_ids)

        self.epoch_state = 0
        if opt.resume:
            if os.path.exists(opt.resume):
                print(f"==> Loading resume checkpoint: {opt.resume}")
                ckpt = torch.load(opt.resume, map_location='cpu', weights_only=False)
                self.model.validate_checkpoint_config(ckpt.get('model_config'))
                self.model.load_state_dict(ckpt['state_dict'])
                self.epoch_state = ckpt['epoch']
                if opt.scheduler_settings and 'step' in opt.scheduler_settings:
                    opt.scheduler_settings['step'] = [
                        s - ckpt['epoch'] for s in opt.scheduler_settings['step']
                        if s > ckpt['epoch']
                    ]
                    if not opt.scheduler_settings['step']:
                        opt.scheduler_settings['step'] = [opt.epochs]
                print(f"==> Resumed successfully, starting from epoch {self.epoch_state}.")
            else:
                raise FileNotFoundError(f"Resume checkpoint not found: {opt.resume}")

        if opt.pretrained:
            if os.path.exists(opt.pretrained):
                print(f"==> Loading pretrained weights: {opt.pretrained}")
                ckpt = torch.load(opt.pretrained, map_location='cpu', weights_only=False)
                self.model.load_pretrained(ckpt['state_dict'], ckpt.get('model_config'))
            else:
                raise FileNotFoundError(f"Pretrained checkpoint not found: {opt.pretrained}")
        if self.train_gate_only:
            self.model.requires_grad_(False)
            if self.model.model.background_gates is not None:
                self.model.model.background_gates.requires_grad_(True)
            if self.model.model.semantic_decoupler is not None:
                self.model.model.semantic_decoupler.requires_grad_(True)
        self.model = torch.nn.DataParallel(self.model)

        if opt.optimizer_settings is None or opt.scheduler_name is None or opt.scheduler_settings is None:
            if opt.optimizer_name == 'AdamW':
                if opt.optimizer_settings is None:
                    opt.optimizer_settings = {'lr': 5e-4, 'weight_decay': 1e-4}
                if opt.scheduler_name is None:
                    opt.scheduler_name = 'CosineAnnealingLR'
                if opt.scheduler_settings is None:
                    opt.scheduler_settings = {'epochs': opt.epochs, 'min_lr': 1e-6}
            elif opt.optimizer_name == 'Adam':
                if opt.optimizer_settings is None:
                    opt.optimizer_settings = {'lr': 5e-4}
                if opt.scheduler_name is None:
                    opt.scheduler_name = 'MultiStepLR'
                if opt.scheduler_settings is None:
                    opt.scheduler_settings = {'epochs': opt.epochs, 'step': [200, 400], 'gamma': 0.1}
            elif opt.optimizer_name == 'Adagrad':
                if opt.optimizer_settings is None:
                    opt.optimizer_settings = {'lr': 0.05}
                if opt.scheduler_name is None:
                    opt.scheduler_name = 'CosineAnnealingLR'
                if opt.scheduler_settings is None:
                    opt.scheduler_settings = {'epochs': opt.epochs, 'min_lr': 1e-5}
            else:
                raise NotImplementedError(f"Unsupported optimizer: {opt.optimizer_name}")

        self.optimizer, self.scheduler = get_optimizer(
            self.model, opt.optimizer_name, opt.scheduler_name,
            opt.optimizer_settings, opt.scheduler_settings)

        self.savename = opt.name + '-' + time.strftime('%Y-%m-%d-%H-%M-%S', time.localtime(time.time()))
        if self.mode == 'train':
            self.savename += '-' + opt.trainset
        else:
            self.savename += '-' + '/'.join(opt.testset)

        if self.mode == 'train':
            self.writer = SummaryWriter(f'./tf-logs/{self.savename}')
            self.save_folder = f'./Weights/{self.savename}'
            if not osp.exists(self.save_folder):
                os.makedirs(self.save_folder)

        self.opt = opt

    def predict(self, data, text_ids_fg, l_mask_fg, text_ids_bg, l_mask_bg, *clutter,
                return_clutter_map=False):
        data = data.to(self.device)
        if text_ids_fg.dim() == 3:
            text_ids_fg = text_ids_fg.squeeze(1)
        if text_ids_bg.dim() == 3:
            text_ids_bg = text_ids_bg.squeeze(1)
        if l_mask_fg.dim() == 3:
            l_mask_fg = l_mask_fg.squeeze(1)
        if l_mask_bg.dim() == 3:
            l_mask_bg = l_mask_bg.squeeze(1)
        text_ids_fg = text_ids_fg.to(self.device)
        text_ids_bg = text_ids_bg.to(self.device)
        l_mask_fg = l_mask_fg.to(self.device)
        l_mask_bg = l_mask_bg.to(self.device)

        bg_sequence, text_eot = self.text_encoder(text_ids_bg, l_mask_bg)
        text_sequence, fg_eot = self.text_encoder(text_ids_fg, l_mask_fg)

        clutter_text = clutter_present = None
        if clutter:
            clutter_ids, clutter_mask, present = clutter
            if present.any():
                if clutter_ids.dim() == 3:
                    clutter_ids = clutter_ids.squeeze(1)
                if clutter_mask.dim() == 3:
                    clutter_mask = clutter_mask.squeeze(1)
                _, clutter_text = self.text_encoder(clutter_ids.to(self.device),
                                                    clutter_mask.to(self.device))
                clutter_present = present.to(self.device)

        if self.opt.semantic_orth:
            bg_token_mask = build_bg_token_mask(
                text_ids_bg,
                l_mask_bg,
                scope=self.opt.bg_token_scope,
                bos_token_id=self.bos_token_id,
                eos_token_id=self.eos_token_id,
                with_token_id=self.with_token_id,
                boilerplate_token_ids=self.boilerplate_token_ids,
            )
            return self.model(
                data, text_sequence, l_mask_fg, text_eot, l_mask_bg,
                clutter_text=clutter_text, clutter_present=clutter_present,
                return_clutter_map=return_clutter_map,
                bg_sequence=bg_sequence, bg_token_mask=bg_token_mask, fg_eot=fg_eot,
            )
        return self.model(data, text_sequence, l_mask_fg, text_eot, l_mask_bg,
                          clutter_text=clutter_text, clutter_present=clutter_present,
                          return_clutter_map=return_clutter_map)

    def train(self, epoch):
        tic = timeit.default_timer()
        if self.train_gate_only:
            self.model.eval()
            if self.model.module.model.background_gates is not None:
                self.model.module.model.background_gates.train()
            if self.model.module.model.semantic_decoupler is not None:
                self.model.module.model.semantic_decoupler.train()
        else:
            self.model.train()
        train_loss = 0

        for data, mask, *text in self.train_loader:
            labels = mask.to(self.device)
            pred = self.predict(data, *text)
            loss = self.model.module.loss(pred, labels)
            train_loss += loss.detach().cpu()

            self.optimizer.zero_grad()
            loss.backward()
            if self.opt.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.opt.grad_clip)
            self.optimizer.step()

        current_lr = self.optimizer.param_groups[0]['lr']
        self.scheduler.step()
        train_loss /= len(self.train_loader)

        self.writer.add_scalar('train_loss', train_loss, epoch)
        self.writer.add_scalar('lr', current_lr, epoch)
        toc = timeit.default_timer()
        print('Train epoch {:03d} on {}, loss: {:.4f}, lr: {:.6f}, time {}m{}s.'.format(
            epoch, self.trainset, train_loss, current_lr, int((toc - tic) // 60), int(toc - tic) % 60), flush=True)

    def test(self, epoch):
        self.model.eval()
        improved_primary = False

        for dkey in self.val_loaders.keys():
            tic = timeit.default_timer()

            fn_mIoU = mIoU()
            fn_PD_FA = PD_FA()

            with torch.no_grad():
                for data, mask, size, _, *text in self.val_loaders[dkey]:
                    pred = self.predict(data, *text)
                    pred = pred[:, :, :size[0], :size[1]]
                    mask_crop = mask[:, :, :size[0], :size[1]]
                    fn_mIoU.update((pred > self.opt.threshold).cpu(), mask_crop)
                    fn_PD_FA.update((pred[0, 0] > self.opt.threshold).cpu(), mask_crop[0, 0], size)

            eval_pixAcc, eval_mIoU = fn_mIoU.get()
            eval_Pd, eval_Fa = fn_PD_FA.get()
            _, eval_nIoU = fn_mIoU.get_single()

            all_log_path = osp.join(self.save_folder, f'metrics_all_epochs_{dkey}.log')
            with open(all_log_path, 'a') as f:
                f.write('{} - {:04d}\t - pixAcc {:.4f}\t - mIoU {:.4f}\t nIoU {:.4f}\t - PD {:.4f}\t - FA {:.4f}\n'
                        .format(time.strftime('%Y-%m-%d-%H-%M-%S', time.localtime(time.time())),
                                epoch, eval_pixAcc * 1e2, eval_mIoU * 1e2, eval_nIoU * 1e2,
                                eval_Pd * 1e2, eval_Fa * 1e6))

            if self.mode == 'train':
                self.writer.add_scalar(f'eval-{dkey}-pixAcc', eval_pixAcc * 1e2, epoch)
                self.writer.add_scalar(f'eval-{dkey}-mIoU', eval_mIoU * 1e2, epoch)
                self.writer.add_scalar(f'eval-{dkey}-nIoU', eval_nIoU * 1e2, epoch)
                self.writer.add_scalar(f'eval-{dkey}-Pd', eval_Pd * 1e2, epoch)
                self.writer.add_scalar(f'eval-{dkey}-Fa', eval_Fa * 1e6, epoch)

                if eval_mIoU > self.best_metric_mIoU[dkey]:
                    self.best_metric_mIoU[dkey] = eval_mIoU
                    self.best_epoch_mIoU[dkey] = epoch
                    if dkey == self.trainset:
                        improved_primary = True
                    save_checkpoint({
                        'epoch': epoch + 1,
                        'state_dict': self.model.module.state_dict(),
                        'model_config': self.model.module.model_config,
                        'eval_pixAcc': eval_pixAcc,
                        'eval_mIoU': eval_mIoU,
                        'eval_nIoU': eval_nIoU,
                        'eval_Pd': eval_Pd,
                        'eval_Fa': eval_Fa},
                        osp.join(self.save_folder, f'best_mIoU_on_{dkey}.pth.tar'))
                    with open(osp.join(self.save_folder, f'metrics_mIoU_on_{dkey}.log'), 'a') as f:
                        f.write('{} - {:04d}\t - pixAcc {:.4f}\t - mIoU {:.4f}\t nIoU {:.4f}\t - PD {:.4f}\t - FA {:.4f}\n'
                                .format(time.strftime('%Y-%m-%d-%H-%M-%S', time.localtime(time.time())),
                                        epoch, eval_pixAcc * 1e2, eval_mIoU * 1e2, eval_nIoU * 1e2,
                                        eval_Pd * 1e2, eval_Fa * 1e6))

                if eval_nIoU > self.best_metric_nIoU[dkey]:
                    self.best_metric_nIoU[dkey] = eval_nIoU
                    save_checkpoint({
                        'epoch': epoch + 1,
                        'state_dict': self.model.module.state_dict(),
                        'model_config': self.model.module.model_config,
                        'eval_pixAcc': eval_pixAcc,
                        'eval_mIoU': eval_mIoU,
                        'eval_nIoU': eval_nIoU,
                        'eval_Pd': eval_Pd,
                        'eval_Fa': eval_Fa},
                        osp.join(self.save_folder, f'best_nIoU_on_{dkey}.pth.tar'))
                    with open(osp.join(self.save_folder, f'metrics_nIoU_on_{dkey}.log'), 'a') as f:
                        f.write('{} - {:04d}\t - pixAcc {:.4f}\t - mIoU {:.4f}\t nIoU {:.4f}\t - PD {:.4f}\t - FA {:.4f}\n'
                                .format(time.strftime('%Y-%m-%d-%H-%M-%S', time.localtime(time.time())),
                                        epoch, eval_pixAcc * 1e2, eval_mIoU * 1e2, eval_nIoU * 1e2,
                                        eval_Pd * 1e2, eval_Fa * 1e6))

            toc = timeit.default_timer()
            print('Eval on {}, time {}m{}s.'.format(dkey, int((toc - tic) // 60), int(toc - tic) % 60))
            print('pixAcc: {:.4f}  mIoU: {:.4f}  Best_mIoU: {:.4f}'.format(
                eval_pixAcc * 1e2, eval_mIoU * 1e2, self.best_metric_mIoU[dkey] * 1e2))
            print('nIoU: {:.4f}  Best_nIoU: {:.4f}'.format(
                eval_nIoU * 1e2, self.best_metric_nIoU[dkey] * 1e2))
            print('Pd: {:.4f}  Fa: {:.4f} (x1e-6)'.format(eval_Pd * 1e2, eval_Fa * 1e6))
            print('', flush=True)

        return improved_primary

    def inference(self, save_output=True):
        ToImg = transforms.ToPILImage()

        ckpt = torch.load(self.opt.ckpt, map_location='cpu', weights_only=False)
        self.model.module.validate_checkpoint_config(ckpt.get('model_config'))
        self.model.module.load_state_dict(ckpt['state_dict'])
        self.model.eval()

        for dkey in self.val_loaders.keys():
            tic = timeit.default_timer()

            fn_mIoU = mIoU()
            fn_PD_FA = PD_FA()

            output_path = f'./outputs/{self.savename}/pngs'
            save_clutter_maps = save_output and self.opt.background_gate

            if save_output:
                if not osp.exists(output_path):
                    os.makedirs(output_path)
            if save_clutter_maps:
                clutter_output = f'./outputs/{self.savename}/background_maps/{dkey}'
                os.makedirs(clutter_output, exist_ok=True)

            with torch.no_grad():
                for data, mask, size, filename, *text in self.val_loaders[dkey]:
                    result = self.predict(data, *text, return_clutter_map=save_clutter_maps)
                    if save_clutter_maps:
                        pred, clutter_map = result
                    else:
                        pred = result
                    pred = pred[:, :, :size[0], :size[1]]
                    mask_crop = mask[:, :, :size[0], :size[1]]

                    fn_mIoU.update((pred > self.opt.threshold).cpu(), mask_crop)
                    fn_PD_FA.update((pred[0, 0] > self.opt.threshold).cpu(), mask_crop[0, 0], size)

                    if save_output:
                        for j_ in range(pred.shape[0]):
                            j_pred_bin = (pred[j_].detach().cpu() > self.opt.threshold).float()
                            ToImg(j_pred_bin).save(osp.join(output_path, filename[j_] + '.png'))
                            if save_clutter_maps and text[-1][j_]:
                                scores = clutter_map[j_, :, :size[0], :size[1]].cpu()
                                ToImg(scores).save(osp.join(clutter_output, filename[j_] + '.png'))

            eval_pixAcc, eval_mIoU = fn_mIoU.get()
            eval_Pd, eval_Fa = fn_PD_FA.get()
            _, eval_nIoU = fn_mIoU.get_single()
            toc = timeit.default_timer()

            print('=========================')
            print('Inference on {}, time {}m{}s'.format(dkey, int((toc - tic) // 60), int(toc - tic) % 60))
            print('pixAcc: {:.4f}  mIoU: {:.4f}  nIoU: {:.4f}'.format(eval_pixAcc * 1e2, eval_mIoU * 1e2, eval_nIoU * 1e2))
            print('Pd: {:.4f}  Fa: {:.4f} (x1e-6)'.format(eval_Pd * 1e2, eval_Fa * 1e6))
            print('', flush=True)


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="PyTorch ADGNet gate-fv12 + SPLGMamba-v2 + Scheme-B")
    parser.add_argument("--name", default='ADGNet', help="experiment description")

    parser.add_argument("--trainset", default='IRSTD-1K',
                        help="dataset: 'SIRST', 'NUDT-SIRST', 'IRSTD-1K'")
    parser.add_argument("--testset", default='IRSTD-1K',
                        help="dataset: 'SIRST', 'NUDT-SIRST', 'IRSTD-1K'")

    parser.add_argument("--img_norm_cfg", default=None, type=dict,
                        help="custom img_norm_cfg dict, default=None (auto-detect per dataset)")
    parser.add_argument("--img_norm_cfg_mean", default=None, type=float,
                        help="custom mean for img_norm_cfg")
    parser.add_argument("--img_norm_cfg_std", default=None, type=float,
                        help="custom std for img_norm_cfg")

    parser.add_argument("--dataset_dir", default='/root/autodl-tmp/ADGNet/datasets',
                        type=str, help="path to dataset directory")

    parser.add_argument("--batchSize", type=int, default=16, help="training batch size")

    parser.add_argument("--resume", default=None, type=str, help="resume checkpoint path")
    parser.add_argument("--pretrained", default=None, type=str, help="pretrained checkpoint path")
    parser.add_argument("--ckpt", default=None, type=str, help="inference checkpoint path (--mode test)")
    parser.add_argument("--background-gate", action='store_true', help="enable background phrase spatial gate(s)")
    parser.add_argument("--gate-levels", default="1,2", type=str,
                        help="comma-separated skip levels to gate (subset of 1,2,3,4; default: 1,2)")
    parser.add_argument("--clutter-captions", help="JSON object mapping dataset names to image IDs and clutter phrases")
    parser.add_argument("--train-gate-only", action='store_true', help="freeze the original ADGNet parameters")
    parser.add_argument("--splgmamba", action='store_true', help="enable SDR, local/global Mamba and gated cross-scale fusion")
    parser.add_argument("--mamba-window-size", type=int, default=8, help="shallow non-overlapping window width")
    parser.add_argument("--mamba-state-dim", type=int, default=8, help="selective state dimension")
    parser.add_argument("--mamba-drop-path", type=float, default=0.1, help="stochastic depth rate for Mamba blocks")
    parser.add_argument("--mamba-backend", choices=('auto', 'torch', 'cuda'), default='auto',
                        help="auto uses the CUDA selective scan on GPU; torch is for small CPU checks")

    # Scheme B options (enabled by default on this branch; --no-semantic-orth disables)
    parser.add_argument("--semantic-orth", dest="semantic_orth", action="store_true", default=True,
                        help="enable Scheme B pre-ADBI dual-text semantic orthogonal decoupling (default: enabled)")
    parser.add_argument("--no-semantic-orth", dest="semantic_orth", action="store_false",
                        help="disable Scheme B decoupler")
    parser.add_argument("--bg-token-scope", choices=("clutter", "content", "valid"), default="clutter",
                        help="which DBP word tokens participate in orthogonal clutter pooling (default: clutter)")

    parser.add_argument("--grad-clip", type=float, default=0.0, help="max gradient norm clipping (0 disables)")

    parser.add_argument("--epochs", type=int, default=350, help="number of training epochs")
    parser.add_argument("--optimizer_name", default='AdamW', type=str, help="AdamW, Adam, Adagrad, SGD")
    parser.add_argument("--optimizer_settings", default=None, type=str, help="optimizer settings (JSON string)")
    parser.add_argument("--scheduler_name", default=None, type=str, help="CosineAnnealingLR, MultiStepLR")
    parser.add_argument("--scheduler_settings", default=None, type=str, help="scheduler settings (JSON string)")

    parser.add_argument("--num_workers", type=int, default=4, help="data loader workers")
    parser.add_argument("--threshold", type=float, default=0.5, help="binary threshold for inference")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--early_stop_patience", type=int, default=0,
                        help="stop if val mIoU does not improve for N epochs (0 disables)")
    parser.add_argument("--deterministic_warn_only", action='store_true',
                        help="set torch.use_deterministic_algorithms(True, warn_only=True)")

    parser.add_argument("--mode", type=str, default='train', help="train or test")
    parser.add_argument("--test_freq", type=int, default=5, help="evaluation frequency (epochs)")
    args = parser.parse_args()

    if args.clutter_captions and not args.background_gate:
        parser.error('--clutter-captions requires --background-gate')
    if args.background_gate and args.mode == 'train' and not args.clutter_captions:
        parser.error('Training with --background-gate requires --clutter-captions')
    if args.train_gate_only and (
        not args.background_gate or args.mode != 'train' or not (args.pretrained or args.resume)
    ):
        parser.error('--train-gate-only requires --background-gate and --pretrained or --resume in train mode')

    try:
        parsed_levels = tuple(sorted(set(int(x.strip()) for x in args.gate_levels.split(',') if x.strip())))
    except ValueError:
        parser.error(f'--gate-levels must be comma-separated integers in 1..4, got: {args.gate_levels}')
    if not parsed_levels or any(lvl not in (1, 2, 3, 4) for lvl in parsed_levels):
        parser.error(f'--gate-levels must be a non-empty subset of 1,2,3,4, got: {args.gate_levels}')
    args.gate_levels = parsed_levels

    if args.mamba_window_size < 1 or args.mamba_state_dim < 1:
        parser.error('Mamba window size and state dimension must be positive')
    if args.splgmamba and args.mamba_backend in ('auto', 'cuda') and torch.cuda.is_available():
        from model.SPLGMamba import _cuda_selective_scan
        _cuda_selective_scan()

    args.testset = args.testset.split('/')

    for attr in ('optimizer_settings', 'scheduler_settings'):
        val = getattr(args, attr)
        if isinstance(val, str):
            setattr(args, attr, _json.loads(val))

    if args.img_norm_cfg_mean is not None and args.img_norm_cfg_std is not None:
        args.img_norm_cfg = dict()
        args.img_norm_cfg['mean'] = args.img_norm_cfg_mean
        args.img_norm_cfg['std'] = args.img_norm_cfg_std

    print('///////////////////////////////////////////////////////')
    print(args, flush=True)

    trainer = Trainer(args)

    if trainer.mode == 'train':
        print('\n========== Training ==========', flush=True)
        for epoch in range(trainer.epoch_state, args.epochs):
            trainer.train(epoch)
            if (epoch + 1) % args.test_freq == 0 or (epoch + 1) == args.epochs:
                print('-----------------------', flush=True)
                trainer.test(epoch)
                if args.early_stop_patience > 0 and trainer.best_epoch_mIoU.get(args.trainset, -1) >= 0:
                    epochs_since_best = epoch - trainer.best_epoch_mIoU[args.trainset]
                    if epochs_since_best >= args.early_stop_patience:
                        print(
                            f'Early stopping triggered at epoch {epoch:03d}: '
                            f'no val mIoU improvement on {args.trainset} for {epochs_since_best} epochs '
                            f'(best {trainer.best_metric_mIoU[args.trainset] * 1e2:.4f} at epoch '
                            f'{trainer.best_epoch_mIoU[args.trainset]:03d}).',
                            flush=True,
                        )
                        break

    if args.ckpt:
        print('\n========== Inference ==========', flush=True)
        trainer.inference()
