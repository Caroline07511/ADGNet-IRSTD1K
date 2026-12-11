"""Engineering tests for fusing standalone SPLGMamba-v2 and Scheme C (HardClutterCrossAttn).

Run from repository root:
    python -m unittest discover -s tests -v
"""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from experiments import run_irstd1k
from model.HardClutterCrossAttn import HardClutterCrossAttn, build_bg_token_mask
from net import Net
from utils import get_optimizer


FUSED_OPTIONS = dict(
    background_gate=False,
    splgmamba=True,
    mamba_backend="torch",
    mamba_window_size=8,
    mamba_state_dim=8,
    mamba_drop_path=0.1,
    hard_clutter_ca=True,
    ca_adapter_dim=32,
    ca_orth_value=True,
)


def fused_inputs(batch=2, height=32, width=32, seq_len=12):
    img = torch.randn(batch, 1, height, width)
    text_seq = torch.randn(batch, 6, 512)
    l_mask_fg = torch.ones(batch, 6)
    text_eot = torch.randn(batch, 512)
    l_mask_bg = torch.ones(batch, seq_len)
    bg_seq = torch.randn(batch, seq_len, 512)
    bg_mask = torch.zeros(batch, seq_len)
    bg_mask[:, 5:10] = 1.0
    fg_eot = torch.randn(batch, 512)
    return (img, text_seq, l_mask_fg, text_eot, l_mask_bg), dict(
        bg_sequence=bg_seq,
        bg_token_mask=bg_mask,
        fg_eot=fg_eot,
    )


class SPLGMambaSchemeCTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_step0_exact_identity_and_rng_init_parity_with_splgmamba_v2(self):
        torch.manual_seed(42)
        splg_only = Net(
            background_gate=False,
            splgmamba=True,
            mamba_backend="torch",
            hard_clutter_ca=False,
        ).eval()

        torch.manual_seed(42)
        fused = Net(**FUSED_OPTIONS).eval()

        # Verify every upstream parameter matches bit-for-bit under the same seed
        for name, param in splg_only.state_dict().items():
            torch.testing.assert_close(fused.state_dict()[name], param, rtol=0, atol=0)

        # Verify exact Scheme C parameter overhead (+16,898 params for adapter_dim=32)
        p_splg = sum(p.numel() for p in splg_only.parameters())
        p_fused = sum(p.numel() for p in fused.parameters())
        self.assertEqual(p_fused - p_splg, 16898)

        torch.manual_seed(123)
        base_in, ca_in = fused_inputs(batch=2, height=32, width=32)
        with torch.no_grad():
            out_splg = splg_only(*base_in)
            out_fused = fused(*base_in, **ca_in)
        torch.testing.assert_close(out_fused, out_splg, rtol=0, atol=0)

    def test_orthogonal_value_and_token_mask_scopes(self):
        torch.manual_seed(7)
        mod = HardClutterCrossAttn(text_dim=512, adapter_dim=32, orth_value=True)
        fg_eot = torch.randn(3, 512)
        bg_seq = torch.randn(3, 10, 512)
        bg_mask = torch.zeros(3, 10)
        bg_mask[:, 4:9] = 1.0
        bg_eot = torch.randn(3, 512)

        out, details = mod(fg_eot, bg_seq, bg_mask, bg_eot, return_details=True)
        # Step-0 identity
        torch.testing.assert_close(out, bg_eot, rtol=0, atol=0)
        # Orthogonality: |<F_bg^hard, u_tar>| < 1e-5
        u_tar = F.normalize(fg_eot, dim=-1)
        dot = (details["bg_hard"] * u_tar).sum(dim=-1).abs().max().item()
        self.assertLess(dot, 1e-5)

        # Token mask scopes: BOS=49406, "an"=550, "infrared"=14957, "sky"=100, "image"=2867,
        # "with"=593, "bright"=200, "cloud"=201, EOS=49407, PAD=0
        ids = torch.tensor([
            [49406, 550, 14957, 100, 2867, 593, 200, 201, 49407, 0],
            [49406, 550, 14957, 100, 2867, 200, 49407, 0, 0, 0],  # no "with" -> fallback
        ])
        l_mask = (ids != 0).long()
        m_clutter = build_bg_token_mask(ids, l_mask, scope="clutter")
        self.assertEqual(m_clutter[0].tolist(), [0, 0, 0, 0, 0, 0, 1, 1, 0, 0])
        self.assertEqual(m_clutter[1].tolist(), [0, 0, 0, 1, 0, 1, 0, 0, 0, 0])
        m_content = build_bg_token_mask(ids, l_mask, scope="content")
        self.assertEqual(m_content[0].tolist(), [0, 0, 0, 1, 0, 0, 1, 1, 0, 0])

    def test_fused_backward_gradients_and_optimizer_no_wd_groups(self):
        torch.manual_seed(42)
        model = Net(**FUSED_OPTIONS).train()
        opt, sched = get_optimizer(
            model, "AdamW", "CosineAnnealingLRw10",
            {"lr": 5e-4, "weight_decay": 1e-4},
            {"epochs": 350, "min_lr": 1e-6},
        )
        no_decay_ids = {id(p) for p in opt.param_groups[1]["params"]}
        decay_ids = {id(p) for p in opt.param_groups[0]["params"]}

        ca = model.model.hard_clutter_ca
        self.assertIn(id(ca.raw_gamma), no_decay_ids)
        self.assertIn(id(ca.logit_scale), no_decay_ids)
        self.assertIn(id(ca.qk_dim_weight), no_decay_ids)
        self.assertIn(id(ca.qk_proj.weight), decay_ids)

        for name, param in model.named_parameters():
            if any(k in name for k in ("A_log", ".D", "dt_proj_bias", "scan_scale", "res_scale", "gamma", "logit_scale")):
                self.assertIn(id(param), no_decay_ids, f"{name} must have weight_decay=0")

        base_in, ca_in = fused_inputs(batch=2, height=32, width=32)
        target = torch.zeros(2, 1, 32, 32)
        target[:, :, 14:18, 14:18] = 1.0

        # Step 0 wakes zero-init scales (SDR alpha=0, GCSF gamma=0, Scheme C raw_gamma=0);
        # Step 1 confirms finite non-zero gradients flow into every SPLGMamba-v2 and Scheme C parameter.
        for step in range(2):
            opt.zero_grad()
            pred = model(*base_in, **ca_in)
            self.assertEqual(pred.shape, (2, 1, 32, 32))
            self.assertTrue(torch.isfinite(pred).all())
            loss = model.loss(pred, target)
            loss.backward()
            if step == 0:
                opt.step()

        # Verify all Scheme C parameters have finite non-zero gradients
        for name, param in ca.named_parameters():
            self.assertIsNotNone(param.grad, f"Missing grad for hard_clutter_ca.{name}")
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().sum().item(), 0.0, f"Zero grad for hard_clutter_ca.{name}")

        # Verify all SPLGMamba-v2 families have finite non-zero gradients
        families = list(model.model.splg_skips[1:]) + [model.model.splg_bottleneck]
        families += list(model.model.cross_scale_fusions)
        for idx, family in enumerate(families):
            with self.subTest(family=idx):
                params = list(family.parameters())
                for p in params:
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(sum(p.grad.abs().sum().item() for p in params), 0.0)

        # Verify strict roundtrip checkpoint save/load
        restored = Net(**FUSED_OPTIONS).eval()
        restored.validate_checkpoint_config(model.model_config)
        restored.load_state_dict(model.state_dict(), strict=True)
        model.eval()
        with torch.no_grad():
            torch.testing.assert_close(restored(*base_in, **ca_in), model(*base_in, **ca_in), rtol=0, atol=0)

    def test_pretrained_migration_from_splgmamba_v2_and_strict_validation(self):
        torch.manual_seed(42)
        splg_only = Net(
            background_gate=False, splgmamba=True, mamba_backend="torch", hard_clutter_ca=False
        ).eval()
        # Simulate a legacy splgmamba-v2 checkpoint config (without hard_clutter_ca key)
        legacy_splg_cfg = {k: v for k, v in splg_only.model_config.items() if k != "hard_clutter_ca"}

        fused = Net(**FUSED_OPTIONS).eval()
        with redirect_stdout(io.StringIO()):
            fused.load_pretrained(splg_only.state_dict(), model_config=legacy_splg_cfg)

        base_in, ca_in = fused_inputs(batch=1, height=32, width=32)
        with torch.no_grad():
            torch.testing.assert_close(fused(*base_in, **ca_in), splg_only(*base_in), rtol=0, atol=0)

        # Strict resume/test must reject mismatched ca_adapter_dim or missing config
        with self.assertRaises(ValueError):
            fused.validate_checkpoint_config(None)
        with self.assertRaises(ValueError):
            fused.validate_checkpoint_config({**fused.model_config, "ca_adapter_dim": 16})
        with self.assertRaises(ValueError):
            fused.validate_checkpoint_config({**fused.model_config, "ca_orth_value": False})

    def test_runner_passes_both_splgmamba_and_scheme_c_flags(self):
        with tempfile.TemporaryDirectory(prefix="adgnet-splgmamba-scheme-c-") as directory:
            root = Path(directory)
            prepared, clip = root / "prepared", root / "clip"
            clip.mkdir()
            for subset in ("trainval", "test"):
                indices = prepared / subset / "IRSTD-1K" / "img_idx"
                indices.mkdir(parents=True)
                (indices / "test_IRSTD-1K.txt").write_text("synthetic\n", encoding="utf-8")
            checkpoint = root / "selected.pth.tar"
            checkpoint.write_bytes(b"mock checkpoint")

            for mode in ("train", "test"):
                with self.subTest(mode=mode):
                    run_dir = root / mode
                    argv = [
                        "run_irstd1k.py", mode,
                        "--prepared", str(prepared),
                        "--clip", str(clip),
                        "--run-dir", str(run_dir),
                        "--gpu", "2",
                    ]
                    if mode == "test":
                        argv += ["--ckpt", str(checkpoint)]

                    def fake_subprocess(command, *, cwd, **kwargs):
                        if mode == "train":
                            wdir = Path(cwd) / "Weights" / "synthetic"
                            wdir.mkdir(parents=True)
                            (wdir / "best_mIoU_on_IRSTD-1K.pth.tar").write_bytes(b"m")
                            (wdir / "best_nIoU_on_IRSTD-1K.pth.tar").write_bytes(b"n")

                    with patch.object(sys, "argv", argv), \
                         patch.object(run_irstd1k.subprocess, "run", side_effect=fake_subprocess) as launch, \
                         patch.object(Path, "symlink_to"), redirect_stdout(io.StringIO()):
                        run_irstd1k.main()

                    cmd = launch.call_args.args[0]
                    self.assertIn("--splgmamba", cmd)
                    self.assertIn("--hard-clutter-ca", cmd)
                    self.assertEqual(cmd[cmd.index("--ca-adapter-dim") + 1], "32")
                    self.assertIn("--orth-value", cmd)
                    self.assertEqual(cmd[cmd.index("--bg-token-scope") + 1], "clutter")
                    if mode == "train":
                        self.assertEqual(cmd[cmd.index("--grad-clip") + 1], "1.0")
                        self.assertEqual(cmd[cmd.index("--scheduler_name") + 1], "CosineAnnealingLRw10")
                        self.assertTrue((run_dir / "selected_checkpoint").is_file())
                        self.assertTrue((run_dir / "selected_niou_checkpoint").is_file())


if __name__ == "__main__":
    unittest.main()
