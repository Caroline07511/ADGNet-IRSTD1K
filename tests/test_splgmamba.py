"""Engineering checks for the SPLGMamba-v2 ADGNet extension.

Run from the repository root: python -m unittest discover -s tests -v
These synthetic checks verify mathematical contracts, gradient flow, optimizer
grouping, checkpoint config validation, and runner command assembly.
"""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from net import Net
from utils import get_optimizer
from experiments import run_irstd1k
from model.SPLGMamba import (SmoothDetailRecalibration, LocalGlobalMamba,
                             GatedCrossScaleFusion, selective_scan_torch,
                             window_partition, window_reverse,
                             _cuda_selective_scan)


ENHANCED_OPTIONS = dict(background_gate=True, splgmamba=True,
                        mamba_backend="torch", mamba_window_size=8,
                        mamba_state_dim=8, mamba_drop_path=0.1)
NEW_PREFIXES = ("model.splg_skips.", "model.splg_bottleneck.",
                "model.cross_scale_fusions.")


def model_inputs(batch=2, height=32, width=32):
    return (torch.randn(batch, 1, height, width),
            torch.randn(batch, 5, 512), torch.ones(batch, 5),
            torch.randn(batch, 512), torch.ones(batch, 1))


def recurrence_oracle(u, delta, A, B, C, D):
    """Independent channel-wise recurrence, without grouped reshapes/einsums."""
    if B.ndim == 3:
        B, C = B[:, None], C[:, None]
    batches, channels, length = u.shape
    channels_per_group = channels // B.shape[1]
    batch_outputs = []
    for batch in range(batches):
        channel_outputs = []
        for channel in range(channels):
            group = channel // channels_per_group
            state = torch.zeros_like(A[channel])
            series = []
            for step in range(length):
                dt = delta[batch, channel, step]
                value = u[batch, channel, step]
                state = (torch.exp(dt * A[channel]) * state
                         + dt * value * B[batch, group, :, step])
                series.append(torch.dot(C[batch, group, :, step], state)
                              + D[channel] * value)
            channel_outputs.append(torch.stack(series))
        batch_outputs.append(torch.stack(channel_outputs))
    return torch.stack(batch_outputs)


class SelectiveStateTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)

    def scan_inputs(self):
        return (torch.randn(2, 8, 11), torch.rand(2, 8, 11) * 0.2,
                -torch.rand(8, 3), torch.randn(2, 4, 3, 11),
                torch.randn(2, 4, 3, 11), torch.randn(8))

    def test_grouped_recurrence_and_all_input_gradients_match_oracle(self):
        actual_inputs = tuple(value.requires_grad_() for value in self.scan_inputs())
        expected_inputs = tuple(value.detach().clone().requires_grad_()
                                for value in actual_inputs)
        actual = selective_scan_torch(*actual_inputs)
        expected = recurrence_oracle(*expected_inputs)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        weights = torch.randn_like(actual)
        actual_grad = torch.autograd.grad((actual * weights).sum(), actual_inputs)
        expected_grad = torch.autograd.grad((expected * weights).sum(), expected_inputs)
        for index, (first, second) in enumerate(zip(actual_grad, expected_grad)):
            with self.subTest(input=index):
                torch.testing.assert_close(first, second, rtol=3e-5, atol=3e-6)

        u, delta, A, B, C, D = self.scan_inputs()
        torch.testing.assert_close(
            selective_scan_torch(u, delta, A, B[:, 0], C[:, 0], D),
            recurrence_oracle(u, delta, A, B[:, 0], C[:, 0], D),
            rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(
            selective_scan_torch(u, torch.zeros_like(delta), A, B, C, D),
            u * D[None, :, None], rtol=0, atol=0)

    def test_window_inverse_and_cross_boundary_dwconv(self):
        image = torch.arange(2 * 3 * 9 * 13, dtype=torch.float32).reshape(2, 3, 9, 13)
        image.requires_grad_()
        windows, metadata = window_partition(image, 8)
        self.assertEqual(windows.shape, (8, 3, 8, 8))
        torch.testing.assert_close(windows[0], image[0, :, :8, :8], rtol=0, atol=0)
        restored = window_reverse(windows, 8, metadata)
        torch.testing.assert_close(restored, image, rtol=0, atol=0)
        restored.sum().backward()
        torch.testing.assert_close(image.grad, torch.ones_like(image), rtol=0, atol=0)

        # v2 runs 3x3 DWConv on signal s BEFORE window partitioning:
        # Perturbing column 7 (left of boundary) affects adjacent window [8:16] via
        # the 3x3 DWConv (column 8), while far non-adjacent window [16:24] stays independent.
        local = LocalGlobalMamba(4, local=True, window_size=8, backend="torch").eval()
        original = torch.randn(1, 4, 8, 24)
        changed = original.clone()
        changed[:, :, :, :8] += 3.0
        with torch.no_grad():
            before, after = local(original), local(changed)
        self.assertFalse(torch.equal(before[:, :, :, 8:16], after[:, :, :, 8:16]))
        torch.testing.assert_close(before[:, :, :, 16:], after[:, :, :, 16:], rtol=0, atol=0)

    def test_exact_identity_init_for_sdr_and_gcsf(self):
        sdr = SmoothDetailRecalibration(16).eval()
        x = torch.randn(2, 16, 16, 16)
        with torch.no_grad():
            torch.testing.assert_close(sdr(x), x, rtol=0, atol=0)

        gcsf = GatedCrossScaleFusion(32, 64).eval()
        lateral = torch.randn(2, 32, 16, 16)
        top = torch.randn(2, 64, 16, 16)
        with torch.no_grad():
            torch.testing.assert_close(gcsf(lateral, top), lateral, rtol=0, atol=0)

    def test_all_four_scan_directions_restore_spatial_coordinates(self):
        block = LocalGlobalMamba(3, local=False, backend="torch")
        image = torch.arange(2 * 3 * 5 * 7, dtype=torch.float32).reshape(2, 3, 5, 7)
        with patch("model.SPLGMamba.selective_scan_torch", side_effect=lambda u, *args: u):
            restored = block._scan(image)
        torch.testing.assert_close(restored, image, rtol=0, atol=0)

    def test_cuda_selective_scan_matches_reference_when_available(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable; CPU checks do not establish CUDA parity")
        try:
            from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
        except (ImportError, OSError) as error:
            self.skipTest(f"mamba-ssm CUDA extension unavailable: {error}")
        cpu_inputs = tuple(value.requires_grad_() for value in self.scan_inputs())
        cuda_inputs = tuple(value.detach().cuda().requires_grad_() for value in cpu_inputs)
        expected = selective_scan_torch(*cpu_inputs)
        actual = selective_scan_fn(*cuda_inputs, delta_softplus=False)
        torch.testing.assert_close(actual.cpu(), expected, rtol=5e-4, atol=5e-5)
        expected_grads = torch.autograd.grad(expected.square().sum(), cpu_inputs)
        actual_grads = torch.autograd.grad(actual.square().sum(), cuda_inputs)
        for first, second in zip(actual_grads, expected_grads):
            torch.testing.assert_close(first.cpu(), second, rtol=1e-3, atol=1e-4)

    def test_cuda_backend_rejects_cpu_and_reports_missing_extension(self):
        block = LocalGlobalMamba(3, local=False, backend="cuda")
        with self.assertRaisesRegex(RuntimeError, "requires CUDA input tensors"):
            block(torch.randn(1, 3, 4, 4))
        _cuda_selective_scan.cache_clear()
        try:
            with patch.dict(sys.modules, {"mamba_ssm.ops.selective_scan_interface": None}):
                with self.assertRaisesRegex(RuntimeError, "matching mamba-ssm"):
                    _cuda_selective_scan()
        finally:
            _cuda_selective_scan.cache_clear()


class ADGNetIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(42)

    def test_v2_hierarchy_assignment(self):
        model = Net(**ENHANCED_OPTIONS).model
        self.assertIsInstance(model.splg_skips[0], nn.Identity)
        self.assertTrue(model.splg_skips[1][1].local)
        self.assertEqual(model.splg_skips[1][1].window_size, 16)
        self.assertTrue(model.splg_skips[2][1].local)
        self.assertEqual(model.splg_skips[2][1].window_size, 8)
        self.assertFalse(model.splg_skips[3][1].local)
        self.assertFalse(model.splg_bottleneck.local)
        self.assertEqual(model.splg_skips[1][1].dt_rank, 4)

    def test_adamw_no_weight_decay_and_warmup_scheduler(self):
        model = Net(**ENHANCED_OPTIONS)
        opt, sched = get_optimizer(
            model, "AdamW", "CosineAnnealingLRw10",
            {"lr": 5e-4, "weight_decay": 1e-4},
            {"epochs": 350, "min_lr": 1e-6},
        )
        self.assertEqual(len(opt.param_groups), 2)
        self.assertEqual(opt.param_groups[0]["weight_decay"], 1e-4)
        self.assertEqual(opt.param_groups[1]["weight_decay"], 0.0)
        no_decay_ids = {id(p) for p in opt.param_groups[1]["params"]}
        for name, param in model.named_parameters():
            if any(key in name for key in ("A_log", ".D", "dt_proj_bias", "scan_scale", "res_scale", "gamma")):
                self.assertIn(id(param), no_decay_ids, f"{name} must have weight_decay=0")
        # Warmup starts at 0.1 * lr (non-zero!) and reaches lr at epoch 10
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 5e-5, places=8)
        for _ in range(10):
            sched.step()
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 5e-4, places=8)

    def test_full_network_backward_and_strict_roundtrip(self):
        model = Net(**ENHANCED_OPTIONS).train()
        inputs = model_inputs()
        extras = dict(clutter_text=torch.randn(2, 512),
                      clutter_present=torch.tensor([True, False]),
                      return_clutter_map=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)
        target = torch.zeros(2, 1, 32, 32)
        target[:, :, 15:17, 15:17] = 1

        # Step 1 wakes up zero-initialized residual scales (alpha=0, gamma=0);
        # Step 2 confirms every internal parameter receives finite non-zero gradients.
        for step in range(2):
            optimizer.zero_grad()
            prediction, clutter = model(*inputs, **extras)
            self.assertEqual(prediction.shape, (2, 1, 32, 32))
            self.assertEqual(clutter.shape, prediction.shape)
            self.assertTrue(torch.isfinite(prediction).all())
            self.assertTrue(((prediction >= 0) & (prediction <= 1)).all())
            self.assertEqual(torch.count_nonzero(clutter[1]).item(), 0)
            loss = model.loss(prediction, target)
            loss.backward()
            if step == 0:
                optimizer.step()

        families = list(model.model.splg_skips[1:]) + [model.model.splg_bottleneck]
        families += list(model.model.cross_scale_fusions)
        for index, family in enumerate(families):
            with self.subTest(family=index):
                parameters = list(family.parameters())
                self.assertTrue(parameters)
                for parameter in parameters:
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(sum(p.grad.abs().sum().item() for p in parameters), 0)

        representative = model.model.splg_skips[1][0]
        before = [p.detach().clone() for p in representative.parameters()]
        optimizer.step()
        self.assertTrue(any(not torch.equal(old, new) for old, new in
                            zip(before, representative.parameters())))

        restored = Net(**ENHANCED_OPTIONS).eval()
        restored.load_state_dict(model.state_dict(), strict=True)
        restored.validate_checkpoint_config(model.model_config)
        model.eval()
        with torch.no_grad():
            expected = model(*inputs, **extras)
            actual = restored(*inputs, **extras)
        for first, second in zip(expected, actual):
            torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_pretrained_migration_is_explicit_and_strict(self):
        source = Net(background_gate=True)
        target = Net(**ENHANCED_OPTIONS)
        initial_new = {name: value.clone() for name, value in target.state_dict().items()
                       if name.startswith(NEW_PREFIXES)}
        target.load_pretrained(source.state_dict())
        for name, value in source.state_dict().items():
            torch.testing.assert_close(target.state_dict()[name], value, rtol=0, atol=0)
        for name, value in initial_new.items():
            torch.testing.assert_close(target.state_dict()[name], value, rtol=0, atol=0)

        missing_old = dict(source.state_dict())
        del missing_old["model.conv0_0.0.conv1.weight"]
        with self.assertRaises((RuntimeError, ValueError)):
            target.load_pretrained(missing_old)

        complete = dict(target.state_dict())
        target.load_pretrained(complete, model_config=target.model_config)
        partial = dict(complete)
        del partial[next(name for name in partial if name.startswith(NEW_PREFIXES))]
        with self.assertRaises((RuntimeError, ValueError)):
            target.load_pretrained(partial, model_config=target.model_config)
        absent_new = {name: value for name, value in complete.items()
                      if not name.startswith(NEW_PREFIXES)}
        with self.assertRaises((RuntimeError, ValueError)):
            target.load_pretrained(absent_new, model_config=target.model_config)
        with self.assertRaises((RuntimeError, ValueError)):
            target.validate_checkpoint_config(None)
        mismatch = {**target.model_config, "mamba_window_size": 4}
        with self.assertRaises((RuntimeError, ValueError)):
            target.validate_checkpoint_config(mismatch)

    def test_disabled_extension_has_legacy_state_and_output_contract(self):
        original = Net(background_gate=True).eval()
        disabled = Net(background_gate=True, splgmamba=False).eval()
        disabled.load_state_dict(original.state_dict(), strict=True)
        self.assertFalse(any(name.startswith(NEW_PREFIXES) for name in disabled.state_dict()))
        inputs = model_inputs(batch=1)
        with torch.no_grad():
            expected = original(*inputs)
            actual = disabled(*inputs)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_runner_train_and_test_commands_keep_v2_protocol(self):
        with tempfile.TemporaryDirectory(prefix="adgnet-splgmamba-v2-tests-") as directory:
            root = Path(directory)
            prepared, clip = root / "prepared", root / "clip"
            clip.mkdir()
            for subset in ("trainval", "test"):
                indices = prepared / subset / "IRSTD-1K" / "img_idx"
                indices.mkdir(parents=True)
                (indices / "test_IRSTD-1K.txt").write_text("synthetic\n", encoding="utf-8")
                (prepared / f"{subset}_clutter.json").write_text("{}", encoding="utf-8")
            checkpoint = root / "selected.pth.tar"
            checkpoint.write_bytes(b"mock checkpoint")
            for mode in ("train", "test"):
                with self.subTest(mode=mode):
                    run_dir = root / mode
                    arguments = ["run_irstd1k.py", mode, "--prepared", str(prepared),
                                 "--clip", str(clip), "--run-dir", str(run_dir),
                                 "--gpu", "0", "--mamba-window-size", "8",
                                 "--mamba-state-dim", "8"]
                    if mode == "test":
                        arguments += ["--ckpt", str(checkpoint)]

                    def fake_subprocess(command, *, cwd, **kwargs):
                        if mode == "train":
                            selected = Path(cwd) / "Weights" / "synthetic" / "best_mIoU_on_IRSTD-1K.pth.tar"
                            selected.parent.mkdir(parents=True)
                            selected.write_bytes(b"mock checkpoint")

                    with patch.object(sys, "argv", arguments), \
                         patch.object(run_irstd1k.subprocess, "run", side_effect=fake_subprocess) as launch, \
                         patch.object(Path, "symlink_to"), redirect_stdout(io.StringIO()):
                        run_irstd1k.main()
                    launch.assert_called_once()
                    command = launch.call_args.args[0]
                    self.assertIn("--splgmamba", command)
                    self.assertIn("--background-gate", command)
                    self.assertEqual(command[command.index("--gate-levels") + 1], "1,2")
                    self.assertEqual(command[command.index("--mamba-drop-path") + 1], "0.1")
                    if mode == "train":
                        self.assertEqual(command[command.index("--grad-clip") + 1], "1.0")
                        self.assertEqual(command[command.index("--scheduler_name") + 1], "CosineAnnealingLRw10")



    def test_gate_fv12_and_splgmamba_v2_combined(self):
        torch.manual_seed(0)
        net = Net(background_gate=True, gate_levels=(1, 2), splgmamba=True,
                  mamba_window_size=4, mamba_state_dim=4, mamba_drop_path=0.0,
                  mamba_backend="torch")
        self.assertEqual(set(net.model.background_gates.keys()), {"1", "2"})
        self.assertEqual(net.model_config["gate_levels"], [1, 2])
        self.assertEqual(net.model_config["splgmamba_version"], "v2")

        img, text_seq, l_mask_fg, text_eot, l_mask_bg = model_inputs(batch=2)
        clutter_text = torch.randn(2, 512)
        clutter_present = torch.tensor([True, True])
        pred, clutter_map = net(img, text_seq, l_mask_fg, text_eot, l_mask_bg,
                                clutter_text=clutter_text, clutter_present=clutter_present,
                                return_clutter_map=True)
        self.assertEqual(pred.shape, (2, 1, img.shape[-2], img.shape[-1]))
        self.assertEqual(clutter_map.shape, (2, 1, img.shape[-2], img.shape[-1]))
        pred.sum().backward()

        for lvl in ("1", "2"):
            gate_grads = [p.grad for p in net.model.background_gates[lvl].parameters() if p.grad is not None]
            self.assertTrue(gate_grads, f"Missing gradients for background_gates[{lvl}]")
        splg_grads = [p.grad for p in net.model.splg_skips[1].parameters() if p.grad is not None]
        self.assertTrue(splg_grads, "Missing gradients for splg_skips[1]")

        net.validate_checkpoint_config(net.model_config)
        bad_cfg = {**net.model_config, "gate_levels": [1]}
        with self.assertRaises(ValueError):
            net.validate_checkpoint_config(bad_cfg)


if __name__ == "__main__":
    unittest.main()
