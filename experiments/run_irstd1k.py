"""Run ADGNet + Fv1+Fv2 background spatial gate + SPLGMamba-v2 + Scheme B on the fixed IRSTD-1K Phase-1 protocol."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
VARIANT = "gate_fv12_splgmamba_v2_scheme_b"
GATE_LEVELS = "1,2"
DEFAULT_BG_TOKEN_SCOPE = "clutter"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "test"))
    parser.add_argument("--prepared", type=Path, required=True, help="Directory prepared by prepare_irstd1k.py")
    parser.add_argument("--clip", type=Path, required=True, help="Existing clip-vit-base-patch16 directory")
    parser.add_argument("--run-dir", type=Path, required=True, help="New output directory")
    parser.add_argument("--gpu", default="0", help="CUDA device index or GPU UUID")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible training")
    parser.add_argument("--epochs", type=int, default=350, help="Number of training epochs (default: 350)")
    parser.add_argument("--test-freq", type=int, default=5, help="Validation frequency in epochs (default: 5)")
    parser.add_argument("--early-stop-patience", type=int, default=0,
                        help="Early stopping patience in epochs on val mIoU (0 disables, default: 0)")
    parser.add_argument("--mamba-window-size", type=int, default=8)
    parser.add_argument("--mamba-state-dim", type=int, default=8)
    parser.add_argument("--mamba-drop-path", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--bg-token-scope", choices=("clutter", "content", "valid"), default=DEFAULT_BG_TOKEN_SCOPE,
                        help=f"DBP word token scope for Scheme B orthogonal pooling (default: {DEFAULT_BG_TOKEN_SCOPE})")
    parser.add_argument("--ckpt", type=Path, help="Checkpoint to evaluate; required in test mode")
    args = parser.parse_args()

    if args.mamba_window_size < 1 or args.mamba_state_dim < 1:
        parser.error("Mamba window size and state dimension must be positive")
    if args.mode == "test" and args.ckpt is None:
        parser.error("--ckpt is required in test mode")
    if args.mode == "train" and args.ckpt is not None:
        parser.error("--ckpt is only accepted in test mode")

    prepared = args.prepared.resolve(strict=True)
    clip = args.clip.resolve(strict=True)
    if not clip.is_dir():
        parser.error("--clip must be a directory")
    ckpt = args.ckpt.resolve(strict=True) if args.ckpt else None
    run_dir = args.run_dir.resolve()
    if run_dir.exists():
        parser.error(f"Output already exists; choose a new directory: {run_dir}")

    dataset_dir = prepared / ("trainval" if args.mode == "train" else "test")
    if not (dataset_dir / "IRSTD-1K/img_idx/test_IRSTD-1K.txt").is_file():
        parser.error(f"Missing prepared dataset: {dataset_dir}")
    captions = prepared / ("trainval_clutter.json" if args.mode == "train" else "test_clutter.json")
    if not captions.is_file():
        parser.error(f"Missing Fv1+Fv2 gate captions: {captions} (run prepare_irstd1k.py from this branch)")

    run_dir.mkdir(parents=True)
    (run_dir / "clip-vit-base-patch16").symlink_to(clip, target_is_directory=True)

    name = f"IRSTD1K_{VARIANT}_bs16_s{args.seed}" if args.mode == "train" else f"IRSTD1K_{VARIANT}_test"
    command = [
        sys.executable, "-u", "-B", str(ROOT / "train.py"),
        "--name", name, "--mode", args.mode, "--trainset", "IRSTD-1K", "--testset", "IRSTD-1K",
        "--dataset_dir", str(dataset_dir), "--batchSize", "16", "--num_workers", "4",
        "--seed", str(args.seed), "--threshold", "0.5",
        "--background-gate", "--gate-levels", GATE_LEVELS, "--clutter-captions", str(captions),
        "--splgmamba",
        "--mamba-window-size", str(args.mamba_window_size),
        "--mamba-state-dim", str(args.mamba_state_dim),
        "--mamba-drop-path", str(args.mamba_drop_path),
        "--mamba-backend", "cuda",
        "--semantic-orth",
        "--bg-token-scope", str(args.bg_token_scope),
    ]
    if args.mode == "train":
        command += [
            "--epochs", str(args.epochs),
            "--test_freq", str(args.test_freq),
            "--early_stop_patience", str(args.early_stop_patience),
            "--grad-clip", str(args.grad_clip),
            "--optimizer_name", "AdamW",
            "--optimizer_settings", json.dumps({"lr": 0.0005, "weight_decay": 0.0001}),
            "--scheduler_name", "CosineAnnealingLRw10",
            "--scheduler_settings", json.dumps({"epochs": args.epochs, "min_lr": 1e-6}),
        ]
    else:
        command += ["--ckpt", str(ckpt)]

    environment = os.environ.copy()
    environment.update(
        CUDA_VISIBLE_DEVICES=args.gpu,
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        TOKENIZERS_PARALLELISM="false",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        PYTHONHASHSEED=str(args.seed),
    )
    (run_dir / "command.json").write_text(json.dumps(command, indent=2) + "\n", encoding="utf-8")
    log_path = run_dir / f"{args.mode}.log"
    with log_path.open("wb") as log:
        print(f"Running {VARIANT} {args.mode} (seed={args.seed}, gpu={args.gpu}); log: {log_path}", flush=True)
        subprocess.run(command, cwd=run_dir, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)

    if args.mode == "train":
        checkpoints = list((run_dir / "Weights").rglob("best_mIoU_on_IRSTD-1K.pth.tar"))
        if len(checkpoints) != 1:
            raise RuntimeError(f"Expected one best validation checkpoint, found {len(checkpoints)}")
        (run_dir / "selected_checkpoint").write_text(str(checkpoints[0]) + "\n", encoding="utf-8")
        print(f"Best validation checkpoint: {checkpoints[0]}")
        niou_ckpts = list((run_dir / "Weights").rglob("best_nIoU_on_IRSTD-1K.pth.tar"))
        if len(niou_ckpts) == 1:
            (run_dir / "selected_checkpoint_nIoU").write_text(str(niou_ckpts[0]) + "\n", encoding="utf-8")
            print(f"Best nIoU validation checkpoint: {niou_ckpts[0]}")
    print(log_path.read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
