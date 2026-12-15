"""Run ADGNet + Scheme C + FD-CSB (Frequency-Decoupled Cross-Scale & Dual-Text Bridge)
with the fixed IRSTD-1K 720/80/201 Phase-1 protocol."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
VARIANT = "scheme_c_fdcsb_v2"
DEFAULT_BG_TOKEN_SCOPE = "clutter"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "test"))
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--clip", type=Path, required=True, help="Existing clip-vit-base-patch16 directory")
    parser.add_argument("--run-dir", type=Path, required=True, help="New output directory")
    parser.add_argument("--gpu", default="0", help="CUDA device index or GPU UUID")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible training")
    parser.add_argument("--epochs", type=int, default=350, help="Training epochs (default: 350)")
    parser.add_argument("--test-freq", type=int, default=5, help="Validation frequency in epochs (default: 5)")
    parser.add_argument("--early-stop-patience", type=int, default=0,
                        help="Early stopping patience in epochs on val mIoU (0 disables, default: 0)")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ca-adapter-dim", type=int, default=32,
                        help="Shared low-rank residual adapter width for Q/K (0 disables, default: 32)")
    parser.add_argument("--orth-value", dest="orth_value", action="store_true", default=True,
                        help="Remove target-parallel component from V before aggregation (default: enabled)")
    parser.add_argument("--no-orth-value", dest="orth_value", action="store_false",
                        help="Use raw F_bg^word directly as V")
    parser.add_argument("--bg-token-scope", choices=("clutter", "content", "valid"), default=DEFAULT_BG_TOKEN_SCOPE,
                        help=f"DBP word token scope for hard-clutter cross-attention (default: {DEFAULT_BG_TOKEN_SCOPE})")
    parser.add_argument("--fusion-type", choices=("adbi_afa", "fdcsb"), default="fdcsb",
                        help="Skip-connection fusion module (default: fdcsb replacing 4x ADBI+AFA)")
    parser.add_argument("--fdcsb-text-latent", type=int, default=64,
                        help="Shared CLIP text bottleneck dimension in FD-CSB (default: 64)")
    parser.add_argument("--fdcsb-num-bases", type=int, default=4,
                        help="Number of 3x3 DWConv basis kernels in HF dynamic routing (default: 4)")
    parser.add_argument("--fdcsb-cross-scale", dest="fdcsb_cross_scale", action="store_true", default=True,
                        help="Enable Stage 2 4-level asymmetric LF/HF cross-scale fusion (default: enabled)")
    parser.add_argument("--no-fdcsb-cross-scale", dest="fdcsb_cross_scale", action="store_false",
                        help="Disable Stage 2 cross-scale fusion (ablation mode)")
    parser.add_argument("--ckpt", type=Path, help="Checkpoint to evaluate; required in test mode")
    args = parser.parse_args()

    if args.ca_adapter_dim < 0:
        parser.error("--ca-adapter-dim must be non-negative")
    if args.fdcsb_text_latent <= 0 or args.fdcsb_num_bases <= 0:
        parser.error("--fdcsb-text-latent and --fdcsb-num-bases must be positive")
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

    run_dir.mkdir(parents=True)
    (run_dir / "clip-vit-base-patch16").symlink_to(clip, target_is_directory=True)
    name = f"IRSTD1K_{VARIANT}_bs16_s{args.seed}" if args.mode == "train" else f"IRSTD1K_{VARIANT}_test"

    command = [
        sys.executable, "-u", "-B", str(ROOT / "train.py"),
        "--name", name, "--mode", args.mode, "--trainset", "IRSTD-1K", "--testset", "IRSTD-1K",
        "--dataset_dir", str(dataset_dir), "--batchSize", "16", "--num_workers", "4",
        "--seed", str(args.seed), "--threshold", "0.5",
        "--hard-clutter-ca",
        "--ca-adapter-dim", str(args.ca_adapter_dim),
        "--orth-value" if args.orth_value else "--no-orth-value",
        "--bg-token-scope", str(args.bg_token_scope),
        "--fusion-type", str(args.fusion_type),
        "--fdcsb-text-latent", str(args.fdcsb_text_latent),
        "--fdcsb-num-bases", str(args.fdcsb_num_bases),
        "--fdcsb-cross-scale" if args.fdcsb_cross_scale else "--no-fdcsb-cross-scale",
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
        PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128",
        PYTHONHASHSEED=str(args.seed),
    )
    (run_dir / "command.json").write_text(json.dumps(command, indent=2) + "\n", encoding="utf-8")
    log_path = run_dir / f"{args.mode}.log"
    with log_path.open("wb") as log:
        print(f"Running {VARIANT} {args.mode}; log: {log_path}", flush=True)
        subprocess.run(command, cwd=run_dir, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)

    if args.mode == "train":
        miou_ckpts = list((run_dir / "Weights").rglob("best_mIoU_on_IRSTD-1K.pth.tar"))
        niou_ckpts = list((run_dir / "Weights").rglob("best_nIoU_on_IRSTD-1K.pth.tar"))
        if len(miou_ckpts) != 1:
            raise RuntimeError(f"Expected one best_mIoU checkpoint, found {len(miou_ckpts)}")
        (run_dir / "selected_checkpoint").write_text(str(miou_ckpts[0]) + "\n", encoding="utf-8")
        print(f"Best validation mIoU checkpoint: {miou_ckpts[0]}")
        if len(niou_ckpts) == 1:
            (run_dir / "selected_niou_checkpoint").write_text(str(niou_ckpts[0]) + "\n", encoding="utf-8")
            print(f"Best validation nIoU checkpoint: {niou_ckpts[0]}")

    print(log_path.read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
