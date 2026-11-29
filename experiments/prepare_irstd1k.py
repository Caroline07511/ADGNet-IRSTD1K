"""Stage the fixed IRSTD-1K 720/80/201 split without copying image pixels."""
import argparse
import json
from pathlib import Path

SPLIT_DIR = Path(__file__).resolve().parent / "splits"


def load_split():
    split = {name: (SPLIT_DIR / f"{name}.txt").read_text(encoding="utf-8").split()
             for name in ("train", "val", "test")}
    expected = {"train": 720, "val": 80, "test": 201}
    for name, ids in split.items():
        if len(ids) != expected[name] or len(ids) != len(set(ids)):
            raise ValueError(f"Invalid fixed {name} list (expected {expected[name]}, got {len(ids)})")
    if any(set(split[a]) & set(split[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("The fixed splits overlap")
    return split


def validate_source(source, split):
    official_train = (source / "img_idx/train_IRSTD-1K.txt").read_text(encoding="utf-8").split()
    official_test = (source / "img_idx/test_IRSTD-1K.txt").read_text(encoding="utf-8").split()
    if len(official_train) != 800 or len(set(official_train)) != 800:
        raise ValueError("Expected the official 800-image training list")
    if set(official_train) != set(split["train"]) | set(split["val"]) or official_test != split["test"]:
        raise ValueError("The source dataset does not match the saved IRSTD-1K split")
    for name in ("images", "masks"):
        if not (source / name).is_dir():
            raise FileNotFoundError(source / name)
    for role, ids in (("train", split["train"] + split["val"]), ("test", split["test"])):
        for kind in ("fg", "bg"):
            path = source / "text" / f"{role}_{kind}.json"
            captions = json.loads(path.read_text(encoding="utf-8-sig"))
            missing = set(ids) - captions.keys()
            if missing:
                raise ValueError(f"Missing {kind} captions in {path}: {sorted(missing)[:10]}")


def stage_subset(source, destination, ids, source_role, staged_role):
    (destination / "img_idx").mkdir(parents=True, exist_ok=True)
    (destination / "text").mkdir(exist_ok=True)
    for name in ("images", "masks"):
        link = destination / name
        if not link.is_symlink():
            link.symlink_to(source / name, target_is_directory=True)
        if link.resolve() != (source / name).resolve():
            raise ValueError(f"Unexpected existing image link: {link}")
    (destination / "img_idx" / f"{staged_role}_IRSTD-1K.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    for kind in ("fg", "bg"):
        captions = json.loads((source / "text" / f"{source_role}_{kind}.json").read_text(encoding="utf-8-sig"))
        selected = {image_id: captions[image_id] for image_id in ids}
        (destination / "text" / f"{staged_role}_{kind}.json").write_text(
            json.dumps(selected, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Original IRSTD-1K directory with images/masks/img_idx/text")
    parser.add_argument("--out", type=Path, required=True, help="New staging directory")
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    out = args.out.resolve()
    split = load_split()
    validate_source(source, split)
    if out.exists():
        parser.error(f"Output already exists; choose a new directory: {out}")
    out.mkdir(parents=True)
    stage_subset(source, out / "trainval/IRSTD-1K", split["train"], "train", "train")
    stage_subset(source, out / "trainval/IRSTD-1K", split["val"], "train", "test")
    stage_subset(source, out / "test/IRSTD-1K", split["test"], "test", "test")
    (out / "splits.json").write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"prepared": str(out), "train": 720, "validation": 80, "test": 201}))


if __name__ == "__main__":
    main()
