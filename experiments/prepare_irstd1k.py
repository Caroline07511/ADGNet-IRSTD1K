"""Stage the fixed IRSTD-1K 720/80/201 split and measured Fv1 clutter phrases."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, gaussian_filter
from skimage.measure import label, regionprops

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


def load_image(dataset, sample):
    path = next(
        dataset / "images" / (sample + ext)
        for ext in (".png", ".bmp", ".jpg")
        if (dataset / "images" / (sample + ext)).is_file()
    )
    with Image.open(path) as image:
        return np.asarray(image.convert("L").resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32)


def bright_streak_phrase(image, exclude=None):
    contrast = image - gaussian_filter(image, 3)
    threshold = max(8, np.percentile(contrast, 96))
    regions = regionprops(label(contrast >= threshold, connectivity=2), intensity_image=contrast)
    candidates = []
    for region in regions:
        if not 10 <= region.area <= 375 or region.axis_major_length < 8:
            continue
        if region.axis_major_length < 2.8 * max(1, region.axis_minor_length):
            continue
        rows, cols = region.coords.T
        if exclude is not None and exclude[rows, cols].any():
            continue
        vertical_angle = abs(np.degrees(region.orientation))
        if vertical_angle <= 22.5:
            direction = "vertical"
        elif vertical_angle >= 67.5:
            direction = "horizontal"
        else:
            direction = "diagonal"
        candidates.append((float(region.mean_intensity * np.sqrt(region.area)), direction))
    return f"a thin {max(candidates)[1]} bright streak" if candidates else ""


def describe(source, image_ids, *, protect_training_targets=False):
    result = {}
    for image_id in image_ids:
        image = load_image(source, image_id)
        exclude = None
        if protect_training_targets:
            mask_path = next(
                source / "masks" / (image_id + ext)
                for ext in (".png", ".bmp", ".jpg")
                if (source / "masks" / (image_id + ext)).is_file()
            )
            with Image.open(mask_path) as target:
                mask = target.convert("L").resize((256, 256), Image.Resampling.NEAREST)
                exclude = binary_dilation(np.asarray(mask) > 0, iterations=2)
        phrase = bright_streak_phrase(image, exclude)
        if phrase:
            result[image_id] = phrase
    return result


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
    parser.add_argument("--raw-image-only", action="store_true",
                        help="Generate training phrases without excluding target masks.")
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

    train_phrases = describe(source, split["train"], protect_training_targets=not args.raw_image_only)
    val_phrases = describe(source, split["val"])
    test_phrases = describe(source, split["test"])
    (out / "trainval_clutter.json").write_text(
        json.dumps({"IRSTD-1K": {**train_phrases, **val_phrases}}, indent=2) + "\n", encoding="utf-8"
    )
    (out / "test_clutter.json").write_text(
        json.dumps({"IRSTD-1K": test_phrases}, indent=2) + "\n", encoding="utf-8"
    )
    (out / "splits.json").write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "prepared": str(out),
        "train": 720,
        "validation": 80,
        "test": 201,
        "train_phrases": dict(Counter(train_phrases.values())),
        "validation_phrases": dict(Counter(val_phrases.values())),
        "test_phrases": dict(Counter(test_phrases.values())),
    }))


if __name__ == "__main__":
    main()
