"""Datasets, grouped stratified splitting and transforms.

Grouping rule (to limit leakage between train and test):
  * PlantVillage file names look like ``<uuid>___<code> <n>.JPG``; every file sharing the
    text before ``___`` comes from the same source leaf image, so they form one group.
  * Files without ``___`` have common augmentation suffixes (``_flipLR``, ``_180deg``,
    ``_newGRR``, ...) stripped from the stem; files that then share a stem form one group.
  * Groups are scoped per class and never split: a group is wholly train or wholly test.
  * Within each class, groups are shuffled with a fixed seed and added to the test set until
    the class reaches the requested test fraction (stratified by class).
"""
import csv
import json
import math
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms as T
from torchvision.datasets import ImageFolder

from .config import Config
from .seed import seed_worker
from .utils import write_json

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
AUG_SUFFIX = re.compile(r"(_(flip\w*|\d+deg\w*|new\w*|rot\w*|scal\w*|crop\w*|contrast\w*|bright\w*))+$",
                        re.IGNORECASE)


# --------------------------------------------------------------------------- split
def group_key(path: str, class_name: str) -> str:
    """Return the leakage-group id of an image (see module docstring)."""
    stem = Path(path).stem
    base = stem.split("___")[0] if "___" in stem else AUG_SUFFIX.sub("", stem)
    return f"{class_name}/{base}"


def _relative(path: str, root: str) -> str:
    return Path(path).relative_to(root).as_posix()


def _split_class_groups(groups: Dict[str, List[str]], test_fraction: float,
                        rng: random.Random) -> Tuple[List[str], List[str]]:
    """Assign whole groups of one class to train/test, targeting `test_fraction`."""
    keys = sorted(groups)
    rng.shuffle(keys)
    total = sum(len(v) for v in groups.values())
    target = math.ceil(test_fraction * total)
    train, test = [], []
    for i, key in enumerate(keys):
        # keep at least one group in train when the class has more than one group
        must_keep_train = not train and i == len(keys) - 1 and len(keys) > 1
        if len(test) < target and not must_keep_train:
            test.extend(groups[key])
        else:
            train.extend(groups[key])
    return train, test


def make_grouped_split(root: str, test_fraction: float = 0.2, seed: int = 42) -> Dict:
    """Build a class-stratified, group-aware split of an ImageFolder directory."""
    dataset = ImageFolder(root)
    per_class: Dict[str, Dict[str, List[str]]] = {c: {} for c in dataset.classes}
    for path, idx in dataset.samples:
        cls = dataset.classes[idx]
        per_class[cls].setdefault(group_key(path, cls), []).append(_relative(path, root))
    rng = random.Random(seed)
    train, test = [], []
    for cls in dataset.classes:
        tr, te = _split_class_groups(per_class[cls], test_fraction, rng)
        train.extend(sorted(tr))
        test.extend(sorted(te))
    return {"seed": seed, "test_fraction": test_fraction, "classes": dataset.classes,
            "train": train, "test": test}


def save_split(split: Dict, path: str) -> None:
    """Write the split dict to split.json (creating parent folders)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    write_json(path, split)


def load_split(path: str) -> Dict:
    """Load a split.json created by scripts/make_split.py."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Split file '{path}' not found. Run scripts/make_split.py first.")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------- transforms
def _make_augmentation(name: str, params: Dict, image_size: int):
    """Instantiate one torchvision transform from its config entry."""
    p = dict(params or {})
    if name == "Resize":
        return T.Resize((image_size, image_size))
    if name == "RandomResizedCrop":
        return T.RandomResizedCrop(image_size, scale=tuple(p.get("scale", (0.08, 1.0))),
                                   ratio=tuple(p.get("ratio", (0.75, 4 / 3))))
    if name == "RandomHorizontalFlip":
        return T.RandomHorizontalFlip(p.get("p", 0.5))
    if name == "RandomVerticalFlip":
        return T.RandomVerticalFlip(p.get("p", 0.5))
    if name == "RandomRotation":
        return T.RandomRotation(p.get("degrees", 25))
    if name == "ColorJitter":
        return T.ColorJitter(**p)
    if name == "GaussianBlur":
        blur = T.GaussianBlur(kernel_size=p.get("kernel_size", 5), sigma=tuple(p.get("sigma", (0.1, 2.0))))
        return T.RandomApply([blur], p=p.get("p", 0.5))
    if name == "RandomErasing":
        return T.RandomErasing(p=p.get("p", 0.5), scale=tuple(p.get("scale", (0.02, 0.33))), value="random")
    raise ValueError(f"Unsupported augmentation '{name}'")


def build_train_transform(cfg: Config) -> T.Compose:
    """Training transform built from cfg.augmentation (tensor-level ops go after Normalize)."""
    pil_ops, tensor_ops = [], []
    for entry in cfg.augmentation:
        if not entry.get("enabled", True):
            continue
        op = _make_augmentation(entry["name"], entry.get("params"), cfg.image_size)
        (tensor_ops if entry["name"] == "RandomErasing" else pil_ops).append(op)
    names = {e["name"] for e in cfg.augmentation if e.get("enabled", True)}
    if not names & {"Resize", "RandomResizedCrop"}:
        pil_ops.insert(0, T.Resize((cfg.image_size, cfg.image_size)))
    return T.Compose(pil_ops + [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)] + tensor_ops)


def build_test_transform(image_size: int) -> T.Compose:
    """Deterministic transform: resize + ImageNet normalisation, no augmentation."""
    return T.Compose([T.Resize((image_size, image_size)), T.ToTensor(),
                      T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


# ------------------------------------------------------------------ PlantVillage data
def build_plantvillage_datasets(cfg: Config) -> Tuple[Subset, Subset, List[str]]:
    """Return (train_subset, test_subset, classes) using the saved split file.

    Two ImageFolder objects with different transforms are created so test images never
    receive training augmentation.
    """
    split = load_split(cfg.split_file)
    train_full = ImageFolder(cfg.plantvillage_dir, transform=build_train_transform(cfg))
    test_full = ImageFolder(cfg.plantvillage_dir, transform=build_test_transform(cfg.image_size))
    if train_full.classes != split["classes"]:
        raise ValueError("Class folders differ from the ones recorded in the split file; "
                         "re-run scripts/make_split.py.")
    index = {_relative(p, cfg.plantvillage_dir): i for i, (p, _) in enumerate(train_full.samples)}
    try:
        train_idx = [index[p] for p in split["train"]]
        test_idx = [index[p] for p in split["test"]]
    except KeyError as exc:
        raise FileNotFoundError(f"File {exc} from the split is missing in {cfg.plantvillage_dir}") from exc
    return Subset(train_full, train_idx), Subset(test_full, test_idx), train_full.classes


# ---------------------------------------------------------------------- PlantDoc data
def load_mapping(path: str) -> Dict[str, str]:
    """Read mapping.csv (plantdoc_class -> plantvillage_class)."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Mapping file '{path}' not found. Run scripts/prepare_plantdoc.py first.")
    with open(path, "r", newline="", encoding="utf-8") as f:
        return {r["plantdoc_class"]: r["plantvillage_class"] for r in csv.DictReader(f)}


def _plantdoc_roots(root: str) -> List[Path]:
    """Use train/ and test/ sub-folders when present, otherwise the root itself."""
    subs = [Path(root) / s for s in ("train", "test") if (Path(root) / s).is_dir()]
    return subs or [Path(root)]


class PlantDocDataset(Dataset):
    """PlantDoc images restricted to classes shared with PlantVillage.

    Labels are PlantVillage class indices. `kept` and `dropped` count images in
    mapped / unmapped classes respectively.
    """

    def __init__(self, root: str, mapping: Dict[str, str], classes: Sequence[str],
                 transform: Optional[T.Compose] = None) -> None:
        self.transform = transform
        class_to_idx = {c: i for i, c in enumerate(classes)}
        self.samples: List[Tuple[str, int]] = []
        self.kept = self.dropped = 0
        for base in _plantdoc_roots(root):
            for class_dir in sorted(d for d in base.iterdir() if d.is_dir()):
                files = [f for f in sorted(class_dir.iterdir()) if f.suffix.lower() in IMG_EXTS]
                target = mapping.get(class_dir.name)
                if target in class_to_idx:
                    self.samples += [(str(f), class_to_idx[target]) for f in files]
                    self.kept += len(files)
                else:
                    self.dropped += len(files)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[i]
        img = Image.open(path).convert("RGB")
        return (self.transform(img) if self.transform else img), label


# ------------------------------------------------------------------------ DataLoader
def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, num_workers: int,
                seed: int, pin_memory: bool = False) -> DataLoader:
    """DataLoader with a seeded generator for reproducible shuffling/augmentation."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=pin_memory, worker_init_fn=seed_worker, generator=generator,
                      persistent_workers=num_workers > 0)
