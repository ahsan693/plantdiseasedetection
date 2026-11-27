"""Create and save the fixed, class-stratified, group-aware PlantVillage split.

Usage: python scripts/make_split.py --plantvillage_dir data/plantvillage/color --output splits/split.json
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import make_grouped_split, save_split  # noqa: E402
from src.seed import set_seed  # noqa: E402


def print_counts(split: dict) -> None:
    """Print per-class train/test image counts."""
    train = Counter(Path(p).parts[0] for p in split["train"])
    test = Counter(Path(p).parts[0] for p in split["test"])
    print(f"{'class':60s} {'train':>7s} {'test':>7s}")
    for cls in split["classes"]:
        print(f"{cls:60s} {train[cls]:7d} {test[cls]:7d}")
    print(f"{'TOTAL':60s} {len(split['train']):7d} {len(split['test']):7d}")


def parse_args() -> argparse.Namespace:
    """CLI arguments."""
    parser = argparse.ArgumentParser(description="Create a grouped stratified train/test split.")
    parser.add_argument("--plantvillage_dir", required=True, help="ImageFolder root (class sub-folders).")
    parser.add_argument("--output", default="splits/split.json", help="Where to write split.json.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test_fraction", type=float, default=0.2)
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    set_seed(args.seed)
    split = make_grouped_split(args.plantvillage_dir, args.test_fraction, args.seed)
    save_split(split, args.output)
    print_counts(split)
    print(f"Saved split to {args.output}")


if __name__ == "__main__":
    main()
