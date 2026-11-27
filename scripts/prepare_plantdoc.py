"""Map PlantDoc class names onto PlantVillage class names and write mapping.csv.

Edit PLANTDOC_TO_PLANTVILLAGE below to change the mapping. Both sides are normalised
(lowercase, spaces/underscores/punctuation removed) before matching, so small spelling
differences between Kaggle mirrors do not matter.

Usage: python scripts/prepare_plantdoc.py --plantdoc_dir data/plantdoc \
           --plantvillage_dir data/plantvillage/color --output splits/plantdoc_mapping.csv
"""
import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Dict, List, Set

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import write_csv  # noqa: E402

# PlantDoc class -> PlantVillage class. Classes absent here are treated as unmatched.
PLANTDOC_TO_PLANTVILLAGE: Dict[str, str] = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
}


def normalize(name: str) -> str:
    """Lowercase and strip everything except letters and digits."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def list_class_dirs(root: Path) -> List[str]:
    """Class folder names under root (merging train/ and test/ when they exist)."""
    bases = [root / s for s in ("train", "test") if (root / s).is_dir()] or [root]
    return sorted({d.name for b in bases for d in b.iterdir() if d.is_dir()})


def build_mapping(plantdoc_classes: List[str], plantvillage_classes: List[str]):
    """Return (matched rows, unmatched PlantDoc classes, PlantVillage classes never targeted)."""
    pv_lookup = {normalize(c): c for c in plantvillage_classes}
    table = {normalize(k): normalize(v) for k, v in PLANTDOC_TO_PLANTVILLAGE.items()}
    rows, unmatched, used = [], [], set()
    for pd_class in plantdoc_classes:
        target = pv_lookup.get(table.get(normalize(pd_class), ""))
        if target is None:
            unmatched.append(pd_class)
        else:
            rows.append({"plantdoc_class": pd_class, "plantvillage_class": target})
            used.add(target)
    unused: Set[str] = set(plantvillage_classes) - used
    return rows, unmatched, sorted(unused)


def parse_args() -> argparse.Namespace:
    """CLI arguments."""
    parser = argparse.ArgumentParser(description="Build the PlantDoc -> PlantVillage class mapping.")
    parser.add_argument("--plantdoc_dir", required=True)
    parser.add_argument("--plantvillage_dir", required=True)
    parser.add_argument("--output", default="splits/plantdoc_mapping.csv")
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    pd_classes = list_class_dirs(Path(args.plantdoc_dir))
    pv_classes = list_class_dirs(Path(args.plantvillage_dir))
    rows, unmatched, unused = build_mapping(pd_classes, pv_classes)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, rows, ["plantdoc_class", "plantvillage_class"])
    print(f"PlantDoc classes found: {len(pd_classes)} | mapped: {len(rows)} | unmatched: {len(unmatched)}")
    for name in unmatched:
        print(f"  unmatched PlantDoc class: {name}")
    print(f"PlantVillage classes with no PlantDoc counterpart: {len(unused)}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
