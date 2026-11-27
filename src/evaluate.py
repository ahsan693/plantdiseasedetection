"""Evaluation entry point.

python -m src.evaluate --config configs/<name>.yaml --checkpoint <path> --dataset {plantvillage,plantdoc}
"""
import argparse
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,  # noqa: E402
                             precision_recall_fscore_support)
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from tqdm import tqdm  # noqa: E402

from .config import Config, load_config  # noqa: E402
from .data import (PlantDocDataset, build_plantvillage_datasets, build_test_transform,  # noqa: E402
                   load_mapping, load_split, make_loader)
from .models import build_model  # noqa: E402
from .train import split_output  # noqa: E402
from .utils import (count_parameters, describe_device, ensure_dir, get_device, sync,  # noqa: E402
                    write_csv, write_json)

WARMUP_ITERS = 10
TIMING_ITERS = 100


def load_model(cfg: Config, checkpoint: str, num_classes: int, device: torch.device) -> torch.nn.Module:
    """Build the architecture and load checkpoint weights."""
    model = build_model(cfg.model_name, num_classes, pretrained=False, dropout=cfg.dropout)
    ckpt = torch.load(checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    """Return (y_true, y_pred) arrays over a loader."""
    y_true, y_pred = [], []
    for images, labels in tqdm(loader, desc="predict"):
        logits, _ = split_output(model(images.to(device)))
        y_pred.append(logits.argmax(1).cpu().numpy())
        y_true.append(labels.numpy())
    return np.concatenate(y_true), np.concatenate(y_pred)


@torch.no_grad()
def mean_inference_time_ms(model: torch.nn.Module, dataset: Dataset, device: torch.device) -> float:
    """Mean single-image latency in ms, after warm-up and with CUDA synchronisation."""
    n = min(len(dataset), WARMUP_ITERS + TIMING_ITERS)
    images = [dataset[i][0].unsqueeze(0).to(device) for i in range(n)]
    warm = min(WARMUP_ITERS, max(n - 1, 0))
    for img in images[:warm]:
        model(img)
    sync(device)
    start = time.perf_counter()
    for img in images[warm:]:
        model(img)
    sync(device)
    return (time.perf_counter() - start) / max(len(images) - warm, 1) * 1000


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, classes: Sequence[str]) -> Tuple[Dict, List[Dict]]:
    """Overall metrics and a per-class table.

    The report covers classes present in y_true (all 38 for PlantVillage, the shared
    classes for PlantDoc); predictions outside them still count as errors.
    """
    labels = sorted(set(y_true.tolist()))
    names = [classes[i] for i in labels]
    metrics: Dict = {"num_images": int(len(y_true)), "accuracy": float(accuracy_score(y_true, y_pred))}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=avg, zero_division=0)
        metrics.update({f"precision_{avg}": float(p), f"recall_{avg}": float(r), f"f1_{avg}": float(f)})
    report = classification_report(y_true, y_pred, labels=labels, target_names=names,
                                   output_dict=True, zero_division=0)
    rows = [{"class": n, "precision": report[n]["precision"], "recall": report[n]["recall"],
             "f1": report[n]["f1-score"], "support": int(report[n]["support"])} for n in names]
    return metrics, rows


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, classes: Sequence[str], path: str) -> None:
    """Save a row-normalised confusion matrix as PNG."""
    labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    cm = confusion_matrix(y_true, y_pred, labels=labels).astype(float)
    cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    size = max(8, len(labels) * 0.35)
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels([classes[i] for i in labels], rotation=90, fontsize=6)
    ax.set_yticklabels([classes[i] for i in labels], fontsize=6)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def build_eval_dataset(cfg: Config, dataset: str) -> Tuple[Dataset, List[str], Dict]:
    """Return (dataset, PlantVillage class list, extra info) for the requested benchmark."""
    if dataset == "plantvillage":
        _, test_ds, classes = build_plantvillage_datasets(cfg)
        return test_ds, classes, {}
    classes = load_split(cfg.split_file)["classes"]
    ds = PlantDocDataset(cfg.plantdoc_dir, load_mapping(cfg.mapping_file), classes,
                         build_test_transform(cfg.image_size))
    print(f"PlantDoc: kept {ds.kept} images, dropped {ds.dropped} (classes not shared with PlantVillage)")
    return ds, classes, {"plantdoc_kept": ds.kept, "plantdoc_dropped": ds.dropped}


def run_evaluation(cfg: Config, checkpoint: str, dataset: str) -> Dict:
    """Evaluate one checkpoint on one dataset and write all result files."""
    device = get_device()
    print(f"Device: {describe_device(device)}")
    ds, classes, extra = build_eval_dataset(cfg, dataset)
    if len(ds) == 0:
        raise RuntimeError("The evaluation dataset is empty; check paths and the mapping file.")
    model = load_model(cfg, checkpoint, len(classes), device)
    loader = make_loader(ds, cfg.batch_size, False, cfg.num_workers, cfg.seed, device.type == "cuda")
    y_true, y_pred = predict(model, loader, device)
    metrics, rows = compute_metrics(y_true, y_pred, classes)
    metrics.update(extra)
    metrics.update({"dataset": dataset, "model_name": cfg.model_name, "checkpoint": str(checkpoint),
                    "num_parameters": count_parameters(model),
                    "inference_ms_per_image": mean_inference_time_ms(model, ds, device),
                    "device": describe_device(device)})
    out = ensure_dir(cfg.output_dir)
    write_json(str(out / f"eval_{dataset}.json"), metrics)
    write_csv(str(out / f"eval_{dataset}_per_class.csv"), rows, ["class", "precision", "recall", "f1", "support"])
    save_confusion_matrix(y_true, y_pred, classes, str(out / f"eval_{dataset}_confusion.png"))
    print(f"[{cfg.run_name} on {dataset}] accuracy={metrics['accuracy']:.4f} "
          f"macro-F1={metrics['f1_macro']:.4f} {metrics['inference_ms_per_image']:.2f} ms/img")
    return metrics


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """CLI arguments."""
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint.")
    parser.add_argument("--config", required=True, help="Path to the YAML config used for training.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint path (default: <output_dir>/last.pt).")
    parser.add_argument("--dataset", choices=["plantvillage", "plantdoc"], required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="Override config values.")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    """Entry point."""
    args = parse_args(argv)
    cfg = load_config(args.config, args.set)
    checkpoint = args.checkpoint or str(Path(cfg.output_dir) / "last.pt")
    run_evaluation(cfg, checkpoint, args.dataset)


if __name__ == "__main__":
    main()
