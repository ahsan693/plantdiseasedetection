"""Small shared helpers: device, timing, parameter counts and file writers."""
import csv
import json
import platform
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List

import torch


def get_device() -> torch.device:
    """Return CUDA if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def describe_device(device: torch.device) -> str:
    """Human-readable device name."""
    if device.type == "cuda":
        return f"cuda ({torch.cuda.get_device_name(device)})"
    return "cpu"


def sync(device: torch.device) -> None:
    """Block until queued CUDA work finishes (no-op on CPU)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Timer:
    """Context manager measuring wall-clock seconds in `.elapsed`."""

    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        self.elapsed = 0.0
        return self

    def __exit__(self, *exc: Any) -> None:
        self.elapsed = time.perf_counter() - self.start


def count_parameters(model: torch.nn.Module) -> int:
    """Total number of parameters."""
    return sum(p.numel() for p in model.parameters())


def ensure_dir(path: str) -> Path:
    """Create a directory (and parents) and return it as a Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(path: str, obj: Any) -> None:
    """Write an object as indented JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def write_csv(path: str, rows: List[Dict[str, Any]], fieldnames: Iterable[str]) -> None:
    """Write a list of dict rows to a CSV file with a header."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)


def append_csv_row(path: str, row: Dict[str, Any]) -> None:
    """Append one row to a CSV file, writing the header if the file is new."""
    is_new = not Path(path).exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def environment_info(device: torch.device) -> Dict[str, Any]:
    """Collect environment details for run_info.json."""
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": describe_device(device),
    }
