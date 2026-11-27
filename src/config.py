"""YAML configuration loading with attribute access and CLI overrides."""
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import yaml

from .seed import set_seed


class Config(dict):
    """A dict whose keys can also be read as attributes (cfg.batch_size)."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(f"Config has no key '{key}'") from exc

    def to_dict(self) -> Dict[str, Any]:
        """Return a plain dict copy (safe for JSON/YAML dumping)."""
        return dict(self)


def parse_overrides(pairs: Optional[Iterable[str]]) -> Dict[str, Any]:
    """Parse 'key=value' strings; values are interpreted as YAML scalars."""
    overrides: Dict[str, Any] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ValueError(f"Override '{pair}' must look like key=value")
        key, value = pair.split("=", 1)
        overrides[key.strip()] = yaml.safe_load(value)
    return overrides


def load_config(path: str, overrides: Optional[Iterable[str]] = None,
                seed_everything: bool = True) -> Config:
    """Load a YAML config, apply 'key=value' overrides and optionally set seeds."""
    with open(Path(path), "r", encoding="utf-8") as f:
        cfg = Config(yaml.safe_load(f))
    cfg.update(parse_overrides(overrides))
    cfg["run_name"] = Path(cfg["output_dir"]).name
    if seed_everything:
        set_seed(int(cfg["seed"]))
    return cfg
