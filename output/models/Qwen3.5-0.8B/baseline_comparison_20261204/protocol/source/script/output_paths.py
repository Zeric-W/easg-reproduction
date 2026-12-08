"""Default run paths shared by the Isaac and LIBERO evaluators."""

from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote


OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "output"


def path_component(value):
    if not value or value in {".", ".."}:
        raise ValueError(f"Expected a model or task name, got {value!r}")
    # quote escapes literal @ and +, keeping the full model ID unambiguous.
    return quote(value, safe="").replace("%2F", "@").replace("%3A", "+")


def default_run_directory(group, task, *, model_run=True):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    root = OUTPUT_ROOT / "models" if model_run else OUTPUT_ROOT
    return root / path_component(group) / path_component(task) / stamp
