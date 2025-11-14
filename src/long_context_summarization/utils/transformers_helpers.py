"""Thin wrappers for optional Hugging Face dependencies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

try:  # pragma: no cover - exercised only when transformers is available
    import torch  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - we gracefully fall back without torch
    torch = None  # type: ignore

try:  # pragma: no cover - exercised only when transformers is available
    from transformers import pipeline as hf_pipeline  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - we gracefully fall back without transformers
    hf_pipeline = None  # type: ignore


@dataclass(slots=True)
class PipelineWrapper:
    """Small wrapper around a transformers pipeline."""

    handle: Any
    generation_kwargs: Dict[str, Any]

    def __call__(self, inputs: list[str]) -> list[str]:
        outputs = self.handle(inputs, **self.generation_kwargs)
        return [result.get("summary_text", "") for result in outputs]


def build_summarization_pipeline(
    model_name: str,
    device: str,
    extra_kwargs: Dict[str, Any] | None = None,
) -> Optional[PipelineWrapper]:
    """Return a configured summarization pipeline when transformers is installed."""

    if hf_pipeline is None:
        return None

    resolved_device = _resolve_device(device)
    pipeline_kwargs: Dict[str, Any] = {"model": model_name, "device": resolved_device}
    if extra_kwargs:
        pipeline_kwargs.update({key: value for key, value in extra_kwargs.items() if key != "batch_size"})

    try:  # pragma: no cover - depends on external libraries and weights
        handle = hf_pipeline("summarization", **pipeline_kwargs)
    except Exception:  # noqa: BLE001 - broad to gracefully fall back without transformers
        return None
    generation_kwargs = extra_kwargs.copy() if extra_kwargs else {}
    # Remove keys that are not valid generation parameters
    for invalid_key in ("batch_size", "device", "model_name"):
        generation_kwargs.pop(invalid_key, None)
    return PipelineWrapper(handle=handle, generation_kwargs=generation_kwargs)


def _resolve_device(device: str) -> int:
    """Convert a device string into the integer expected by transformers pipelines."""

    if device == "cpu":
        return -1
    if device == "cuda":
        return 0
    if device == "auto":
        if torch is not None and torch.cuda.is_available():  # pragma: no cover - depends on runtime
            return 0
        return -1
    if device.startswith("cuda:"):
        try:
            return int(device.split(":", maxsplit=1)[1])
        except ValueError:
            return 0
    try:
        return int(device)
    except ValueError:
        return -1
