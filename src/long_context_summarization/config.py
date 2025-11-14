"""Configuration models for the summarization pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

try:  # pragma: no cover - exercised via config loading
    import yaml  # type: ignore
except ImportError:  # pragma: no cover - handled at runtime
    yaml = None


@dataclass(slots=True)
class ScannerConfig:
    """Settings controlling repository traversal and filtering."""

    include_patterns: tuple[str, ...] = ("**/*.py",)
    exclude_patterns: tuple[str, ...] = ("tests/**", "build/**", "dist/**")
    max_file_size_bytes: int = 200_000


@dataclass(slots=True)
class ModelConfig:
    """Generic model configuration stub used by all summarizers."""

    model_name: str
    device: str = "auto"
    batch_size: int = 1
    max_input_tokens: Optional[int] = None
    extra_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ModelLayerConfig:
    """Container for all model configurations used in the pipeline."""

    function_level: ModelConfig
    file_level: ModelConfig
    repository_level: ModelConfig


@dataclass(slots=True)
class PipelineConfig:
    """Top-level configuration for the summarization pipeline."""

    scanner: ScannerConfig
    models: ModelLayerConfig
    output_dir: Path | None = None

    @staticmethod
    def from_yaml(path: Path) -> "PipelineConfig":
        """Parse a YAML file into a pipeline configuration."""

        if yaml is None:  # pragma: no cover - helps during optional dependency checks
            raise RuntimeError(
                "PyYAML is required for loading configuration files. Install pyyaml first."
            )

        with path.open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle)

        scanner_payload = payload.get("scanner", {})
        models_payload = payload.get("models", {})

        scanner_config = ScannerConfig(**scanner_payload)
        model_layer_config = ModelLayerConfig(
            function_level=ModelConfig(**models_payload.get("function_level", {})),
            file_level=ModelConfig(**models_payload.get("file_level", {})),
            repository_level=ModelConfig(**models_payload.get("repository_level", {})),
        )

        output_dir = payload.get("output_dir")
        return PipelineConfig(
            scanner=scanner_config,
            models=model_layer_config,
            output_dir=Path(output_dir) if output_dir else None,
        )
