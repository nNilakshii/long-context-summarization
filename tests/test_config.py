"""Basic tests for configuration dataclasses."""

from long_context_summarization.config import ModelConfig, ModelLayerConfig, PipelineConfig, ScannerConfig


def test_pipeline_config_instantiation() -> None:
    scanner = ScannerConfig()
    models = ModelLayerConfig(
        function_level=ModelConfig(model_name="codet5"),
        file_level=ModelConfig(model_name="led"),
        repository_level=ModelConfig(model_name="led"),
    )
    config = PipelineConfig(scanner=scanner, models=models)

    assert config.scanner is scanner
    assert config.models is models
