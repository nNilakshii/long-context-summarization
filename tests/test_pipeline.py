"""Integration smoke-tests for the hierarchical pipeline."""

from pathlib import Path

from long_context_summarization.config import ModelConfig, ModelLayerConfig, PipelineConfig, ScannerConfig
from long_context_summarization.pipeline import HierarchicalSummarizationPipeline


def test_pipeline_generates_outputs_with_heuristics(tmp_path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()

    source = '''
def add(a, b):
    """Add two numbers."""
    return a + b


def multiply(a, b):
    return a * b
'''
    file_path = repo_root / "math_utils.py"
    file_path.write_text(source, encoding="utf-8")

    config = PipelineConfig(
        scanner=ScannerConfig(include_patterns=("**/*.py",)),
        models=ModelLayerConfig(
            function_level=ModelConfig(model_name="dummy-model", device="cpu", batch_size=2),
            file_level=ModelConfig(model_name="dummy-model", device="cpu", batch_size=1),
            repository_level=ModelConfig(model_name="dummy-model", device="cpu", batch_size=1),
        ),
        output_dir=tmp_path / "artifacts",
    )

    pipeline = HierarchicalSummarizationPipeline(config)
    output = pipeline.summarize_repository(repo_root)

    assert "math_utils.add" in output.function_summaries
    assert output.file_summaries
    assert "math_utils.py" in next(iter(output.file_summaries)).name
    assert output.repository_summary

    artifacts_dir = Path(config.output_dir)
    assert (artifacts_dir / "function_summaries.json").exists()
    assert (artifacts_dir / "file_summaries.json").exists()
    assert (artifacts_dir / "repository_summary.txt").exists()
