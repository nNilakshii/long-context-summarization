"""Command line interface for the summarization pipeline."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from .config import PipelineConfig
from .pipeline import HierarchicalSummarizationPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="summarize-repo",
        description="Generate hierarchical summaries for a Python repository.",
    )
    parser.add_argument(
        "repo",
        type=Path,
        help="Path to the target repository.",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=Path("config/default.yaml"),
        help="Path to the pipeline configuration YAML file (default: config/default.yaml).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        help="Override output directory for generated summaries.",
    )
    parser.add_argument(
        "--no-show-summary",
        dest="show_summary",
        action="store_false",
        help="Suppress printing the repository-level summary to stdout.",
    )
    parser.set_defaults(show_summary=True)
    return parser


def run(args: Sequence[str] | None = None) -> int:
    parser = build_parser()
    namespace = parser.parse_args(args=args)

    repo_path: Path = namespace.repo
    if not repo_path.exists() or not repo_path.is_dir():
        parser.error(f"Repository path '{repo_path}' does not exist or is not a directory.")

    config_path: Path = namespace.config
    if not config_path.exists() or not config_path.is_file():
        parser.error(f"Config file '{config_path}' does not exist or is not a file.")

    config = PipelineConfig.from_yaml(config_path)
    if namespace.output_dir is not None:
        config = replace(config, output_dir=namespace.output_dir)

    pipeline = HierarchicalSummarizationPipeline(config)
    result = pipeline.summarize_repository(repo_path)

    print(f"Generated summaries for repository: {repo_path}")
    print(f"- Functions summarized: {len(result.function_summaries)}")
    print(f"- Files summarized: {len(result.file_summaries)}")
    if namespace.show_summary:
        print("\nRepository Summary:\n" + result.repository_summary)

    return 0


def main() -> None:
    sys.exit(run())


if __name__ == "__main__":  # pragma: no cover
    main()
