"""Repository-level summarization using long-context models."""

from __future__ import annotations

from typing import Dict, Mapping, Tuple

from ..config import ModelConfig
from ..utils.text import join_with_spacing, truncate_tokens
from ..utils.transformers_helpers import PipelineWrapper, build_summarization_pipeline


class RepositorySummarizer:
    """Aggregate file-level descriptions into a cohesive repository overview."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self._pipeline: PipelineWrapper | None = None
        self._cache: Dict[Tuple[Tuple[str, str], ...], str] = {}

    def summarize(self, file_summaries: Mapping[str, str]) -> str:
        """Return a high-level summary for the entire repository."""

        cache_key = tuple(sorted(file_summaries.items()))
        if cache_key in self._cache:
            return self._cache[cache_key]

        prompt = self._build_prompt(file_summaries)
        truncated_prompt = truncate_tokens(prompt, self.config.max_input_tokens)
        pipeline = self._ensure_pipeline()
        if pipeline is not None:
            outputs = pipeline([truncated_prompt])
            candidate = outputs[0].strip() if outputs else ""
            result = candidate or self._heuristic_summary(file_summaries)
        else:
            result = self._heuristic_summary(file_summaries)

        self._cache[cache_key] = result
        return result

    def _ensure_pipeline(self) -> PipelineWrapper | None:
        if self._pipeline is None:
            self._pipeline = build_summarization_pipeline(
                model_name=self.config.model_name,
                device=self.config.device,
                extra_kwargs=self.config.extra_kwargs,
            )
        return self._pipeline

    @staticmethod
    def _build_prompt(file_summaries: Mapping[str, str]) -> str:
        if not file_summaries:
            return "No file-level summaries were provided. Produce a repository overview indicating that the target appears empty."

        lines = ["Repository description synthesized from file-level summaries:"]
        for file_path, summary in file_summaries.items():
            lines.append(f"- {file_path}: {summary}")
        return join_with_spacing(lines)

    @staticmethod
    def _heuristic_summary(file_summaries: Mapping[str, str]) -> str:
        if not file_summaries:
            return "The repository did not yield any Python files to summarize."

        total_files = len(file_summaries)
        highlighted = list(file_summaries.items())[:5]
        fragments = [f"{path}: {summary}" for path, summary in highlighted]
        fragment_text = "; ".join(fragments)
        if total_files > 5:
            fragment_text += f"; plus {total_files - 5} additional files."

        return (
            f"This repository contains {total_files} summarized Python files. "
            f"Key components include {fragment_text}."
        )
