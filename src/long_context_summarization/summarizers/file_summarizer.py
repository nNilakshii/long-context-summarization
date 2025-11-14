"""File-level summarization based on function summaries and source code."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

from ..config import ModelConfig
from ..utils.text import join_with_spacing, truncate_tokens
from ..utils.transformers_helpers import PipelineWrapper, build_summarization_pipeline


class FileSummarizer:
    """Synthesize a narrative for a Python file from lower-level summaries."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self._pipeline: PipelineWrapper | None = None
        self._cache: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], str] = {}

    def summarize(
        self,
        file_path: Path,
        source_code: str,
        function_summaries: Dict[str, str],
    ) -> str:
        """Return a paragraph describing the file's purpose and key behaviors."""

        cache_key = self._cache_key(file_path, function_summaries)
        if cache_key in self._cache:
            return self._cache[cache_key]

        prompt = self._build_prompt(file_path, source_code, function_summaries)
        truncated_prompt = truncate_tokens(prompt, self.config.max_input_tokens)

        pipeline = self._ensure_pipeline()
        if pipeline is not None:
            outputs = pipeline([truncated_prompt])
            candidate = outputs[0].strip() if outputs else ""
            result = candidate or self._heuristic_summary(file_path, function_summaries)
        else:
            result = self._heuristic_summary(file_path, function_summaries)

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
    def _build_prompt(
        file_path: Path,
        source_code: str,
        function_summaries: Dict[str, str],
    ) -> str:
        header = f"File path: {file_path}".rstrip()
        section_source = "\n".join(["Source code:", source_code])
        if function_summaries:
            bullet_lines = [f"- {identifier}: {summary}" for identifier, summary in function_summaries.items()]
            section_functions = "\n".join(["Function summaries:", *bullet_lines])
        else:
            section_functions = "Function summaries: none detected."

        return join_with_spacing([header, section_source, section_functions])

    @staticmethod
    def _cache_key(
        file_path: Path,
        function_summaries: Dict[str, str],
    ) -> Tuple[str, Tuple[Tuple[str, str], ...]]:
        ordered = tuple(sorted(function_summaries.items()))
        return str(file_path.resolve()), ordered

    @staticmethod
    def _heuristic_summary(file_path: Path, function_summaries: Dict[str, str]) -> str:
        """Fallback description derived from available metadata."""

        if not function_summaries:
            return (
                f"{file_path.name} contains executable code but no top-level functions were found. "
                "Review the file manually for class definitions or scripts."
            )

        function_details: List[str] = []
        for identifier, summary in function_summaries.items():
            trimmed_summary = summary.strip()
            if not trimmed_summary:
                function_details.append(f"{identifier} (summary unavailable)")
            else:
                function_details.append(f"{identifier} — {trimmed_summary}")

        functions_fragment = "; ".join(function_details[:5])
        if len(function_details) > 5:
            functions_fragment += f"; and {len(function_details) - 5} more."

        return f"{file_path.name} defines {len(function_summaries)} functions: {functions_fragment}."
