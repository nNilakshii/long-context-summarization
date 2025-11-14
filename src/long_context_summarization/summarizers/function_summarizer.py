"""Function-level summarization using a fine-tuned CodeT5 model."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from ..config import ModelConfig
from ..utils.text import truncate_tokens
from ..utils.transformers_helpers import PipelineWrapper, build_summarization_pipeline


class FunctionSummarizer:
    """Generate docstring-style summaries for functions."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self._pipeline: PipelineWrapper | None = None
        self._cache: Dict[str, str] = {}

    def summarize(self, functions: Dict[str, str]) -> Dict[str, str]:
        """Return summaries keyed by function identifier."""

        if not functions:
            return {}

        identifiers, sources = self._prepare_batches(functions)
        summaries: Dict[str, str] = {}

        for identifier, source in zip(identifiers, sources):
            if identifier in self._cache:
                summaries[identifier] = self._cache[identifier]
        pending_ids = [identifier for identifier in identifiers if identifier not in self._cache]
        pending_sources = [source for identifier, source in zip(identifiers, sources) if identifier not in self._cache]

        if not pending_ids:
            return summaries

        pipeline = self._ensure_pipeline()
        payload = [
            (
                identifier,
                source,
                truncate_tokens(source, self.config.max_input_tokens),
            )
            for identifier, source in zip(pending_ids, pending_sources)
        ]

        if pipeline is not None:
            for batch in self._chunk(payload, self.config.batch_size):
                batch_ids = [item[0] for item in batch]
                truncated_inputs = [item[2] for item in batch]
                outputs = pipeline(truncated_inputs)
                for index, identifier in enumerate(batch_ids):
                    candidate = outputs[index].strip() if index < len(outputs) else ""
                    original_source = batch[index][1]
                    summaries[identifier] = candidate or self._heuristic_summary(original_source)
        else:
            for identifier, source, _ in payload:
                summaries[identifier] = self._heuristic_summary(source)

        self._cache.update(summaries)

        return summaries

    def summarize_file(self, file_path: Path, functions: Dict[str, str]) -> Dict[str, str]:
        """Convenience helper that can hook in file level context if needed."""

        _ = file_path  # The path may be used in future context-aware summaries.
        return self.summarize(functions)

    def _ensure_pipeline(self) -> PipelineWrapper | None:
        if self._pipeline is None:
            self._pipeline = build_summarization_pipeline(
                model_name=self.config.model_name,
                device=self.config.device,
                extra_kwargs=self.config.extra_kwargs,
            )
        return self._pipeline

    @staticmethod
    def _prepare_batches(functions: Dict[str, str]) -> Tuple[List[str], List[str]]:
        identifiers: List[str] = []
        sources: List[str] = []
        for identifier, source in functions.items():
            identifiers.append(identifier)
            sources.append(source)
        return identifiers, sources

    @staticmethod
    def _chunk(
        payload: Iterable[Tuple[str, str, str]],
        batch_size: int,
    ) -> Iterable[List[Tuple[str, str, str]]]:
        batch: List[Tuple[str, str, str]] = []
        effective_batch_size = max(batch_size, 1)
        for item in payload:
            batch.append(item)
            if len(batch) >= effective_batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    @staticmethod
    def _heuristic_summary(source: str) -> str:
        """Fallback summarization strategy when no model backend is available."""

        try:
            module_node = ast.parse(source)
        except SyntaxError:
            module_node = None

        target_node = None
        if module_node and module_node.body:
            candidate = module_node.body[0]
            if isinstance(candidate, (ast.FunctionDef, ast.AsyncFunctionDef)):
                target_node = candidate

        if target_node is not None:
            docstring = ast.get_docstring(target_node)
            if docstring:
                return docstring.splitlines()[0].strip()

        first_line = next((line.strip() for line in source.splitlines() if line.strip()), "")
        if first_line:
            return f"Function logic starts with: {first_line[:120]}"
        return "Function body unavailable for summarization."
