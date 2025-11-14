"""Repository traversal utilities for extracting summarization targets."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Tuple

from ..config import ScannerConfig


@dataclass(slots=True)
class _FunctionCapture:
    """Internal utility used to capture function metadata."""

    identifier: str
    source: str


class _FunctionVisitor(ast.NodeVisitor):
    """AST visitor that records functions and methods with their source text."""

    def __init__(self, module_qualname: str, source_lines: List[str]) -> None:
        self.module_qualname = module_qualname
        self.source_lines = source_lines
        self.stack: List[str] = []
        self.captures: List[_FunctionCapture] = []

    # pylint: disable=invalid-name
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802
        self._capture_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:  # noqa: N802
        self._capture_function(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:  # noqa: N802
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    # pylint: enable=invalid-name

    def _capture_function(self, node: ast.AST) -> None:
        qualname_parts = [self.module_qualname, *self.stack, getattr(node, "name", "anonymous")]
        identifier = ".".join(filter(None, qualname_parts))

        start = getattr(node, "lineno", None)
        end = getattr(node, "end_lineno", None)
        if start is None or end is None:
            snippet = "\n".join(self.source_lines)
        else:
            snippet = "\n".join(self.source_lines[start - 1 : end])

        self.captures.append(_FunctionCapture(identifier=identifier, source=snippet))
        self.stack.append(getattr(node, "name", "anonymous"))
        self.generic_visit(node)
        self.stack.pop()


class RepositoryScanner:
    """Identify relevant files and functions inside a Python repository."""

    def __init__(self, config: ScannerConfig) -> None:
        self.config = config

    def iter_python_files(self, repo_root: Path) -> Iterator[Path]:
        """Yield Python files matching the configured include/exclude filters."""

        repo_root = repo_root.resolve()
        seen: set[Path] = set()
        for pattern in self.config.include_patterns:
            for candidate in repo_root.glob(pattern):
                if not candidate.is_file():
                    continue
                if candidate in seen:
                    continue
                if any(candidate.match(exclude) for exclude in self.config.exclude_patterns):
                    continue
                try:
                    if candidate.stat().st_size > self.config.max_file_size_bytes:
                        continue
                except OSError:
                    continue
                seen.add(candidate)
                yield candidate

    def extract_functions(self, file_path: Path, repo_root: Path | None = None) -> Dict[str, str]:
        """Return a mapping of function identifiers to source strings."""

        try:
            source = file_path.read_text(encoding="utf-8")
        except OSError as exc:  # pragma: no cover - filesystem edge cases
            raise RuntimeError(f"Failed to read source file: {file_path}") from exc

        source_lines = source.splitlines()
        module_qualname = self._module_qualname(file_path, repo_root)

        try:
            tree = ast.parse(source)
        except SyntaxError:  # pragma: no cover - invalid python source
            return {}

        visitor = _FunctionVisitor(module_qualname=module_qualname, source_lines=source_lines)
        visitor.visit(tree)
        return {capture.identifier: capture.source for capture in visitor.captures}

    def iter_targets(self, repo_root: Path) -> Iterable[tuple[Path, Dict[str, str]]]:
        """High level iterator yielding files and their function sources."""

        for file_path in self.iter_python_files(repo_root):
            yield file_path, self.extract_functions(file_path, repo_root)

    @staticmethod
    def _module_qualname(file_path: Path, repo_root: Path | None) -> str:
        """Attempt to derive a dotted module name from a file path."""

        if repo_root is not None:
            try:
                relative = file_path.relative_to(repo_root)
            except ValueError:
                relative = Path(file_path.name)
        else:
            relative = Path(file_path.name)

        parts = [part for part in relative.with_suffix("").parts if part != "__init__"]
        return ".".join(parts)
