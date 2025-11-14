"""Tests for repository scanning utilities."""

from long_context_summarization.code_parsing.repository_scanner import RepositoryScanner
from long_context_summarization.config import ScannerConfig


def test_iter_python_files_respects_patterns(tmp_path) -> None:
    repo_root = tmp_path
    include = ScannerConfig(include_patterns=("**/*.py",), exclude_patterns=("ignored/**",))
    scanner = RepositoryScanner(include)

    (repo_root / "included.py").write_text("print('ok')\n", encoding="utf-8")
    ignored_dir = repo_root / "ignored"
    ignored_dir.mkdir()
    (ignored_dir / "ignored.py").write_text("print('skip')\n", encoding="utf-8")

    discovered = list(scanner.iter_python_files(repo_root))
    assert discovered == [repo_root / "included.py"]


def test_extract_functions_discovers_methods(tmp_path) -> None:
    repo_root = tmp_path
    scanner = RepositoryScanner(ScannerConfig(include_patterns=("**/*.py",)))

    source = '''
class Example:
    def method(self):
        """Return greeting."""
        return 'hello'


def helper():
    """Helper function."""
    return 42
'''
    file_path = repo_root / "module.py"
    file_path.write_text(source, encoding="utf-8")

    functions = scanner.extract_functions(file_path, repo_root)

    assert "module.Example.method" in functions
    assert "module.helper" in functions
    assert "Return greeting." in functions["module.Example.method"]
