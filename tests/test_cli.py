"""CLI integration tests."""

import textwrap

from long_context_summarization import cli


def test_cli_summarize_generates_output(tmp_path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()

    module_source = textwrap.dedent(
        '''
        def greet(name: str) -> str:
            """Return a friendly message."""
            return f"Hello {name}!"
        '''
    )
    (repo_root / "module.py").write_text(module_source, encoding="utf-8")

    config_path = tmp_path / "config.yaml"
    config_content = textwrap.dedent(
        '''
        scanner:
          include_patterns:
            - "**/*.py"

        models:
          function_level:
            model_name: "dummy"
            device: "cpu"
            batch_size: 2
          file_level:
            model_name: "dummy"
            device: "cpu"
            batch_size: 1
          repository_level:
            model_name: "dummy"
            device: "cpu"
            batch_size: 1
        '''
    )
    config_path.write_text(config_content, encoding="utf-8")

    exit_code = cli.run(
      [
        str(repo_root),
        "--config",
        str(config_path),
        "--output-dir",
        str(tmp_path / "artifacts"),
      ]
    )

    assert exit_code == 0
    assert (tmp_path / "artifacts" / "repository_summary.txt").exists()
