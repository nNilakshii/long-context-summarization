# Long Context Summarization

Hierarchical summarization system that produces multi-level descriptions of large Python codebases. The pipeline generates:

- function-level docstring style summaries with a fine-tuned CodeT5 model
- file-level narratives synthesized by a long-context LED (Longformer Encoder-Decoder)
- repository-level overviews that stitch together file insights

The project aims to accelerate onboarding for new contributors, offer a semantic map for navigating complex repositories, and evaluate summary quality with embedding-based metrics.

## Repository Layout

```
├── config/              # YAML configuration presets
├── notebooks/           # Exploratory analyses and experimentation
├── src/long_context_summarization/
│   ├── code_parsing/    # Repository traversal and code extraction utilities
│   ├── summarizers/     # Model interfaces for CodeT5 and LED
│   ├── evaluation/      # Embedding-based metrics and reports
│   ├── utils/           # Shared helpers (logging, caching, batching)
│   └── pipeline.py      # Orchestrates the hierarchical summarization stages
└── tests/               # Unit and integration tests
```

## Getting Started

1. Create and activate a Python 3.10+ environment.
2. Install dependencies:
   ```sh
   pip install -e .
   ```
3. Run tests to ensure the environment is set up correctly:
   ```sh
   pytest
   ```
4. Use the CLI entry point once implemented:
   ```sh
   summarize-repo /path/to/target --config config/default.yaml
   ```

## Next Steps

- Implement repository parsing with robust filtering.
- Integrate CodeT5 fine-tuned weights for function summarization.
- Add LED-based summarization for file and repository levels.
- Develop Sentence-BERT based evaluation suite and reporting.
- Provide sample outputs and runbooks for onboarding developers.
