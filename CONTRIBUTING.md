# Contributing

Run the lightweight suite from a checkout with `uv sync --locked` and `uv run --locked pytest -q`. For the acoustic scorer tests, include the audio extra with `uv run --locked --extra audio pytest -q`. Unit tests exercise the CTC loss on small tensors and run without model downloads. Build the wheel and source archive with `uv build`.

For a normalization change, include the written transcript, language code, expected spoken form and candidate backend in the pull request. Add a focused regression test. Include the span's selection status when reporting an audio mismatch. Share recordings only when you have permission to redistribute them.

For benchmark changes, keep the input manifest and scoring settings comparable and follow the [evaluation protocol](docs/BENCHMARK.md).
