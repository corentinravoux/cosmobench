# cosmobench

**cosmobench** — Benchmark harness measuring whether agent skills (cosmoskill, thcosmoskill) improve LLM answers in cosmology.

It runs the same questions under several arms (no plugin, the plugin under test, with or
without a paper-fetching tool) through Claude Code in a sandbox, grades the answers and
compares arms across runs, plugin versions and models. The benchmark is v5: a citation
check of 158 items (632 claims) scored right − p·wrong at p = 1, 3, 9, and 40 CosmoPaperQA
questions. It is for the maintainers of skill packages, as the check before a release.

- [Getting started](getting-started.md): install and a first run.
- [API reference](api/index.md): generated from the docstrings.
