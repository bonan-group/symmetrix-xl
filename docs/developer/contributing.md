# Contributing

Open an issue before starting a large behavioral or API change so its scope and
backend impact can be agreed first. Clone with `git clone --recursive`, then
read the repository root `AGENTS.md` and the nearest directory-local
`AGENTS.md` before editing.

## Development and testing workflow

Use {doc}`build_and_test` for the canonical worktree-development and
isolated-qualification routes: editable installation with the shared CPU build
for ordinary development, and `python tools/symmetrix_build.py install` in a
fresh task environment for qualification or release evidence. Run
`python tools/symmetrix_build.py verify` before citing test or benchmark
results.

Run focused tests first, then the applicable full suite and
`uvx pre-commit run --all-files`.

## Documentation workflow

To build documentation locally, install `./symmetrix[test,docs]` in the
canonical editable install command from {doc}`build_and_test` (or use the
`uvx` Sphinx invocation documented in `docs/AGENTS.md`), then render with
warnings as errors:

```bash
make -C docs html
```

Changes merged to `main` are published to GitHub Pages at
<https://bonan-group.github.io/symmetrix-xl/> by the `Documentation` workflow.
Follow `docs/AGENTS.md` for maintained/generated/archival ownership and the
focused documentation contract tests.

Use MyST Markdown for maintained contracts and guides. Keep reproducible
qualification drivers under `benchmarks/` and raw results outside tracked
documentation. Record the source revision and measured environment with results.
Do not use a result from a retired ABI, artifact generation, or execution
variant as a current support claim; the generated
{doc}`/reference/execution_support_matrix` is the release-facing source of
truth. Changes to an execution or installation contract must update
implementation and documentation together; adding a model family follows
{doc}`adding_a_family`.

## Licensing

Contributions are licensed under the license governing the modified files:
MIT for the main project and GPLv2 for `pair_symmetrix`.
