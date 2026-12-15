# Contributing

Read the repository root `AGENTS.md` and the nearest directory-local
`AGENTS.md` before editing. Use {doc}`build_and_test` for the canonical
worktree-development and isolated-qualification routes: editable installation
with the shared CPU build for ordinary development, and the maintained build
frontend in a fresh task environment for qualification or release evidence.

For documentation, select `./symmetrix[test,docs]` in the canonical editable
install command from {doc}`build_and_test`; do not run a second unfingerprinted
package reinstall. Then render with warnings as errors:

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

Run focused tests first, then the applicable suite and pre-commit as specified
by the root and nearest local guidance. Keep README files as human-facing
prose and directory-local `AGENTS.md` files as enforcement plus links; update
both sides of a moved workflow rather than leaving competing instructions.
