# Contributing to Symmetrix-XL

Bug reports, documentation improvements, tests, and focused implementation
changes are welcome. Open an issue before starting a large behavioral or API
change so its scope and backend impact can be agreed first.

Clone with `git clone --recursive`, then read the repository
[guidance index](AGENTS.md) and the nearest directory-local `AGENTS.md`.
Use the [build and test guide](docs/developer/build_and_test.md) for the
canonical editable-development and isolated-qualification environments, and
confirm environment binding with `python tools/symmetrix_build.py verify`
before citing test or benchmark results. Do not mix installation routes within
one result series.

Run the focused tests named by the local guidance, then the applicable full
suite and `uvx pre-commit run --all-files`. For documentation changes, follow
[docs/AGENTS.md](docs/AGENTS.md) and render with `make -C docs html`. LAMMPS
and accelerator tests require their corresponding runtime and hardware. State
what you tested — including backend and precision — in your pull request, and
include reproducible before/after evidence under
[benchmarks/AGENTS.md](benchmarks/AGENTS.md) for performance changes.

Keep commits cohesive with short, imperative subjects. By contributing, you
agree that your contribution is licensed under the license governing the files
you modify: MIT for the main project and GPLv2 for `pair_symmetrix`.

See the [developer documentation](docs/developer/index.md) and
[contributor guide](docs/developer/contributing.md) for architecture, build,
JIT, profiling, and documentation workflows.
