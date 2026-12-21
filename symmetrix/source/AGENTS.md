# Python Frontend and Binding Guidance

## Purpose

`source/symmetrix/` owns the Python frontend, ASE calculators, model-family
contracts, conversion code, and CLI. `source/cpp/` owns the pybind11 adapters
between those Python APIs and the native library. Distribution metadata belongs
to [`symmetrix/AGENTS.md`](../AGENTS.md); numerical kernels belong to
[`libsymmetrix/AGENTS.md`](../../libsymmetrix/AGENTS.md).

## Model dispatch chain

Model file → extractor → family contract → Python surface → binding → native
class:

- MH0: `extract_mace_data` (routes nonlinear, polar, and LES models
  internally) → `mace_execution_contract` (`mace_family.py`) → `Symmetrix`
  calculator or `Pipeline` route (`two_layer` / `single_layer` / `macefield`)
  → `family_registry.resolve_model_evaluator_class` → `MACEKokkos` /
  `MACEKokkosFloat` (`cpp/mace_kokkos.cpp`).
- MH1: `extract_mace_nonlinear_data` → `make_execution_mh1_contract`
  (`mace_nonlinear_family.py`) → calculator (`whole-module` default, `bundle`
  opt-in) or `Pipeline` route `mh1` → `MACENonlinearKokkos` /
  `MACENonlinearKokkosFloat` (`cpp/mace_nonlinear_kokkos.cpp`); the staged
  walk binds through `_execute_mh1_pipeline_forward` and
  `mh1_pipeline_native.py`.
- Polar: `extract_mace_polar_data` → `make_execution_polar_backbone_contract`
  (`mace_polar_family.py`) → calculator plus `MacePolarFrontendAdapter` →
  `MACEPolarKokkos` (`cpp/mace_polar_binding.hpp`). The calculator staged
  route mounts the MH1 stage set on host, CUDA, and HIP, with the target
  following the loaded device. The `Pipeline` route `polar` creates a
  `PolarPipelineSession` for the whole-model transaction.
- LES: detected inside `extract_mace_data` → `MACELESKokkos` /
  `MACELESKokkosFloat` (`cpp/mace_les_kokkos.cpp`). Staged LES reuses the MH0
  foundation bundle, explicit-only, and reads the row-sorted staged slabs
  through the node-to-row map.

The calculator staged surface (`execution_pipeline='staged'`) is the declared
future production path (see the root routes table); `whole-module` stays the
default and the escape hatch. The two-layer field route publishes
`polarizability` and `becs` by central field differences of the staged
`polarization` and forces at six perturbed graph-level fields, with one
recorded step (`calculator._STAGED_RESPONSE_FIELD_STEP`); the native
response entries keep their refusals. The alchemical route is admitted on
staged and its expanded graph is prepared on the host: a resolved `kokkos`
or `automatic` neighbor backend is inert for it, exactly as whole-module's
`_alchemical_inputs` is. `joined_neighbor_skin` is admitted at any value at
least `neighbor_skin`: multi-structure joined batches are served by
`symmetrix/source/symmetrix/batch.py` (`Symmetrix.evaluate_batch` and
`JoinedBatchEvaluator`) on both routes (`MACE`, `MACE_Nonlinear`, `MACEField`,
`MACELES`, and `MACE_Polar` whole-module and staged), and the `kokkos` neighbor backend is admitted
(the device neighbor graph) for single-structure evaluations.
The execution observer is admitted on staged `MACE` and `MACEField` and
published in `results["factorized_observer"]` as the fields the walk
retained; the staged `MACELES` route refuses it by name. `metal=True` is
refused by name at configuration before any platform or device check (no
Metal staged route exists), and parameter gradients still refuse in the
native setters.

## Working here

- Keep public API behavior synchronized with
  [the Python API reference](../../docs/reference/python_api.md) and the
  relevant user documentation.
- Read [the pipeline lockstep contract](../../docs/developer/pipeline_lockstep.md)
  before changing staged pipelines, native cursors, source overrides, live
  swaps, or comparison code.
- Keep optional PyTorch, MACE, metatrain, and comparison dependencies on their
  explicit conversion or comparison paths. Ordinary installed ASE evaluation
  must not acquire a comparison-framework dependency.
- Register new binding translation units in `symmetrix/CMakeLists.txt` and new
  binding entry points through the existing native module registration.

## Python rules

- Preserve the established calculator and CLI APIs, model-family admission
  checks, and backend-failure behavior. Do not hide a selected-route failure
  behind an implicit fallback.
- Keep generation, cache, and source-identity inputs explicit and synchronized
  with the native metadata they affect.
- Use the test markers and fixture contracts in
  [`symmetrix/test/AGENTS.md`](../test/AGENTS.md) rather than creating a parallel
  test-selection convention.

## Binding rules

- Expose owned native objects through `py::class_` handles; do not expose raw
  owning pointers or move scientific kernels into the binding layer.
- Keep Python argument parsing, cursor-generation guards, state-access
  generation updates, and Python result construction under the GIL.
- Release the GIL only around native compile, execute, swap, step, or reset
  regions that touch no Python object. Reacquire it before creating `py::dict`,
  `py::list`, or other Python results, matching `pipeline_cursor.cpp`.
- Preserve native ownership and failure atomicity across a GIL release: a
  failed candidate swap must leave the prior module, state, and generation
  token valid.

## Verification

Run the full affected Python or binding test file on CPU and each available
qualification backend. For staged cursor or pipeline changes, also run
`pytest benchmarks/tests/test_pipeline_lockstep.py`; lockstep is correctness
evidence, not a timing substitute.
