# Native Library Guidance

## Purpose

`libsymmetrix/` owns the C++20 native library, Kokkos backends, standard M0/R0
modules, factorized execution, stateful pipeline cursors, and CMake integration.
`source/metal/` contains the separate Objective-C++ Metal layer. Python
packaging belongs to `symmetrix/`; LAMMPS pair styles belong to
`pair_symmetrix/`.

The universal build, test, JIT-trust, and benchmark rules are in
[the root guidance](../AGENTS.md).

## Route and file map

Whole-module evaluators are build-time classes; staged routes are cursors over
them executing JIT-rendered stage modules. Symbols are the stable interface;
line numbers drift.

Evaluator classes:

- `MACEKokkos<Precision>` (`mace_kokkos.hpp`) — MH0 whole-module, standalone.
  Stage numerics: R0/R1/Y/A0/M0 and reverse in `mace_kokkos_first_interaction.cpp`;
  H1/Phi1 in `mace_kokkos_h1_phi1.cpp`; A1/M1/H2/readouts in
  `mace_kokkos_second_interaction.cpp`; force/stress reduction in
  `mace_kokkos_evaluate.cpp`; response in `mace_kokkos_response.{cpp,tpp}`;
  parse/plan/policy and JIT+Metal loaders in `mace_kokkos_{model,runtime}.cpp`;
  prepared lifecycle in `mace_kokkos_factorized_{lifecycle,execution,analysis}.*`.
  `mace_standard_{m0,r0,m1}.hpp` built-in specializations are
  `deprecated_for_new_specializations`; new M0 work belongs to RTC.
- `MaceBackboneKokkosT<Precision>` (`mace_nonlinear_kokkos.hpp`, implementation
  `mace_nonlinear_kokkos_impl.tpp`) — shared whole-module base for MH1 and
  polar only (`MaceBackboneSchema` admits `mh1`/`polar`); not a registered
  family. `MaceNonlinearKokkosT` (MH1) and `MacePolarKokkosT` (polar) derive
  from it; `MACELESKokkos` derives from `MACEKokkos` instead.

Staged execution:

- MH0 foundation: `FoundationPipelineCursor` (`foundation_pipeline_cursor.hpp`)
  drives `MACEKokkos<float>::execute_foundation_pipeline_impl`.
  `mace_kokkos_foundation_pipeline.cpp` owns topology, admission, bundle
  loaders, workspace, transitions, and fused GEMMs — not stage bodies. Stage
  bodies are rendered by `jit_stage_render_{m,r0,r1,readout}.cpp` (dispatch
  `render_stage_source`) and resolved by `jit_mh0_stage_registry.cpp`;
  `jit_codegen_r1_host.*` is a different generator and is not the foundation
  renderer. Rendered modules always load; a bundle-load failure rolls back to
  whole-module evaluation and records the first refusal's text in
  `foundation_pipeline_last_rejection_reason`. The readout `warp_double` body
  is an FP64 oracle, not selected by production routes.
- MH1: `MaceBackboneKokkosT::execute_mh1_pipeline_forward` / `_reverse`
  (`impl.tpp`) construct `Mh1PipelineCursorT` and run it to completion. Layer
  primitives: `mh1_pipeline_{forward,reverse}.cpp`; compaction:
  `mh1_pipeline_compact_graph.cpp`; cursor/workspace/packet/sequence:
  `mh1_pipeline_{cursor,workspace,packet,sequence}.*`; shared seams:
  `mh1_interlude_seams.hpp`. Renderers:
  `jit_stage_render_mh1_{r,h,m,c,readout}.cpp` (17 stages; the same algebra
  as the monolith, emitted twice). `mh1_pipeline_executor.cpp` is a test
  harness only.
- Whole-module MH1 also loads rendered plugins: host v7 / CUDA v5 from the
  Python codegen, including the four `spline_r_{forward,reverse}_kernel_{0,1}`
  NVRTC kernels. The generated host spline branch is dead
  (`generated_spline_r_program` is never set); v5/v6 host loaders are retired.

Compile-mode taxonomy: build-time `.cpp`; template `.tpp` included by its
`.cpp` (never compiled standalone); rendered stage modules — host shared
library via CXX subprocess and dlopen, `sm_120` via NVRTC; retired or
never-executed rendered branches are marked above.

## Working here

- For Kokkos CPU/CUDA/HIP routes, use the maintained build frontend and the
  [build and test guide](../docs/developer/build_and_test.md), not a second
  handwritten CMake workflow. Metal is an explicit exception: the frontend has
  no Metal option. Use the ordinary macOS package route in
  [the Metal guide](../docs/user/metal.md) for the extension or the standalone
  `source/metal/CMakeLists.txt` route for native runtime qualification.
- Follow the [Kokkos programming guide](../docs/developer/kokkos_programming_guide.md)
  and [OpenMP SIMD standard](../docs/openmp_simd_coding_standard.md).
- Read the [pipeline lockstep contract](../docs/developer/pipeline_lockstep.md)
  before changing staged pipelines, cursors, source overrides, or live swaps.
- Keep `libsymmetrix/CMakeLists.txt` and the established source partitioning
  synchronized when adding or moving translation units.
- Generated R1 sources and binaries are cache artifacts, not source files.
  Do not edit `external/`; carry necessary vendored-dependency changes through
  the pinned patch and CMake machinery under `cmake/`.

## Local rules

- Keep C++20 style and established snake-case APIs. Comments should explain
  only non-obvious numerical, ownership, or backend constraints.
- Use `std::size_t` or an explicitly 64-bit type for flattened indices and
  large execution ranges; widen operands before multiplication.
- SIMD writes must be lane-private, disjoint, or reduced. Use host-launched
  KokkosBlas for whole-array operations and KokkosBatched or native SIMD inside
  workers. External CBLAS from OpenMP workers is allowed only under the
  centralized runtime-compatibility policy; otherwise use Kokkos contractions.
- Parallel tests must prove worker participation and nontrivial speedup.
- Do not apply Kokkos partitioning assumptions blindly to `source/metal/`; its
  Objective-C++ sources and CMake path have a separate backend contract.
- Kokkos CPU/CUDA/HIP correctness is qualified through the affected
  Python/native tests and, for staged execution, lockstep. Metal additionally
  provides the standalone `symmetrix_metal_selftest` runtime executable.

## Verification

Run the full affected test file under `symmetrix/test/` on CPU and each
available qualification backend; focused `-k` selections are smoke checks only.
For staged pipeline changes, also run
`pytest benchmarks/tests/test_pipeline_lockstep.py`. After native changes that
affect LAMMPS, follow the relinking and runtime qualification rules in
[`pair_symmetrix/AGENTS.md`](../pair_symmetrix/AGENTS.md).

On Apple platforms, qualify native Metal changes with the standalone runtime
self-test and then the model-level parity tests:

```bash
cmake -S libsymmetrix/source/metal -B "$build/metal" \
  -DSYMMETRIX_METAL_SELFTEST=ON
cmake --build "$build/metal" --target symmetrix_metal_selftest
"$build/metal/symmetrix_metal_selftest"
python -m pytest symmetrix/test/test_metal_execution.py
```
