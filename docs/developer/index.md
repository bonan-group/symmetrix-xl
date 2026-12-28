# Developer Guide

This section documents source ownership, backend builds, qualification, JIT,
and performance work. It is intentionally more detailed and less stable than
the user guide.

Use the generated {doc}`/reference/execution_support_matrix` and the user guide
for the current public contract. Reproduce qualification with the maintained
benchmark drivers and record the exact source, model, toolchain, hardware, and
workload before making support or performance claims.

- **Onboarding & builds**: {doc}`contributing`, {doc}`build_and_test`, {doc}`dcu_wheels`, {doc}`release`
- **Architecture & execution**: {doc}`architecture`, {doc}`execution_planner`, {doc}`adding_a_family`, {doc}`jit_and_artifacts`
- **Kernels, profiling & debugging**: {doc}`kokkos_programming_guide`, {doc}`openmp_simd`, {doc}`runtime_and_profiling`, {doc}`batch_scaling`, {doc}`pipeline_lockstep`, {doc}`oracle_corpus`

```{toctree}
:maxdepth: 1

contributing
build_and_test
dcu_wheels
runtime_and_profiling
batch_scaling
kokkos_programming_guide
architecture
execution_planner
adding_a_family
jit_and_artifacts
release
pipeline_lockstep
oracle_corpus
openmp_simd
```
