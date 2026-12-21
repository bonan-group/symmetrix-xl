# Adding a Model Family

A *family* is one retained model architecture the frontends serve: MH-0
MACE/MACEField/MACELES, MH-1 (`MACE_Nonlinear`), and MACE Polar
(`MACE_Polar`). A family owns its scientific kernels, its contract, its code
generator, its artifact adapters, and its frontend. The shared layer owns only
the contracts a family plugs into, so porting a family is parallel-friendly
inside the family files and mechanical everywhere else.

This page is the landing checklist: the family-side pattern, every shared-file
edit the tree actually requires, the worked example, the qualification gates,
and the evidence conventions.

## The shared contracts a family plugs into

**Model-architecture layer** (`libsymmetrix/source/family_interface.hpp`). The
family compiles a loaded model into a `Program`: a DAG of `OperatorNode`s
carrying contract parameters plus `BufferContract`/`LayoutContract` data, with a
`Program::fingerprint` from `program_fingerprint()`. The family also publishes
`FamilyCapabilities` (including the `target` and `precision` the bindings
report), `ArtifactRequest`/`ArtifactReadiness`, and `FamilyDiagnostics`. The
compile-time gate is the `FamilyEvaluator` concept and its `TieredFamilyEvaluator`
refinement, asserted in the family's own translation unit — for example
`static_assert(symmetrix::execution::TieredFamilyEvaluator<MACEKokkos<float>>)`
in `libsymmetrix/source/mace_kokkos_runtime.cpp`.

**Execution layer** (`libsymmetrix/source/implementation_registry.hpp`). The
family declares an `ImplementationRegistry` through
`ImplementationRegistry::declare(ImplementationDescriptor)`, mapping each
`OperatorKind` to tiered implementations
(`reference`/`portable`/`frozen`/`generated`). `plan_program()` binds the
highest qualified tier per node and returns an `ImplementationBindingReport`.
Admission is `family_backend_admits()`: a host backend needs
`has_portable_coverage()` below the generated tier, an accelerator backend may
require a ready artifact. A tier the backend cannot serve is reported false, not
degraded silently.

The report is the execution path's authority rather than a parallel
recomputation of it. Each binding carries `selected_implementation_id`
(`ImplementationBinding::selected_implementation_id` in
`implementation_registry.hpp`), which `plan_program()` seeds from the
implementation the plan bound; a family whose dispatch adds a gate the readiness
flags do not carry — a module that is loaded but not in use, a profile that is
not selected — supplies the answer through
`set_selected_implementation_resolver`, and the registry only records it. A
family that registers no resolver reports the id its declaration names, and the
field is empty when nothing was bound. The per-evaluator binding report and the
whole-plan report serialize the native field verbatim from every binding
module, so a consumer reads what ran instead of deriving it from the tier.

**Python frontend registry** (`symmetrix/source/symmetrix/family_registry.py`).
The family declares one `FamilyEntry` in a module whose basename ends in
`_family` and which exports `FAMILY_ENTRY`. `_discover_entries()` scans the
package with `pkgutil` for `DECLARATION_SUFFIX`/`ENTRY_ATTRIBUTE`, so no shared
list enumerates families: a new declaration module is registered by existing.
`FamilyRegistry.__init__` rejects duplicate keys, duplicate precedences, a
routing set other than `ROUTING_KEYS = ("direct",)`, and a routing naming an
undeclared `EvaluatorSurface`.

The compact frontend's accepted spellings are declared here too, as
`COMPACT_MODE_VOCABULARY` in `family_registry.py`: one table beside the
`FamilyEntry` data model every declaration is written against, because both
compact families resolve it and neither may own the other's vocabulary. A
compact declaration references it through its `modes` field; the compact
calculator binds the same object as `_MODE_VOCABULARY` in `calculator.py`.

**Frontend adapter and whole-model surface.** A family whose science is more
than the neutral prepared lifecycle declares `frontend_adapter` and a
`whole_model` `EvaluatorSurface`. The adapter may prepare compact topology,
geometry, and graph scalars, but the family evaluator owns one native
scientific transaction and returns only compact public results. Retained
features, product seeds, solver tables, and adjoints do not cross the frontend
boundary. MACE Polar is the reference pattern: `MacePolarKokkosT` and
`MaceNonlinearKokkosT` are public sibling evaluators over the non-public
`MaceBackboneKokkosT`; neither public family invokes the other.

Checkpoint conversion and production execution are separate contracts. An
extractor may depend on Python and an upstream framework to produce the
family's JSON. Loading and evaluating that JSON must be complete in the native
family evaluator so Python, a compact C++ consumer, and LAMMPS all execute the
same scientific program.

## Family-side pattern

Read `symmetrix/source/symmetrix/mace_family.py`,
`mace_nonlinear_family.py`, and `mace_polar_family.py` before
writing yours; each is a declaration-only module of the same shape.

`FamilyEntry` carries `key`, `precedence`, `detection`, `evaluators`, `modes`,
`schema`, `extractor`, `contract`, `generated_contract`, `codegen`, `adapters`,
`capabilities`, `frontend_adapter`, `routings`, `variants`, `surfaces`, and
`artifacts`:

- `Detection(model_types=..., architectures=...)` — the model-file keys that
  admit a model. MACE and MH-1 detect by `model_type`.
- `EvaluatorVariant` — exactly one evaluator class per precision
  (`float32`/`float64`); `declared_error` names the build-support failure a
  backend without the class must report before initializing a runtime.
- `Symbol` — a module or module attribute resolved lazily against the declaring
  package, so the entry names its schema, extractor, code generator, and adapter
  modules without importing them at declaration time.
- `CapabilityDeclaration` — the capability family string the native evaluators
  report; its key set is `family_registry.CAPABILITY_KEYS`, one cross-language
  contract read by the conformance suites, the generated matrix, and the
  frontend readiness gate.
- `EvaluatorSurface` — one evaluator capability (`key`, bound `methods`,
  `readiness` capability keys, optional `kokkos` scope). A frontend that commits
  to a surface raises `MissingCapabilityError` naming the missing method instead
  of running a fallback branch.
- `ArtifactAdapter` — one entry point per (routing, target) that prepares and
  caches an artifact. It is called `prepare(model_path, precision=..., target=...)`
  and declares which result attributes hold the library
  (`artifact_path`), the identity envelope (`manifest_path`), and which
  evaluator keywords receive the library and identity. A family whose frontend
  prepares inline, or whose adapter takes rendered source rather than a model
  file, declares none; a consumer that needs one then fails naming the routing
  and target.

`ModeVocabulary` is the accepted-spelling table: `aliases`, `primary`, and
`deprecated`. **Every accepted spelling resolves to the single `direct`
routing** — `factorized` and `direct_streamed` are aliases, not routings, and
the removed spellings raise naming mace-torch as the reference implementation.
Each `Routing(key, native_mode, surface, reduces_stress)` names the neutral
routing (`direct`), the spelling its native evaluator accepts,
the surface it drives, and whether it leaves a completed evaluation the stress
reduction can consume. The two compact families share
`family_registry.COMPACT_MODE_VOCABULARY`, declared beside the entry data model
rather than inside one family's declaration, so a compact declaration points at
it instead of owning it; a family with different rules declares its own literal
`ModeVocabulary`.

The three R1 artifact adapters share
`symmetrix/source/symmetrix/mace_jit_artifact_common.py`: `read_model_json`,
`native_evaluator`, and `require_matching_generation_version` are the Python
side of the artifact contract, so they live there once. What differs stays with
the adapter and is passed in — its own error type and message label, and the
streamed-edge policy its contract requires (`"direct"` for the compact host
adapter, `"factorized"` for its device sibling).

**Plan space**, when the family has one. `libsymmetrix/source/plan_candidate_space.hpp`
gives `PlanCandidateSpace::declare(id, evaluate)` and `PlanCandidateDescriptor`;
a family registers one descriptor per *whole* plan it can run, in declaration
order. The plan ids are the cross-language string contract — the same ids the
Python calculators accept as `_debug_execution_plan` and the native plan pin
validates — so they are family data with one native owner, never a planner-owned
table. A family that declares no plan space reports its one selected plan as an
implicit candidate.

**Names.** Family files in `libsymmetrix/source/` and
`symmetrix/source/symmetrix/` are prefixed with the family token followed by
`_` or `.`. The prefix is derived from the declared entries
(`FAMILY_PREFIX = _family_prefix(family_registry.declared_entries())` in
`symmetrix/test/test_family_naming_contract.py`), so declaring a family admits
its own files with no edit to that module;
`test_a_newly_declared_family_admits_its_files_without_editing_this_module`
pins exactly that. The token set the shared-layer leak scan greps for
(`FAMILY_TOKEN`) is still hand-maintained, because the scan looks for the
spellings a token takes in prose and not only in basenames. One family never
leaks into the shared layer: `family_interface.hpp`,
`implementation_registry.hpp`, `plan_candidate_space.hpp`, `execution_mode.hpp`,
and `family_registry.py` carry no family token.

## Shared-file edits

Nothing in the shared Python package requires registering a family by hand
(`wheel.packages = ["source/symmetrix"]`, the frontend registry is discovered
by `_family.py`, and conformance/routing-parity suites discover
`test_family_*_conformance_cases.py`). The table below lists every shared file
that actually requires an edit when landing a new family:

| File / Area | When required | Responsibility |
|---|---|---|
| `libsymmetrix/CMakeLists.txt` | Always | Add native TUs to `SYMMETRIX_SOURCE_FILES` (and `if(SYMMETRIX_KOKKOS)` for Kokkos evaluators). |
| `symmetrix/CMakeLists.txt` | Always | Add pybind11 binding TUs to `SYMMETRIX_BINDINGS` / `SYMMETRIX_BINDINGS_KOKKOS`. |
| `symmetrix/test/test_family_registry.py` (and `test_family_registry_staged.py`) | Always | Extend `SHIPPED` with `(key, module)` in `precedence` order (`0` MH-1, `1` MACE, `2` Polar; the first admitter wins an overlapping detection key). Declare any new staged knobs in `StagedDeclaration.options` under `execution_staged`/`staged` — `test_family_registry_staged.py` rejects new family-prefixed staged keywords. |
| `symmetrix/test/test_family_naming_contract.py` | Always | Extend `FAMILY_TOKEN` for the shared-layer prose leak scan (`FAMILY_PREFIX` is derived automatically from the registry). Leaving a new family out of `FAMILY_TOKEN` keeps the suite green while silently skipping leak enforcement for that family. |
| `symmetrix/test/test_family_<family>_conformance_cases.py` | Always (new file) | Register `FamilyConformance` via `conformance.registry.register_family(...)` (including `host_compiler_gated_instances`, `readiness_cases`, per-evaluator interface/binding assertions, and `RoutingParityCase` entries). If the shared `Adapter` cannot drive a family-owned `whole_model` lifecycle, keep `INSTANCE_SPECS` empty, document the harness gap, and add focused adapter/surface/admission assertions instead of inventing a fake instance. |
| `tools/generate_execution_support_matrix.py` | Always | Add `FAMILY_REQUESTS` and `FAMILY_CAPABILITIES` entries, then regenerate `docs/reference/execution_support_matrix.md` (`--check` pins drift). |
| `symmetrix/source/symmetrix/calculator.py` | Compact frontend only | Prefer a family-owned `frontend_adapter` over model-type scientific branches; adapters supply compact inputs and invoke the native whole-model method. |
| `symmetrix/source/symmetrix/__init__.py` | Custom calculator only | Extend `__all__` if exporting a standalone calculator class. |
| `symmetrix/test/test_mace_streamed_edges.py` | MH-0 plan IDs only | Extend `_DECLARED_PLAN_IDS`, native `space.declare(...)`, and `_DEBUG_EXECUTION_PLANS` when adding MH-0-shaped plan IDs. |
| `docs/` | When adding user/contract docs | Add maintained user/reference guides and update index navigation; keep raw qualification data outside tracked docs. |

## Qualification expectations for a new family

- **Declaration and naming contracts** — `pytest symmetrix/test/test_family_registry.py
  symmetrix/test/test_family_registry_staged.py symmetrix/test/test_family_naming_contract.py`.
  These fast gates catch missing surfaces, duplicate precedences, stray family
  tokens in the shared layer, or unprefixed basenames first.
- **Conformance** — `symmetrix/test/test_family_conformance.py` drives the
  neutral lifecycle (prepare, bind geometry, evaluate, reduce forces, reduce
  stress where declared) for every instance your cases module registers, and
  asserts tier parity per operator kind and portable coverage per admitted
  instance. A surface the runner cannot qualify must be reported with the
  runner it requires, never skipped or represented by a fake shared-lifecycle
  instance.
- **Interface conformance** — per-evaluator surface assertions live in your
  cases module; `symmetrix/test/test_family_interface_conformance.py` holds the
  shared runtime contract and the `static_assert` in your native TU holds the
  compile-time contract.
- **Routing parity** — `symmetrix/test/test_execution_routing_parity.py`
  parametrizes over your declared `ROUTING_CASES`, verifying numerical parity
  and fail-closed preparation when artifacts are absent.
- **Matrix regeneration with drift check** — regenerate the support matrix and
  confirm `test_execution_support_matrix.py` passes (`--check`).
- **Backend battery** — run the applicable full suite on each claimed backend
  in isolated task environments (`symmetrix doctor --json` must pass on OpenMP;
  accelerator tiers require matching architecture builds and hardware; LAMMPS
  requires a relink after native edits).
- **Required-test manifests** — add required accelerator qualification nodes to
  `symmetrix/test/cuda_runtime_required_tests.json`,
  `cuda_compiler_required_tests.json`, `cuda_staged_required_tests.json`,
  `hip_required_tests.json`, or `hip_compiler_required_tests.json` so a missing
  node fails the run instead of shrinking it.

## Evidence conventions

Qualification records are session-tagged and never overwritten, and every record
carries the extension SHA-256 it was produced with
(`identity.native_extension_sha256`). Report `us/atom` (`us/atom/step` for MPI)
as the primary metric with model, precision, backend, atom count, cutoff, skin,
effective cutoff, directed edges, timing, and memory; parse the record back and
check it against the command rather than trusting the filename. Keep raw
measurements under `benchmarks/` and prune superseded reports instead of letting
several sessions' numbers coexist. Do not commit benchmark records or generated
binaries to the documentation tree.

## Intentional checklist friction

The remaining shared edits are explicit by design rather than technical debt:

- **Explicit build graph**: CMake source lists cannot be globbed silently; an
  unlisted TU would otherwise fail silently on a backend.
- **Asserted family set**: `SHIPPED` and `precedence` enforce exact discovery
  order and prevent accidental registration changes.
- **Drift-pinned support matrix**: `tools/generate_execution_support_matrix.py`
  keeps public contracts synchronized with the family registry.
- **Prose-aware leak scan**: `FAMILY_TOKEN` catches family spellings in shared
  comments and strings that filename prefixes alone cannot detect.
- **Plan-ID collision point**: `test_mace_streamed_edges.py` cross-checks MH-0
  plan IDs between native C++ and Python, so changes to plan IDs touch it.
