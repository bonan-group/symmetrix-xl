"""Focused coverage for the generated execution support matrix.

The matrix is the documentation of the public execution surface, so this module
pins that it is *derived* rather than maintained: the committed document equals
a fresh generation from the declared family registry, the generator refuses a
declaration it cannot describe, and the qualification boundary is stated by
the generated rows themselves.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools" / "generate_execution_support_matrix.py"
DOCUMENT = ROOT / "docs" / "reference" / "execution_support_matrix.md"


@pytest.fixture(scope="module")
def matrix():
    spec = importlib.util.spec_from_file_location(
        "generate_execution_support_matrix", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # The generator declares dataclasses, so it must be importable by name
    # before it executes for the postponed annotations to resolve.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _entries():
    from symmetrix import family_registry

    return family_registry.declared_entries()


def _with_entries(matrix, replacements):
    """Return the declared entries with ``replacements`` applied by family key."""

    return [
        replacements.get(entry.key, entry)
        for entry in matrix._registry().declared_entries()
    ]


def test_document_equals_a_fresh_generation(matrix):
    current = DOCUMENT.read_text()
    assert current == matrix.apply(current, matrix.render_matrix())


def test_generated_block_appears_once_and_regenerates_stably(matrix):
    document = DOCUMENT.read_text()

    assert document.count(matrix.BEGIN_MARKER) == 1
    assert document.count(matrix.END_MARKER) == 1
    applied = matrix.apply(document, matrix.render_matrix())
    assert matrix.apply(applied, matrix.render_matrix()) == applied


def test_generated_matrix_describes_complete_maceles_models(matrix):
    generated = matrix.render_matrix()

    assert "`model_type` `MACE`/`MACELES`/`MACEField`" in generated
    assert "Kokkos (float32, float64; `model_type` `MACE`/`MACEField`)" in generated
    assert "Kokkos (float32, float64; `model_type` `MACELES`)" in generated
    assert "MACELESKokkos" not in generated
    assert "MACELES evaluates its LES term in the direct routing" in generated
    assert "MACELES does not support fixed-workspace plans" in generated
    assert "MACELES is not supported in LAMMPS" in generated


def test_staged_mh1_batch_admission(matrix):
    batch = matrix.render_matrix().split("## Multi-structure batch evaluation")[1]
    batch = batch.split("\n## ")[0]
    assert "`mh1-bundle`" in batch
    assert 'execution_staged={"pipeline_walk": "native"}' in batch
    assert "alchemical batches" in batch
    assert "one selected prediction head" in batch
    assert "`ElementMixture`" in batch
    assert "`AlchemicalConfig`" in batch
    assert "untiled" in batch
    assert "host-built neighbor lists" in batch
    assert "`float32` or `float64` where admitted" in batch
    refused = batch.split("Refused by name")[1]
    assert "SYMMETRIX_NEIGHBOR_BACKEND=kokkos" in refused
    assert "use_tiled_execution=True" in refused
    assert "MH-1 staged," not in refused
    assert "`MACEField`" in batch
    assert "`MACELES`" in batch
    assert "`MACE_Polar`" in batch
    assert "polarizability" in refused
    assert "mixed-axis PBC" in refused


def test_check_mode_reports_a_drifted_document(matrix, tmp_path, monkeypatch):
    drifted = tmp_path / "execution_support_matrix.md"
    drifted.write_text(
        DOCUMENT.read_text().replace(
            "| `MACE_Nonlinear` (mace-nonlinear) | `stress` | qualified |",
            "| `MACE_Nonlinear` (mace-nonlinear) | `stress` | experimental |",
        )
    )
    monkeypatch.setattr(matrix, "DOCUMENT", drifted)

    assert matrix.main(["--check"]) == 1
    assert matrix.main([]) == 0
    assert matrix.main(["--check"]) == 0
    assert drifted.read_text() == DOCUMENT.read_text()


def test_the_matrix_documents_every_declared_mode_and_capability_key(matrix):
    from symmetrix import family_registry

    entries = _entries()
    matrix.validate(entries)

    for entry in entries:
        documented = {row.mode for row in matrix.FAMILY_REQUESTS[entry.key]}
        assert documented == set(entry.modes.canonical_modes), entry.key
    keys = {
        row.key for entry in entries for row in matrix.FAMILY_CAPABILITIES[entry.key]
    }
    assert keys == set(family_registry.CAPABILITY_KEYS)


def test_each_family_documents_every_capability_once(matrix):
    for family, rows in matrix.FAMILY_CAPABILITIES.items():
        keys = [row.key for row in rows]

        assert len(keys) == len(set(keys)), family


def test_device_artifact_limits_state_the_cuda_and_hip_boundary(matrix):
    """The device-artifact rows must state the real accelerator boundary.

    The MH-1 plugin, the MH-0 R1/operator artifacts, and the Polar generated
    backbone subprogram all prepare and execute device plugin artifacts on
    qualified HIP gfx1151 builds, so no family may declare CUDA-only device
    artifacts, and every row keeps the unqualified-architecture boundary.
    """

    for family, rows in matrix.FAMILY_CAPABILITIES.items():
        row = next(r for r in rows if r.key == "device_artifact")

        assert "CUDA" in row.limits, family
        assert "HIP" in row.limits, family
        assert "gfx1151" in row.limits, family
        assert "remain unqualified" in row.limits, family
        assert "a CUDA-capable build is required" not in row.limits, family

    polar = next(
        r
        for r in matrix.FAMILY_CAPABILITIES["MACE_Polar"]
        if r.key == "device_artifact"
    )
    assert "runtime-qualified from source builds only" in polar.limits

    generated = matrix.render_matrix()
    assert "a CUDA-capable build is required" not in generated


def test_a_declared_mode_without_a_request_row_is_rejected(matrix):
    from symmetrix import family_registry

    entry = family_registry.declared_registry().by_key("MACE")
    extended = dataclasses.replace(
        entry,
        modes=family_registry.ModeVocabulary(
            aliases={**entry.modes.aliases, "streamed_v2": "streamed_v2"},
            primary=(*entry.modes.primary, "streamed_v2"),
            deprecated=entry.modes.deprecated,
        ),
    )

    with pytest.raises(ValueError, match="the request table documents"):
        matrix.validate(_with_entries(matrix, {"MACE": extended}))


def test_an_undeclared_capability_key_is_rejected(matrix):
    rows = matrix.FAMILY_CAPABILITIES["MACE"]
    tampered = dict(matrix.FAMILY_CAPABILITIES)
    tampered["MACE"] = (
        dataclasses.replace(rows[0], key="telemetry"),
        *rows[1:],
    )
    original = matrix.FAMILY_CAPABILITIES
    matrix.FAMILY_CAPABILITIES = tampered
    try:
        with pytest.raises(ValueError, match="undeclared capability 'telemetry'"):
            matrix.validate()
    finally:
        matrix.FAMILY_CAPABILITIES = original


def test_an_omitted_capability_key_is_rejected(matrix):
    tampered = {
        family: tuple(row for row in rows if row.key != "device_artifact")
        for family, rows in matrix.FAMILY_CAPABILITIES.items()
    }
    original = matrix.FAMILY_CAPABILITIES
    matrix.FAMILY_CAPABILITIES = tampered
    try:
        with pytest.raises(
            ValueError, match=r"omits the declared keys \['device_artifact'\]"
        ):
            matrix.validate()
    finally:
        matrix.FAMILY_CAPABILITIES = original


def test_a_rejected_request_without_a_reason_is_rejected(matrix):
    from symmetrix import family_registry

    entry = family_registry.declared_registry().by_key("MACE")
    extended = dataclasses.replace(
        entry,
        modes=family_registry.ModeVocabulary(
            aliases={**entry.modes.aliases, "streamed_v2": "streamed_v2"},
            primary=(*entry.modes.primary, "streamed_v2"),
            deprecated=entry.modes.deprecated,
        ),
    )
    rejected = matrix.RequestRow(
        mode="streamed_v2",
        label="`streamed_v2`",
        admitted=False,
        artifact="None",
        lammps="Not supported",
    )
    original = matrix.FAMILY_REQUESTS
    matrix.FAMILY_REQUESTS = {
        **original,
        "MACE": (*original["MACE"], rejected),
    }
    try:
        with pytest.raises(ValueError, match="rejects 'streamed_v2' without a reason"):
            matrix.validate(_with_entries(matrix, {"MACE": extended}))
    finally:
        matrix.FAMILY_REQUESTS = original


def test_the_document_keeps_the_recorded_public_requests(matrix):
    document = DOCUMENT.read_text()

    request_table = document.split("## Declared evaluator capabilities", 1)[0]
    for spelling in ("`direct`", "`auto`", "`factorized`", "`direct_streamed`"):
        assert spelling in request_table
    for removed in (
        "`non-compiled`",
        "`materialized`",
        "`all_interactions`",
    ):
        assert removed not in request_table


def test_polar_lammps_rows_distinguish_mpi_and_single_rank(matrix):
    """Every Polar routing documents its narrow native LAMMPS contract."""

    rows = {row.mode: row for row in matrix.FAMILY_REQUESTS["MACE_Polar"]}

    for row in rows.values():
        assert "`symmetrix/mace/polar/kk`" in row.lammps
        assert "one MPI rank" in row.lammps
        assert "complete system" in row.lammps
        assert "domain decomposition" in row.lammps
        assert "mpi_message_passing" in row.lammps
        assert "polar_pme_mesh" in row.lammps
    assert "artifact-free portable `pair_spline_v1`" in rows["direct"].lammps

    capabilities = {row.key: row for row in matrix.FAMILY_CAPABILITIES["MACE_Polar"]}
    assert (
        "HIP gfx1151 is runtime-qualified from source builds only"
        in capabilities["target"].limits
    )
    assert capabilities["stress"].status == "qualified"
    assert "exact-zero isolated stress" in capabilities["stress"].scope
    assert (
        "Distributed Polar LAMMPS requires explicit PME"
        in capabilities["stress"].limits
    )


def test_staged_training_documents_combined_direction_and_execution_space(matrix):
    training = matrix.render_matrix().split("## Staged MH-0 fine-tuning")[1]
    training = training.split("\n## ")[0]
    assert "one fixed-graph central-difference pair" in training
    assert "optimizer updates run in the evaluator's Kokkos execution space" in training


def test_generated_matrix_documents_runtime_jit_and_standalone_prebuild(matrix):
    generated = matrix.render_matrix()

    assert "## Preparation routes" in generated
    assert "Runtime JIT (primary)" in generated
    assert "Cold preparation" in generated
    assert "Warm preparation" in generated
    assert "At most four workers compile distinct missing stages" in generated
    assert "`stage_jobs=1` compiles sequentially" in generated
    assert "Standalone native prebuild" in generated
    assert "`python tools/symmetrix_build.py stage-package" in generated
    assert "`symmetrix-stage-bundle-prepare`" in generated
    assert "Runs only after a native build produced the prepare executable" in (
        generated
    )
    assert "no configure-time or build-time dependency" in generated
    assert "--target host|sm_120|gfx<arch>" in generated


def test_generated_matrix_documents_semantic_stage_identity_and_trust(matrix):
    generated = matrix.render_matrix()

    assert "## Stage identity and package/cache behavior" in generated
    assert "SHA-256 of the semantic generated source" in generated
    assert "query-only metadata block" in generated
    assert "No bundle key, request key, model-file key, or path participates" in (
        generated
    )
    assert (
        "Installed package entries contain only the artifact and its per-stage "
        "manifest" in generated
    )
    assert "trusted release provenance" in generated
    assert "Installed package roots are read-only and are never a write target" in (
        generated
    )
    assert "cache root equal to or inside a package root is refused" in generated


def test_generated_matrix_documents_lammps_staged_execution_space(matrix):
    generated = matrix.render_matrix()

    assert "## LAMMPS staged execution" in generated
    assert (
        "`execution_stage_pipeline staged` is admitted on host CPU, HIP, "
        "and CUDA builds for MH0, MH1, and `MACE_Polar`, with "
        "the device stage target derived from the loaded device's "
        "architecture" in generated
    )
    assert "`symmetrix/mace/polar/kk`" in generated
    assert "`symmetrix/mace/polar/float32/kk`" in generated
    assert "`SYMMETRIX_MPI_TRANSPORT`" in generated
    for transport in ("nccl", "gpu-aware-mpi", "host-staged-mpi"):
        assert f"`{transport}`" in generated
    assert (
        "Development and qualification happen on `sm_120`, `sm_80`, and "
        "`gfx1151`; those are the architectures with recorded evidence, not "
        "an admission list" in generated
    )
    assert "there is no host, whole-module, or other-device fallback" in generated
    assert "MH1 executes the whole-module plugin" in generated
    assert "MH0 executes the native monolith direct route" in generated
    for keyword in (
        "`execution_stage_pipeline staged|whole-module`",
        "`stage_prepare_request <path>`",
        "`stage_package_root <dir>`",
        "`stage_compile_on_miss yes|no|package-only`",
        "`mh1_walk auto|native|whole-module`",
    ):
        assert keyword in generated


def test_generated_matrix_records_the_removed_stage_transport(matrix):
    generated = matrix.render_matrix()

    assert "## Removed stage interfaces" in generated
    assert (
        "LAMMPS pair keywords `execution_mh1_pipeline`, `mh1_bundle`, "
        "`mh1_prepare_request`, `mh1_package_bundles`, and "
        "`mh1_compile_on_miss`" in generated
    )
    assert "Removed without aliases" in generated
    assert "CMake stage-prebuild" in generated
    assert "Bundle manifest" in generated


def test_generated_matrix_names_the_retained_python_staged_opt_in(matrix):
    generated = matrix.render_matrix()

    assert "`Symmetrix(..., execution_pipeline='staged')`" in generated
    assert "`prepare_model(..., stages=True)`" in generated


def test_the_preparation_routes_cover_every_policy_pipeline(matrix):
    from symmetrix.policy import load_policy_tables

    pipelines = {
        recipe.pipeline for recipe in load_policy_tables().artifact_recipes.values()
    }
    documented = {route.pipeline for route in matrix.PREPARATION_ROUTES}

    assert documented == pipelines
    matrix.validate(_entries())

    original = matrix.PREPARATION_ROUTES
    matrix.PREPARATION_ROUTES = tuple(
        route for route in original if route.pipeline != "whole-module"
    )
    try:
        with pytest.raises(ValueError, match="preparation routes"):
            matrix.validate(_entries())
    finally:
        matrix.PREPARATION_ROUTES = original


def test_the_lammps_staged_cells_cover_every_bundle_recipe(matrix):
    from symmetrix.policy import load_policy_tables

    bundle_model_types = {
        recipe.model_type
        for recipe in load_policy_tables().artifact_recipes.values()
        if recipe.pipeline == "bundle"
    }
    documented = {
        model_type
        for cell in matrix.LAMMPS_STAGED_CELLS
        for model_type in cell.model_types
    }

    assert bundle_model_types <= documented
    declared = {entry.key for entry in _entries()}
    assert {cell.family for cell in matrix.LAMMPS_STAGED_CELLS} <= declared


def test_the_explicit_stage_cells_match_the_policy_admission(matrix):
    """The generated cells state exactly the policy's explicit admission."""

    from symmetrix.policy import load_policy_tables

    admitted = dict(load_policy_tables().explicit_stage_recipes)
    documented = {cell.model_type for cell in matrix.EXPLICIT_STAGE_CELLS}
    assert documented == {model_type for model_type, _ in admitted}

    for cell in matrix.EXPLICIT_STAGE_CELLS:
        assert cell.recipe == admitted[(cell.model_type, "host")]
        for backend, column in (
            ("host", cell.host),
            ("cuda", cell.sm120),
            ("hip", cell.hip),
        ):
            is_admitted = (cell.model_type, backend) in admitted
            assert column.startswith("supported") is is_admitted


def test_the_generated_matrix_documents_explicit_stage_admission(matrix):
    generated = matrix.render_matrix()

    assert "## Explicit staged preparation" in generated
    assert "`mh0-les-foundation-bundle`" in generated
    assert (
        "supported: the stage target derives from the loaded device (gfx1151 qualified)"
        in generated
    )
    assert "an FP64 request refuses before any compile, on every backend" in generated
    assert "the pipeline-session route refuses MACELES by name" in generated


def test_a_drifted_explicit_stage_cell_is_rejected(matrix):
    original = matrix.EXPLICIT_STAGE_CELLS

    index = next(
        position
        for position, cell in enumerate(original)
        if cell.model_type == "MACELES"
    )
    tampered = list(original)
    cell = tampered[index]
    tampered[index] = type(cell)(
        model_type="MACELES",
        recipe="mh0-foundation-bundle",
        host=cell.host,
        sm120=cell.sm120,
        hip=cell.hip,
        other_cuda=cell.other_cuda,
        notes=cell.notes,
    )
    matrix.EXPLICIT_STAGE_CELLS = tuple(tampered)
    try:
        with pytest.raises(ValueError, match="host recipe the policy selects"):
            matrix.validate(_entries())
    finally:
        matrix.EXPLICIT_STAGE_CELLS = original

    flipped = list(original)
    cell = flipped[index]
    flipped[index] = type(cell)(
        model_type="MACELES",
        recipe=cell.recipe,
        host="unsupported: explicit staged request fails by name",
        sm120=cell.sm120,
        hip=cell.hip,
        other_cuda=cell.other_cuda,
        notes=cell.notes,
    )
    matrix.EXPLICIT_STAGE_CELLS = tuple(flipped)
    try:
        with pytest.raises(ValueError, match="admits that cell"):
            matrix.validate(_entries())
    finally:
        matrix.EXPLICIT_STAGE_CELLS = original


def test_the_matrix_preserves_the_qualified_family_boundaries(matrix):
    generated = matrix.render_matrix()

    # Polar keeps its measured source-build/CPU/CUDA qualification.
    assert "HIP gfx1151 is runtime-qualified from source builds only" in generated
    assert "exact-zero isolated stress" in generated
    # MACELES and MACEField keep their current boundaries.
    assert "MACELES is not supported in LAMMPS" in generated
    assert "MACELES does not support fixed-workspace plans" in generated
    assert "MACEField models" in generated
    # Response properties remain qualified on the prepared factorized path.
    assert "the prepared factorized path" in generated
    # Dispersion qualifications stay outside the stage lifecycle.
    document = DOCUMENT.read_text()
    assert "| two-body DFT-D3 |" in document
    assert "| reciprocal FourierD3 |" in document
    assert "D3-ATM, D4, and MBD limitations" in document


def test_polar_user_docs_describe_native_json_evaluation_and_lammps_boundary():
    """The public guides must not preserve the pre-native Polar limitations."""

    models = (ROOT / "docs/user/models.md").read_text()
    lammps = (ROOT / "docs/user/lammps.md").read_text()
    pair_readme = (ROOT / "pair_symmetrix/README.md").read_text()
    lammps_words = " ".join(lammps.split())
    pair_readme_words = " ".join(pair_readme.split())

    assert "JSON evaluation does not require Python" in models
    assert "symmetrix/mace/polar/kk" in lammps
    assert "exactly one MPI rank" in lammps
    assert "complete system" in lammps
    assert "at most one prepared" in lammps_words
    assert "portable `pair_spline_v1`" in lammps_words
    assert "generated/direct backbone" in lammps_words
    assert "distributed" in lammps
    assert "symmetrix/mace/polar/kk" in pair_readme
    assert "exactly one MPI rank" in pair_readme
    assert "at most one prepared" in pair_readme_words
    assert "portable `pair_spline_v1`" in pair_readme_words
    assert "generated/direct backbone" in pair_readme_words
    assert "LAMMPS dispatch remains a follow-on" not in models
