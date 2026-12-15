"""Citation-guide coverage for implemented methods and reference software."""

from pathlib import Path


_ROOT = Path(__file__).resolve().parents[2]


def test_publication_guide_covers_implemented_method_families():
    guide = (_ROOT / "docs/reference/publications.md").read_text()

    required_methods = (
        "10.52202/068431-0830",  # MACE
        "10.48550/arXiv.2510.25380",  # MACE-MH-1
        "10.1038/s41524-025-01577-7",  # LES
        "10.1021/acs.jctc.5c01400",  # MACELES integration
        "10.48550/arXiv.2602.19411",  # MACE-POLAR-1
        "10.1002/jcc.20495",  # DFT-D2
        "10.1063/1.3382344",  # DFT-D3
        "10.1002/jcc.21759",  # DFT-D3(BJ)
        "10.1021/acs.jpclett.6b00780",  # DFT-D3M damping
        "10.48550/arXiv.2607.15103",  # FourierD3
        "10.1038/s41467-022-30687-9",  # torch-dftd software citation
    )
    for identifier in required_methods:
        assert identifier in guide


def test_publication_guide_credits_numerical_reference_software():
    guide = (_ROOT / "docs/reference/publications.md").read_text()

    required_projects = (
        "ACEsuit/mace",
        "mdi-group/mace-field",
        "ChengUCB/les",
        "pfnet-research/torch-dftd",
        "NVIDIA/nvalchemi-toolkit-ops",
        "WillBaldwin0/graph_electrostatics",
        "lab-cosmo/sphericart",
        "libAtoms/matscipy",
    )
    for project in required_projects:
        assert project in guide

    assert "not a runtime dependency" in guide
    assert "License attribution is a separate obligation" in guide


def test_method_guides_link_to_the_central_citation_guide():
    for relative_path in (
        "docs/mace_les.md",
        "docs/user/dispersion_corrections.md",
    ):
        contents = (_ROOT / relative_path).read_text()
        assert "{doc}`/reference/publications`" in contents


def _normalized(relative_path):
    return " ".join((_ROOT / relative_path).read_text().split())


def test_execution_guides_state_the_source_keyed_runtime_lifecycle():
    execution = _normalized("docs/user/execution.md")
    jit = _normalized("docs/developer/jit_and_artifacts.md")
    architecture = _normalized("docs/streamed_edge_execution.md")
    pair = _normalized("pair_symmetrix/README.md")
    changelog = _normalized("CHANGELOG.md")

    for text in (execution, jit, architecture, pair):
        assert "four workers" in text
        assert "source-keyed" in text

    assert "Cold preparation" in execution
    assert "Warm reuse" in execution
    assert "SHA-256 of the semantic generated source" in execution
    assert "trusted release provenance" in execution
    assert "read-only" in execution
    assert "python tools/symmetrix_build.py stage-package" in execution
    assert "SYMMETRIX_JIT_HOST_TARGET" in execution
    assert "set to the same tier" in execution

    assert "per-stage" in jit
    assert "source-free" in jit
    assert "standalone" in jit

    assert "stage key" in architecture
    assert "standalone" in architecture
    assert "two compiler processes" not in architecture

    assert "Cold cache" in pair
    assert "Warm cache" in pair
    assert "SM120" in pair
    assert "HIP" in pair
    assert "whole-module" in pair

    assert "source-keyed" in changelog
    assert "four workers" in changelog


def test_execution_guides_state_the_tiled_walks_whole_graph_staging():
    """The tiled memory record names the staging the plan leaves uncounted.

    The review's Important finding: the cursor uploads its per-edge geometry
    staging at the whole-graph candidate extent and holds it for the walk,
    while the tiled estimate and the accounted peak count it at the tile, so
    the record's per-node figure is the plan's accounting rather than live
    device memory. The corrected bound -- the untiled route's candidate
    capacity at the record's cell, 32 B per candidate edge -- is stated
    beside it, and the deterministic selection is not claimed under a tile
    window, whose folds accumulate through atomics.
    """

    execution = _normalized("docs/user/execution.md")
    reference = _normalized("docs/reference/python_api.md")

    assert (
        "Those are the plan's accounting, not the walk's live device memory: "
        "the estimate and the accounted peak count the cursor's geometry "
        "staging at the tile, not at the whole-graph extent the cursor holds"
    ) in execution
    assert (
        "The cursor uploads its per-edge geometry staging — four doubles, "
        "32 B per candidate edge — at the whole-graph candidate extent and "
        "holds it for the whole walk, while the tiled estimate and the "
        "accounted peak count it at the tile's compact capacity; the untiled "
        "estimate counts it at the candidate capacity."
    ) in execution
    # The figures are the untiled route's own report at the record's cell:
    # its staging-inclusive estimate less its logical figure is 32 B per
    # candidate edge.
    assert (
        "`workspace_edges` 2,960 and `workspace_bytes` 2,273,124 against "
        "`logical_workspace_bytes` 2,178,404, and the difference 94,720 B is "
        "32 B × 2,960."
    ) in execution
    assert (
        "60 B + 2,368 B = 2,428 B per feature node, and with the 463,364 B "
        "tile constant a 32 GiB device admits 14,151,266 feature nodes"
    ) in execution
    for relative, text in (
        ("docs/user/execution.md", execution),
        ("docs/reference/python_api.md", reference),
    ):
        assert "the four density rows (dots and inverses)" in text, relative
        assert (
            "No session exercises the deterministic kernels under a tile "
            "window" in text
        ), relative
        assert "`execution_deterministic`'s selection is admitted" not in text, relative


def test_public_execution_guides_do_not_advertise_removed_stage_transport():
    removed = (
        "mh1_bundle",
        "mh1_prepare_request",
        "mh1_package_bundles",
        "mh1_compile_on_miss",
    )
    for relative_path in (
        "docs/user/execution.md",
        "docs/user/lammps.md",
        "docs/developer/execution_planner.md",
        "docs/developer/jit_and_artifacts.md",
        "docs/streamed_edge_execution.md",
        "pair_symmetrix/README.md",
    ):
        contents = (_ROOT / relative_path).read_text()
        for keyword in removed:
            assert keyword not in contents, (relative_path, keyword)
    architecture = (_ROOT / "docs/streamed_edge_execution.md").read_text()
    assert "CMake-integrated stage-prebuild" not in architecture
    assert "two compiler processes" not in architecture
