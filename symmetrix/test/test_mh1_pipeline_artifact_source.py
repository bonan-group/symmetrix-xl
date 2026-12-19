"""Caller-supplied MH1 stage source, rendered directly from the model.

``prepare_mh1_pipeline_stage_artifact`` renders its body and nothing else, so
a kernel edit costs a C++ rebuild. ``source_override`` hands it text instead:

- the supplied text is what compiles, and the record names it
  (``source_origin``/``source_sha256``) without disturbing the model-derived
  ``stage_fingerprint``;
- the same text the renderer produces reproduces the recorded cache key, so
  an override is verified against the production artifact rather than beside
  it;
- the production cache root refuses an override by name, because an artifact
  built from a caller's text must never be reachable from a production
  request.

The renderer is driven directly from a synthetic MH1 model; this module reads
no capture fixture.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest
from symmetrix import symmetrix as native
from symmetrix.jit import default_jit_cache_root
from symmetrix.mh1_pipeline_artifact import (
    mh1_stage_fingerprint,
    prepare_mh1_pipeline_stage_artifact,
)
from symmetrix.mh1_pipeline_stages import (
    _node_program_render_payload,
    _radial_render_payload,
    get_stage_spec,
    render_mh1_pipeline_stage,
)

STAGE = "h1_reverse"


@pytest.fixture(scope="module")
def private_cache(tmp_path_factory):
    root = tmp_path_factory.mktemp("mh1-override-cache")
    root.chmod(0o700)
    return root


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    from test_mh1 import _make_generalized_mh1
    from test_mh1_pipeline_forward import QUALIFIED_SHAPE

    _, data = _make_generalized_mh1(QUALIFIED_SHAPE)
    variant = get_stage_spec(STAGE).variants[0]
    fingerprint = mh1_stage_fingerprint(
        STAGE, variant=variant, model_data=data, target="host"
    )
    text = render_mh1_pipeline_stage(
        data,
        STAGE,
        variant=variant,
        artifact_id=f"{STAGE}:{variant}",
        stage_fingerprint=fingerprint["digest"],
        target="host",
    )
    return {
        "data": data,
        "text": text,
        "variant": variant,
        "digest": hashlib.sha256(text.encode()).hexdigest(),
    }


def _prepare(case, cache_root, *, source_override=None):
    return prepare_mh1_pipeline_stage_artifact(
        case["data"],
        STAGE,
        variant=case["variant"],
        target="host",
        precision="float32",
        cache_root=cache_root,
        source_override=source_override,
    )


def test_source_override_compiles_the_supplied_text(case, private_cache):
    text = case["text"]
    record = _prepare(case, private_cache, source_override=text)
    assert record["source_origin"] == "override"
    assert record["source_sha256"] == case["digest"]
    assert record["build_status"] in ("built", "cached")
    written = (Path(record["path"]).parent / "plugin.cpp").read_text()
    semantic = native._stage_source_semantic_source
    assert semantic(written) == semantic(text)


def test_the_renderer_path_records_the_body_it_rendered(case, private_cache):
    record = _prepare(case, private_cache)
    assert record["source_origin"] == "renderer"
    assert record["source_sha256"] == case["digest"]
    body = (Path(record["path"]).parent / "plugin.cpp").read_text()
    override = _prepare(case, private_cache, source_override=case["text"])
    assert override["source_origin"] == "override"
    assert override["cache_key"] == record["cache_key"]
    assert override["source_sha256"] == record["source_sha256"]
    assert override["stage_fingerprint"] == record["stage_fingerprint"]
    assert body


def test_source_override_marks_the_record_and_keeps_the_model_fingerprint(
    case, private_cache
):
    rendered = _prepare(case, private_cache)
    edited = _prepare(
        case,
        private_cache,
        source_override=f"// candidate\n{case['text']}",
    )
    assert edited["stage_fingerprint"] == rendered["stage_fingerprint"]
    assert edited["source_origin"] == "override"
    assert edited["source_sha256"] != rendered["source_sha256"]
    assert edited["cache_key"] != rendered["cache_key"]
    assert edited["build_status"] == "built"


def test_source_override_refuses_the_production_cache_root(case):
    production = default_jit_cache_root()
    with pytest.raises(ValueError, match="production cache root") as error:
        _prepare(case, production, source_override=case["text"])
    assert str(production) in str(error.value)


@pytest.mark.parametrize("spelling", ["symlink", "dotdot"])
def test_source_override_refuses_the_production_cache_root_spelled_around(
    case, tmp_path, monkeypatch, spelling
):
    from symmetrix import jit

    production = tmp_path / "production-root"
    production.mkdir()
    production.chmod(0o700)
    monkeypatch.setattr(jit, "default_jit_cache_root", lambda: production)
    if spelling == "symlink":
        root = tmp_path / "prod-link"
        root.symlink_to(production)
    else:
        root = production / ".." / production.name
    with pytest.raises(ValueError, match="production cache root") as error:
        _prepare(case, root, source_override=case["text"])
    assert str(production) in str(error.value)


def test_source_override_refuses_an_implicit_cache_root(case, monkeypatch):
    private = Path("/var/tmp/mh1-implicit-root")
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(private))
    with pytest.raises(ValueError, match="production cache root") as error:
        _prepare(case, None, source_override=case["text"])
    assert str(private) in str(error.value)
    assert str(default_jit_cache_root()) in str(error.value)


def test_source_override_accepts_a_private_root_named_by_the_session(
    case, private_cache, monkeypatch
):
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(private_cache))
    record = _prepare(case, private_cache, source_override=case["text"])
    assert record["source_origin"] == "override"
    assert Path(record["path"]).is_file()


def test_identical_override_text_reproduces_the_recording(case, private_cache):
    first = _prepare(case, private_cache, source_override=case["text"])
    second = _prepare(case, private_cache, source_override=case["text"])
    assert first["cache_key"] == second["cache_key"]
    assert first["so_sha256"] == second["so_sha256"]
    assert second["build_status"] == "cached"


@pytest.mark.parametrize("stage", ("h1_forward", "h1_reverse"))
def test_no_tpl_device_renderer_emits_only_simt_phase_kinds(case, stage):
    """Without the active backend BLAS, no artifact phase advertises kind 2/3."""

    if native._mh1_cublas_available():
        pytest.skip("requires a build without the active backend BLAS")
    build = native._backend_build_info()
    target = build["architecture"] if build["backend"] == "hip" else "sm_120"
    payload = _node_program_render_payload(
        case["data"], 1, with_product_tree=(stage == "h1_forward")
    )
    source = native._render_mh1_stage_source(
        stage, "baseline", payload, target, "float32"
    )
    arrays = re.findall(
        r"symmetrix_mh1_\w+_(?:phase_kind|up_interlude_kind)_v1"
        r"\[\d+\] = \{([^}]*)\};",
        source,
    )
    assert arrays
    for array in arrays:
        kinds = [value.strip() for value in array.split(",")]
        assert kinds
        assert set(kinds) <= {"0", "1"}, (stage, target, kinds)


# --------------------------------------------------------------------------
# Factored L0 forward decomposition (radial upstream-structure slice)
# --------------------------------------------------------------------------


def _radial_stage_source(data, stage):
    return render_mh1_pipeline_stage(
        data,
        stage,
        variant="baseline",
        artifact_id=f"{stage}:baseline",
        target="sm_120",
    )


# --------------------------------------------------------------------------
# Output-mask identity elision (radial upstream-structure slice)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("stage", ["r1_forward", "r1_reverse"])
def test_hip_radial_selects_the_source_base_before_adding_the_channel(case, stage):
    payload = _radial_render_payload(case["data"], 1)
    source = native._render_mh1_stage_source(
        stage, "baseline", payload, "gfx1151", "float32"
    )
    accesses = ["neighbor_features)["]
    if stage == "r1_reverse":
        accesses.append("atomicAdd(source_adjoint +")
    for access in accesses:
        lines = [line for line in source.splitlines() if access in line]
        assert lines
        for line in lines:
            assert "mh1_radial_source_base(" in line
            assert ") + channel)" in line


def test_radial_elides_an_identity_output_mask(case):
    """The qualified contract covers every output component, so no term loads
    the all-ones `conv_tp.output_mask` (the whole-module spline path elides
    the identical factor)."""

    for stage in ("r1_forward", "r1_reverse"):
        source = _radial_stage_source(case["data"], stage)
        marker = f"// MH1 {stage} stage body"
        assert marker in source
        head = source[: source.index(marker)]
        body = source[source.index(marker) :]
        # The ABI/access contract keeps the pointer; the body drops the load.
        assert "const void* output_mask;" in head
        assert "output_mask" not in body


def test_radial_applies_a_non_identity_output_mask(case):
    """An incomplete path coverage keeps the mask factor."""

    payload = _radial_render_payload(case["data"], 1)
    # Keep every path and output block (the l-major slots still cover the
    # output); drop the c == 0 terms so the component-0 slot of every
    # multi-component block is unproduced. A path whose terms are all c == 0
    # keeps them: the renderer rejects a path that projects to no rows.
    for path in payload["interaction"]["paths"]:
        terms = path["sparse_wigner"]["terms"]
        if any(int(term["c"]) != 0 for term in terms):
            path["sparse_wigner"]["terms"] = [
                term for term in terms if int(term["c"]) != 0
            ]
    source = native._render_mh1_stage_source(
        "r1_forward", "baseline", payload, "host", "float32"
    )
    assert "args->output_mask" in source


def test_factored_r0_forward_emits_the_warp_per_node_decomposition(case):
    """The production r0 forward is upstream's warp-per-node type split."""

    source = _radial_stage_source(case["data"], "r0_forward")
    assert "void mh1_factored_r0_forward_receiver(" in source
    body = source.split("void mh1_factored_r0_forward_receiver(", 1)[1]
    body = body.split("} // namespace", 1)[0]
    edge_harmonics = int(
        _radial_render_payload(case["data"], 0)["interaction"]["dimensions"]["input_2"]
    )

    # The factored export stays the 256-thread production entry.
    assert "__launch_bounds__(mh1_factored_r0_forward_threads)" in source
    assert "constexpr std::int32_t mh1_factored_r0_forward_threads = 256;" in source
    assert "mh1_factored_r0_forward_threads / 32;" in source
    assert "constexpr std::int32_t mh1_factored_r0_forward_stage_edges = 32;" in source

    # Warp per node: warp-uniform node, lane-owned basis columns.
    assert (
        "const std::int32_t lane = static_cast<std::int32_t>(threadIdx.x) & 31;"
        in source
    )
    assert (
        "const std::int32_t warp = static_cast<std::int32_t>(threadIdx.x) >> 5;"
        in source
    )
    assert "nodes_per_block" in source
    assert "const std::int32_t column = lane + 32 * c;" in body
    assert (
        "for (std::int32_t c = 0; c < mh1_factored_r0_forward_basis_blocks; ++c)"
        in body
    )
    assert (
        "Scalar acc[mh1_factored_r0_forward_basis_blocks]"
        f"[{edge_harmonics}];" in body
    )

    # 32-edge warp staging with __syncwarp only.
    assert (
        "stage[mh1_factored_r0_forward_warps][mh1_factored_r0_forward_stage_edges]"
        in body
    )
    assert "__syncwarp();" in body
    assert "__syncthreads();" not in body

    # grid.y over the Task 1a source-type segmentation.
    assert "args->type_offsets[" in body
    assert "args->type_edges[" in body
    assert "blockIdx.y" in body

    # The logical Phi0 store index and density semantics are unchanged.
    assert "+ (static_cast<std::size_t>(receiver) * 1 + 0) * k0" in body
    assert "+ column] = acc[" in body
    assert (
        "atomicAdd(static_cast<Scalar*>(args->node_density) + receiver, density_type);"
        in body
    )
    assert "args->radial.functions) - 1" in body


def test_r1_radial_sources_do_not_carry_the_factor_r0_forward_body(case):
    """Task 1 touches only r0_forward; r1 forward/reverse bytes stay put."""

    for stage in ("r1_forward", "r1_reverse"):
        source = _radial_stage_source(case["data"], stage)
        assert "mh1_factored_r0_forward_receiver" not in source
        assert "mh1_factored_r0_forward_basis_blocks" not in source


def test_factored_r0_reverse_emits_the_two_group_decomposition(case):
    """The production r0 reverse is upstream's type-keyed two-group shape."""

    source = _radial_stage_source(case["data"], "r0_reverse")
    body = source.split("void symmetrix_mh1_r0_reverse(", 1)[1]
    # Task 7d appends the receiver-sliced device twin after the factored
    # entry; the factored body ends where that appended twin begins.
    body = body.split("void symmetrix_mh1_r0_reverse_tile(", 1)[0]

    # Two groups over the runtime basis width, one 32-edge staged tile.
    assert "__launch_bounds__(mh1_factored_r0_reverse_threads)" in source
    assert "constexpr std::int32_t mh1_factored_r0_reverse_threads = 256;" in source
    assert "constexpr std::int32_t mh1_factored_r0_reverse_stage_edges = 32;" in source
    assert "const std::int32_t group_threads =\n        32 * ((nb + 31) / 32);" in body
    assert "const std::int32_t group = thread / group_threads;" in body
    assert "const std::int32_t f = thread - group * group_threads;" in body
    assert "for (std::int32_t slot = group; slot < count; slot += 2)" in body

    # The block's grid.y is the Task 1a source-type range; the staged edge
    # stream is the type-sorted compact stream, not a per-edge filter scan.
    assert "blockIdx.y" in body
    assert "source_args.type_offsets[" in body
    assert "source_args.type_edges[" in body
    assert "source_args.receiver_offsets[" not in body

    # The per-channel adjoint is loaded once per (receiver, type, f), before
    # the edge tile loop, and one column owns one basis function.
    assert "const std::int32_t column = source_type * nb + f;" in body
    assert body.index("mh1_factored_r0_reverse_adjoints(") < body.index(
        "for (std::int64_t slot_begin"
    )

    # Warp-group reduction into shared memory followed by one non-atomic write
    # per edge (avoids 3-warp contended FP64 atomicAdd on directed_forces).
    assert "__shfl_down_sync(0xffffffffu, force_x, offset, 32)" in body
    assert "fp_tile[" in body
    assert "edge_args.directed_forces" in body

    # The type range is an exact partition, so no per-edge guard mixes the
    # mapped active-type index with the vocabulary bucket.
    assert "source_args.neigh_types[state.edge]" not in body

    # The edge-local density term is added exactly once by f == 0.
    assert "mh1_factored_r0_reverse_column(" in body
    assert "mh1_factored_r0_reverse_density(" in body
    assert "if (f == 0)" in body

    # Staging barriers plus the shared-memory force-partial fold barrier.
    assert body.count("__syncthreads();") == 3

    # The unfactored production reverse and r1_reverse stay untouched.
    unfactored = source.split("void symmetrix_mh1_r0_reverse_unfactored(", 1)[1]
    unfactored = unfactored.split("void symmetrix_mh1_r0_reverse(", 1)[0]
    assert "mh1_factored_r0_reverse_add_force" not in unfactored
    assert "source_args.type_offsets[" not in unfactored
    assert "mh1_factored_r0_reverse_group_threads" not in unfactored
    r1 = _radial_stage_source(case["data"], "r1_reverse")
    assert "mh1_factored_r0_reverse_" not in r1


# --------------------------------------------------------------------------
# Native tree forward product phase (tree-contract Task 2)
# --------------------------------------------------------------------------

# The upstream tree plan is defined for inputs l = 0..3 and outputs l = 0,1 /
# l = 0, so the tree fixture needs l_max = 3 (the production MH-1 shape).
TREE_SHAPE = (8, 4, 8, 3, [7, 9])


@pytest.fixture(scope="module")
def tree_case():
    from test_mh1 import _make_generalized_mh1

    _, data = _make_generalized_mh1(TREE_SHAPE)
    return data


def test_forward_product_phase_emits_the_native_tree(tree_case):
    """The product phase is upstream's register tree, one thread per channel."""

    source = render_mh1_pipeline_stage(
        tree_case,
        "h1_forward",
        variant="baseline",
        artifact_id="h1_forward:baseline",
        target="sm_120",
    )
    assert "mh1_node_program_product_contract_forward" in source
    marker = source.index("mh1_node_program_product_contract_forward(")
    body = source[marker:]
    body = body[: body.index('\nextern "C"')] if '\nextern "C"' in body else body

    # One thread per channel, no block loop or barrier.
    assert (
        "const std::int32_t channel = static_cast<std::int32_t>(threadIdx.x);" in body
    )
    assert "__syncthreads();" not in body
    assert "for (std::int32_t channel" not in body

    # Compile-time tree plan and the runtime weights layout.
    assert "Scalar values[" in body
    assert "values[16] = SYMMETRIX_MH1_TREE_ADD(values[16], " in body
    # Device arithmetic is pinned to round-to-nearest multiply/add so it is
    # bitwise to the sequential raw-tree reference instead of FMA-contracted.
    assert "#define SYMMETRIX_MH1_TREE_MUL(a, b) __fmul_rn((a), (b))" in body
    assert "#define SYMMETRIX_MH1_TREE_ADD(a, b) __fadd_rn((a), (b))" in body
    assert "product_weights[(static_cast<long long>(species) * " in body
    assert "+ channel]" in body
    assert "const Scalar* product_weights" in body
    assert "static_cast<const Scalar*>(args->product_weights)" in source
    assert "static_cast<const std::int32_t*>(args->node_species)[node]" in source

    # The folded table and the dead destination zero-init are gone.
    assert "coefficients[" not in body
    assert "scalar_zero_block(" not in body
    assert "product_contract_forward_block_body" not in source

    # The product phase launches 512 threads through the per-phase metadata.
    names = re.search(
        r"symmetrix_mh1_h1_forward_phase_names_v1\[\d+\]\[64\] = \{(.*?)\};",
        source,
        re.S,
    )
    threads = re.search(
        r"symmetrix_mh1_h1_forward_phase_threads_v1\[\d+\] = \{(.*?)\};",
        source,
        re.S,
    )
    assert names and threads
    phases = re.findall(r'"(.*?)"', names.group(1))
    widths = [int(value) for value in threads.group(1).split(",")]
    from symmetrix.mace_nonlinear_execution_contract import (
        make_execution_mh1_v4_contract,
    )
    from symmetrix.mh1_pipeline_topology import mh1_packet_extents

    channels = int(
        mh1_packet_extents(make_execution_mh1_v4_contract(tree_case))["layer_0"][
            "channels"
        ]
    )
    # One thread per product channel. The production v2 model is 512; this
    # reduced fixture uses 8, and the lockstep pins the launched 512 value.
    assert widths[phases.index("product_contract")] == channels


def test_reverse_product_phase_follows_the_upstream_adjoint_order(tree_case):
    """The emitted `tree_adjoint` statements are in the upstream order.

    Basis weight accumulation first, then the products in strictly descending
    index order (`T::b[num_b - 1 - e]`), then the input adjoint writes in
    ascending component order.
    """

    source = render_mh1_pipeline_stage(
        tree_case,
        "h1_reverse",
        variant="baseline",
        artifact_id="h1_reverse:adjoint-order",
        target="sm_120",
    )
    marker = source.index("void mh1_node_program_product_reverse_contract(")
    body = source[marker:]
    body = body[: body.index("\n}\n")]

    weight_pass = body.index("gv[")
    product_indices = [
        int(value) for value in re.findall(r"const Scalar s_(\d+)", body)
    ]
    assert product_indices
    assert product_indices == sorted(product_indices, reverse=True)
    assert product_indices == list(range(len(product_indices)))[::-1]
    assert weight_pass < body.index(f"const Scalar s_{product_indices[0]}")

    written = [
        int(value) for value in re.findall(r"input_adjoint\[[^\n]*= gv\[(\d+)\];", body)
    ]
    assert written == list(range(len(written)))


def test_tree_forward_emits_the_upstream_adjoint_in_the_reverse(tree_case):
    """The reverse product phase rebuilds the tree and runs `tree_adjoint`."""

    source = render_mh1_pipeline_stage(
        tree_case,
        "h1_reverse",
        variant="baseline",
        artifact_id="h1_reverse:baseline",
        target="sm_120",
    )
    body = source[source.index("// MH1 h1_reverse stage body") :]
    assert "product_weights[(static_cast<long long>(species) * " in body
    assert "const std::int32_t species =" in body
    # The reconstructed forward value tree and the reverse accumulator.
    assert "Scalar values[" in body
    assert "Scalar gv[" in body
    assert "const Scalar s_" in body
    # Weight pass before the reversed product walk.
    assert body.index("gv[") < body.index("const Scalar s_")
    # The folded coefficient table is gone from the reverse.
    assert "coefficients[" not in body
    # The product phase keeps the 512-thread (channel-width) launch.
    names = re.search(
        r"symmetrix_mh1_h1_reverse_phase_names_v1\[\d+\]\[64\] = \{(.*?)\};",
        source,
        re.S,
    )
    threads = re.search(
        r"symmetrix_mh1_h1_reverse_phase_threads_v1\[\d+\] = \{(.*?)\};",
        source,
        re.S,
    )
    assert names and threads
    phases = re.findall(r'"(.*?)"', names.group(1))
    widths = [int(value) for value in threads.group(1).split(",")]
    from symmetrix.mace_nonlinear_execution_contract import (
        make_execution_mh1_v4_contract,
    )
    from symmetrix.mh1_pipeline_topology import mh1_packet_extents

    channels = int(
        mh1_packet_extents(make_execution_mh1_v4_contract(tree_case))["layer_0"][
            "channels"
        ]
    )
    assert widths[phases.index("product_contract")] == channels


@pytest.fixture(scope="module")
def seam_cache(tmp_path_factory):
    """One private cache the family resolver and the seam share."""

    root = tmp_path_factory.mktemp("staged-seam-cache")
    root.chmod(0o700)
    return root


@pytest.fixture(scope="module")
def foundation_case():
    """The two-layer foundation model and its host stage-variant map."""

    from foundation_stage_test_utils import _pipeline_capture_model
    from symmetrix.foundation_pipeline_source import load_foundation_stage_registry

    registry = load_foundation_stage_registry(None)
    return _pipeline_capture_model(), dict(registry.HOST_STAGE_VARIANTS)


def _family_call(declaration, model_data, foundation_variants, cache_root):
    """The family resolver bound to one family's own required keyword set."""

    from symmetrix import family_registry

    resolve = family_registry.resolve_symbol(declaration.resolve_stage_set)
    if declaration.cursor_family == "foundation":
        registry = family_registry.resolve_symbol(declaration.stage_specs)(None)
        return lambda compile_policy: resolve(
            None,
            model_data,
            variants=dict(foundation_variants),
            cache_root=cache_root,
            registry=registry,
            target="host",
            precision="float32",
            compile_policy=compile_policy,
        )
    return lambda compile_policy: resolve(
        model_data,
        evaluator=None,
        target="host",
        compile_policy=compile_policy,
        cache_root=cache_root,
        precision="float32",
    )


@pytest.mark.parametrize("family", ["mace", "mace_nonlinear"])
def test_the_seam_returns_what_the_family_function_returns(family, request, seam_cache):
    """The shared stage-set entry reproduces the family resolver's selection.

    The family functions stay as the seam's implementation, so the two are
    compared in one process: a warm call populates the shared private cache,
    then the family resolver and the seam resolve the same request from it and
    their complete selections must be equal.
    """

    from symmetrix import family_registry
    from symmetrix import pipeline_artifacts

    if family == "mace":
        model_data, foundation_variants = request.getfixturevalue("foundation_case")
        key = "MACE"
        stage_variants = dict(foundation_variants)
    else:
        model_data = request.getfixturevalue("case")["data"]
        foundation_variants = None
        key = "MACE_Nonlinear"
        stage_variants = None
    entry = family_registry.declared_registry().by_key(key)
    declaration = family_registry.staged_of(entry)
    call = _family_call(declaration, model_data, foundation_variants, seam_cache)
    warm = call("prepare-on-miss")
    assert warm["status"] == "ready", warm.get("reason")
    expected = call("package-only")
    assert expected["status"] == "ready", expected.get("reason")
    produced = pipeline_artifacts.resolve_staged_stage_set(
        entry,
        model_data,
        evaluator=None,
        target="host",
        precision="float32",
        stage_variants=stage_variants,
        compile_policy="package-only",
        cache_root=seam_cache,
    )
    assert produced == expected
