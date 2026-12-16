"""Shape-matrix coverage for the R1 float4 harmonic/gradient slot staging.

The vectorized R1 renderers (``sparse_hoist_v4``, ``upstream_full``,
``packed_edge``, and the V3 ``upstream_v03`` schedule) must derive their
slot geometry from the declared edge harmonic count E: the harmonics slot
and each gradient component plane round the live extent up to a float4
multiple, the staged D-table keeps its shape-independent 36-entry extent,
and the historical 16-edge layouts keep their recorded literals
(harmonics stride 20, four float4 groups, the ``d[35]`` zero write).

Every cell asserts the emitted slot constants, float4 group counts, zero
padding, and the absence of 16-specific text below E=16.  The default
E=16/S=4 source digests stay pinned by test_cpp_stage_render_r1.py and are
not duplicated here.

Models come from ``make_factorized_contract`` with the one-path-per-output-
shell matrix pattern (compact_r1_model.py): the R0 projected width is
(l_max+1)*C, E only parameterizes the M0 harmonic input and the R1 edge
slot layout.  The RED state of the affected sub-16 cells is the named
"sub-16 slot strides are pending" refusal.
"""

import re

import pytest

import symmetrix

EDGE_L_MAXS = (0, 1, 2, 3)  # E = 1, 4, 9, 16
CHANNELS = (32, 64, 96, 128)

AFFECTED_FORWARD = ("baseline", "packed_edge", "upstream_v03")
AFFECTED_REVERSE = (
    "baseline",
    "sparse_hoist",
    "sparse_hoist_v4",
    "upstream_full",
    "packed_edge",
    "upstream_v03",
)

_MODELS = {}


def _r1_contract(edge_l_max, source_l_max, channels):
    """A full Clebsch-Gordan-structured R1 contract for the declared shells.

    One weighted path per (output, edge, source) shell coupling; the term
    rows use the production row layout (edge m-major over source m within
    each path block) so the row-offset null resolution resolves each term.
    """

    from symmetrix.mace_execution_contract import make_factorized_contract

    output_l = []
    edge_l = []
    source_l = []
    for l3 in range(edge_l_max + 1):
        for l1 in range(edge_l_max + 1):
            for l2 in range(source_l_max + 1):
                if abs(l1 - l2) <= l3 <= l1 + l2:
                    output_l.append(l3)
                    edge_l.append(l1)
                    source_l.append(l2)
    path_count = len(output_l)
    instructions = [
        {
            "connection_mode": "uvu",
            "has_weight": True,
            "path_shape": [channels, 1],
        }
        for _ in range(path_count)
    ]
    # Output-component (lme) enumeration of the renderer's group walk:
    # component-major, then declaration-order paths within the shell.
    paths_per_l = {l: 0 for l in range(edge_l_max + 1)}
    for l_value in output_l:
        paths_per_l[l_value] += 1
    lme_base = {}
    offset = 0
    for l_value in range(edge_l_max + 1):
        lme_base[l_value] = offset
        offset += (2 * l_value + 1) * paths_per_l[l_value]
    local_index = {}
    row_offset = []
    running_rows = 0
    for index in range(path_count):
        local_index[index] = sum(
            1 for prior in range(index) if output_l[prior] == output_l[index]
        )
        row_offset.append(running_rows)
        running_rows += (2 * edge_l[index] + 1) * (2 * source_l[index] + 1)
    sparse_lme = []
    sparse_lm1 = []
    sparse_lm2 = []
    sparse_rows = []
    sparse_coefficients = []
    for index in range(path_count):
        l3, l1, l2 = output_l[index], edge_l[index], source_l[index]
        for m1 in range(-l1, l1 + 1):
            for m2 in range(-l2, l2 + 1):
                m3 = m1 + m2
                if abs(m3) > l3:
                    continue
                sparse_lme.append(
                    lme_base[l3] + (m3 + l3) * paths_per_l[l3] + local_index[index]
                )
                sparse_lm1.append(l1 * l1 + (m1 + l1))
                sparse_lm2.append(l2 * l2 + (m2 + l2))
                sparse_rows.append(
                    row_offset[index] + (m1 + l1) * (2 * l2 + 1) + (m2 + l2)
                )
                sparse_coefficients.append(0.25 + 0.01 * ((index + m1 + m2) % 7))
    return make_factorized_contract(
        channels=channels,
        radial_embedding=8,
        edge_l_max=edge_l_max,
        source_l_max=source_l_max,
        source_irreps="1x0e + 1x1o + 1x2e",
        edge_irreps="1x0e + 1x1o + 1x2e + 1x3o",
        output_irreps="1x0e + 1x1o + 1x2e + 1x3o",
        output_l=output_l,
        edge_l=edge_l,
        source_l=source_l,
        instructions=instructions,
        sparse_lme=sparse_lme,
        sparse_coefficients=sparse_coefficients,
        sparse_rows=sparse_rows,
        sparse_lm1=sparse_lm1,
        sparse_lm2=sparse_lm2,
    )


def _model(edge_l_max, source_l_max=1, channels=64):
    """Build (once) and return the synthetic R1 model for a matrix cell."""

    key = (edge_l_max, source_l_max, channels)
    if key not in _MODELS:
        from compact_r1_model import foundation_r1_test_model

        contract = _r1_contract(edge_l_max, source_l_max, channels)
        _MODELS[key] = foundation_r1_test_model(contract, atomic_numbers=(1,))
    return _MODELS[key]


def _render(kind, variant, model, target="sm_120", edge_tile=64):
    return symmetrix._render_stage_source(kind, variant, model, target, edge_tile)


def _padded(count):
    return 4 * ((count + 3) // 4)


@pytest.mark.parametrize("channels", CHANNELS)
@pytest.mark.parametrize("edge_l_max", EDGE_L_MAXS)
@pytest.mark.parametrize(
    ("kind", "variant"),
    [
        (k, v)
        for k, vs in (
            ("r1_forward", AFFECTED_FORWARD),
            ("r1_reverse", AFFECTED_REVERSE),
        )
        for v in vs
    ],
)
def test_vector_variants_render_the_full_edge_matrix(
    kind, variant, edge_l_max, channels
):
    """No vectorized variant refuses E=1/4/9 for the slot layout."""

    edge_harmonics = (edge_l_max + 1) ** 2
    source = _render(kind, variant, _model(edge_l_max, 1, channels))
    assert f"constexpr int pipeline_r1_edge_harmonics = {edge_harmonics};" in source
    assert "sub-16 slot strides are pending" not in source
    if edge_harmonics != 16:
        assert "pipeline_r1_edge_harmonics = 16" not in source
        assert "static_assert(pipeline_r1_edge_harmonics >= 1);" in source


@pytest.mark.parametrize("variant", ("sparse_hoist_v4", "upstream_full", "packed_edge"))
@pytest.mark.parametrize("edge_l_max", EDGE_L_MAXS)
def test_harmonics_slot_stride_constants(variant, edge_l_max):
    """The emitted slot strides match the declared, padded extent."""

    edge_harmonics = (edge_l_max + 1) ** 2
    source = _render("r1_reverse", variant, _model(edge_l_max))
    if variant == "sparse_hoist_v4" and edge_harmonics == 16:
        # The historical 16-edge emission strides by the unpadded extent.
        assert "pipeline_r1_harmonics_slot_stride" not in source
        return
    expected = 20 if edge_harmonics == 16 else _padded(edge_harmonics)
    assert f"constexpr int pipeline_r1_harmonics_slot_stride = {expected};" in source
    if edge_harmonics != 16:
        assert "pipeline_r1_harmonics_slot_stride % 4 == 0" in source


@pytest.mark.parametrize("variant", ("sparse_hoist_v4", "upstream_full", "packed_edge"))
@pytest.mark.parametrize("edge_l_max", EDGE_L_MAXS)
def test_float4_group_counts_match_the_declared_slots(variant, edge_l_max):
    """float4 register staging covers exactly ceil(E/4) groups per slot."""

    edge_harmonics = (edge_l_max + 1) ** 2
    groups = (edge_harmonics + 3) // 4
    source = _render("r1_reverse", variant, _model(edge_l_max))
    assert source.count("const float4 r1_sh") == groups
    if variant == "sparse_hoist_v4":
        assert source.count("const float4 r1_gx") == groups
    else:
        # The deferred variants contract the staged D-table entries
        # instead of float4 gradient registers.  At E=1 no raw-gradient
        # term targets the single shell, so the contraction is empty.
        if edge_harmonics == 1:
            assert "staged_grad_terms[slot *" not in source
        else:
            assert "staged_grad_terms[slot * pipeline_r1_grad_terms_padded + " in source
    if edge_harmonics == 16:
        assert "float sh_reg[pipeline_r1_edge_harmonics] = { " in source
    else:
        assert f"float sh_reg[{4 * groups}] = {{" in source


@pytest.mark.parametrize("edge_l_max", EDGE_L_MAXS)
def test_gradient_slot_padding_for_sub16_slots(edge_l_max):
    """sparse_hoist_v4 gradient planes pad to a float4 multiple."""

    edge_harmonics = (edge_l_max + 1) ** 2
    source = _render("r1_reverse", "sparse_hoist_v4", _model(edge_l_max))
    if edge_harmonics == 16:
        assert "slot * 3 * pipeline_r1_edge_harmonics" in source
        return
    padded = _padded(edge_harmonics)
    assert f"constexpr int pipeline_r1_gradients_slot_stride = {3 * padded};" in source
    assert "float padded[3 * pipeline_r1_gradients_slot_stride] = {};" in source
    assert "pipeline_r1_gradients_slot_stride % 4 == 0" in source
    # The slot pointer and every float4 gradient load use the padded
    # stride; the packed planes are zero-filled before the stores.
    assert "staged_gradients + slot * pipeline_r1_gradients_slot_stride" in source
    assert "staged_gradients + slot * 3" not in source


@pytest.mark.parametrize("variant", ("upstream_full", "packed_edge"))
@pytest.mark.parametrize("edge_l_max", EDGE_L_MAXS)
def test_deferred_d_table_padding(variant, edge_l_max):
    """The staged D-table keeps 36 entries and folds only live shells."""

    edge_harmonics = (edge_l_max + 1) ** 2
    source = _render("r1_reverse", variant, _model(edge_l_max))
    assert "constexpr int pipeline_r1_grad_terms_padded = 36;" in source
    if edge_harmonics == 16:
        assert "    d[35] = 0.0f;" in source
        return
    assert "float d[pipeline_r1_grad_terms_padded] = {};" in source
    assert "d[35]" not in source
    # Every folded D-table line reads a live shell: no staging read
    # touches s[mp] beyond the declared harmonic count.
    staged = re.findall(r"d\[(\d+)\] = [^;]* \* s\[(\d+)\];", source)
    if edge_harmonics == 1:
        # d/ds[0] vanishes: the raw-gradient table has no lm < 1 terms,
        # so the zero-initialized table legitimately folds nothing.
        assert staged == []
    else:
        assert staged, "the sub-16 D-table staging must still fold the table"
    assert all(int(mp) < edge_harmonics for _, mp in staged)


@pytest.mark.parametrize("edge_l_max", EDGE_L_MAXS)
def test_staging_zero_fills_the_padded_harmonics_tail(edge_l_max):
    """Sub-16 slots zero the padding the float4 slot loads read."""

    edge_harmonics = (edge_l_max + 1) ** 2
    for variant in ("sparse_hoist_v4", "upstream_full"):
        source = _render("r1_reverse", variant, _model(edge_l_max))
        if edge_harmonics == 16:
            # The historical 16-edge slots never read their padding.
            assert "harmonics_slot[lm] = 0.0f;" not in source
            continue
        assert "for (int lm = pipeline_r1_edge_harmonics;" in source
        assert "harmonics_slot[lm] = 0.0f;" in source


@pytest.mark.parametrize("edge_l_max", EDGE_L_MAXS)
def test_v03_record_layout_generalizes(edge_l_max):
    """The V3 AoS schedule stages E harmonics and the 36-entry D-table."""

    edge_harmonics = (edge_l_max + 1) ** 2
    for kind in ("r1_forward", "r1_reverse"):
        source = _render(kind, "upstream_v03", _model(edge_l_max))
        assert "struct __align__(16) PipelineR1StagedV3 {" in source
        assert "float S[pipeline_r1_edge_harmonics];" in source
        assert "constexpr int pipeline_r1_grad_terms_padded = 36;" in source
        if edge_harmonics == 16:
            assert "    d[35] = 0.0f;" in source
        else:
            assert "float d[pipeline_r1_grad_terms_padded] = {};" in source
            assert "d[35]" not in source


@pytest.mark.parametrize("source_l_max", (0, 1, 2))
@pytest.mark.parametrize(
    "variant", ("packed_edge", "sparse_hoist_v4", "upstream_full", "upstream_v03")
)
def test_source_harmonic_matrix_is_honored(source_l_max, variant):
    """Affected variants render the S=1/4/9 source staging."""

    source_harmonics = (source_l_max + 1) ** 2
    kinds = (
        ("r1_forward", "r1_reverse")
        if variant in ("packed_edge", "upstream_v03")
        else ("r1_reverse",)
    )
    for kind in kinds:
        source = _render(kind, variant, _model(3, source_l_max, 64))
        assert (
            f"constexpr int pipeline_r1_source_harmonics = {source_harmonics};"
            in source
        )
        assert f"source_{source_harmonics - 1} " in source
        assert f"source_{source_harmonics} " not in source


@pytest.mark.parametrize("edge_l_max", (0, 3))
@pytest.mark.parametrize("kind", ("r1_forward", "r1_reverse"))
def test_packed_edge_renders_at_both_tiles(kind, edge_l_max):
    """Packed-edge renders at tile 64 and 128 with the padded layout."""

    edge_harmonics = (edge_l_max + 1) ** 2
    tile64 = _render(kind, "packed_edge", _model(edge_l_max), edge_tile=64)
    tile128 = _render(kind, "packed_edge", _model(edge_l_max), edge_tile=128)
    assert "constexpr int pipeline_r1_edge_tile = 64;" in tile64
    assert "constexpr int pipeline_r1_edge_tile = 128;" in tile128
    assert tile64 != tile128
    for source in (tile64, tile128):
        expected = 20 if edge_harmonics == 16 else _padded(edge_harmonics)
        assert (
            f"constexpr int pipeline_r1_harmonics_slot_stride = {expected};" in source
        )


@pytest.mark.parametrize("edge_l_max", (0, 1, 2))
def test_baseline_and_sparse_hoist_stay_general(edge_l_max):
    """The scalar staging variants render every sub-16 shape."""

    for kind, variants in (
        ("r1_forward", ("baseline",)),
        ("r1_reverse", ("baseline", "sparse_hoist")),
    ):
        for variant in variants:
            source = _render(kind, variant, _model(edge_l_max, 1, 64))
            assert "sub-16 slot strides are pending" not in source


def test_host_eb_s9_control():
    """The host EB pair keeps its S=9 source control (E=16 body).

    The control stays render-level on this branch: the EB gh-plane source
    plumbing is owned by a separate fix and its baked source count is not
    asserted here.
    """

    model = _model(3, 2, 64)
    for kind in ("r1_forward", "r1_reverse"):
        source = _render(kind, "eb_tiled", model, target="host")
        assert "while ((l + 1) * (l + 1) <= lm2) ++l;" in source


# --- Cross-shape integration: E and S non-default together ------------
#
# The per-axis matrices above vary E at S=4 and S at E=16.  These cells
# pin the combined shapes: slot geometry derived from E and the source
# plane enumeration derived from S must both come out of one declared
# contract at every affected variant and direction.

CROSS_EDGE_L_MAXS = (0, 1, 2, 3)  # E = 1, 4, 9, 16
CROSS_SOURCE_L_MAXS = (0, 1, 2)  # S = 1, 4, 9

_CROSS_KIND_VARIANTS = [
    (kind, variant)
    for kind, variants in (
        ("r1_forward", ("baseline", "packed_edge", "upstream_v03")),
        (
            "r1_reverse",
            (
                "baseline",
                "sparse_hoist",
                "sparse_hoist_v4",
                "upstream_full",
                "packed_edge",
                "upstream_v03",
            ),
        ),
    )
    for variant in variants
]


def _source_plane_pattern(count):
    """A word-boundary matcher for one emitted source plane index."""

    return re.compile(rf"source_{count}\b")


@pytest.mark.parametrize("source_l_max", CROSS_SOURCE_L_MAXS)
@pytest.mark.parametrize("edge_l_max", CROSS_EDGE_L_MAXS)
@pytest.mark.parametrize(("kind", "variant"), _CROSS_KIND_VARIANTS)
def test_cross_shape_matrix_renders_both_counts(
    kind, variant, edge_l_max, source_l_max
):
    """Every affected variant renders every admitted (E, S) pair."""

    edge_harmonics = (edge_l_max + 1) ** 2
    source_harmonics = (source_l_max + 1) ** 2
    source = _render(kind, variant, _model(edge_l_max, source_l_max, 64))
    assert f"constexpr int pipeline_r1_edge_harmonics = {edge_harmonics};" in source
    assert f"constexpr int pipeline_r1_source_harmonics = {source_harmonics};" in source
    # The source plane enumeration stages the path-live shells: at E=1
    # only source shell 0 couples under the CG selection, so the staging
    # stops there even though the declared count reports S; at larger E
    # every declared plane is staged.
    top = (min(source_l_max, 2 * edge_l_max) + 1) ** 2 - 1
    assert _source_plane_pattern(top).search(source)
    assert not _source_plane_pattern(top + 1).search(source)
    assert "sub-16 slot strides are pending" not in source
    if edge_harmonics != 16:
        assert "pipeline_r1_edge_harmonics = 16" not in source


@pytest.mark.parametrize("source_l_max", CROSS_SOURCE_L_MAXS)
@pytest.mark.parametrize("edge_l_max", CROSS_EDGE_L_MAXS)
@pytest.mark.parametrize("variant", ("sparse_hoist_v4", "upstream_full", "packed_edge"))
def test_cross_shape_slot_strides_and_source_planes(variant, edge_l_max, source_l_max):
    """Slot strides, gradient geometry, and source planes agree together."""

    edge_harmonics = (edge_l_max + 1) ** 2
    source = _render("r1_reverse", variant, _model(edge_l_max, source_l_max, 64))
    # Harmonics slot stride follows E at every S.
    if variant == "sparse_hoist_v4" and edge_harmonics == 16:
        # The historical 16-edge emission strides by the unpadded extent.
        assert "pipeline_r1_harmonics_slot_stride" not in source
    else:
        expected = 20 if edge_harmonics == 16 else _padded(edge_harmonics)
        assert (
            f"constexpr int pipeline_r1_harmonics_slot_stride = {expected};" in source
        )
    if variant == "sparse_hoist_v4":
        if edge_harmonics == 16:
            assert "slot * 3 * pipeline_r1_edge_harmonics" in source
        else:
            padded = _padded(edge_harmonics)
            assert (
                "constexpr int pipeline_r1_gradients_slot_stride = "
                f"{3 * padded};" in source
            )
            assert "float padded[3 * pipeline_r1_gradients_slot_stride] = {};" in source
    else:
        # The deferred variants keep the shape-independent 36-entry
        # D-table extent and fold only the declared shells.
        assert "constexpr int pipeline_r1_grad_terms_padded = 36;" in source
    # Source staging stays bounded by the path-live shell set at every E.
    top = (min(source_l_max, 2 * edge_l_max) + 1) ** 2 - 1
    assert _source_plane_pattern(top).search(source)
    assert not _source_plane_pattern(top + 1).search(source)


@pytest.mark.parametrize("source_l_max", CROSS_SOURCE_L_MAXS)
@pytest.mark.parametrize("edge_l_max", CROSS_EDGE_L_MAXS)
@pytest.mark.parametrize("kind", ("r1_forward", "r1_reverse"))
def test_packed_edge_cross_shapes_at_both_tiles(kind, edge_l_max, source_l_max):
    """Packed-edge renders every cross shape at tile 64 and 128."""

    edge_harmonics = (edge_l_max + 1) ** 2
    source_harmonics = (source_l_max + 1) ** 2
    model = _model(edge_l_max, source_l_max, 64)
    tile64 = _render(kind, "packed_edge", model, edge_tile=64)
    tile128 = _render(kind, "packed_edge", model, edge_tile=128)
    assert "constexpr int pipeline_r1_edge_tile = 64;" in tile64
    assert "constexpr int pipeline_r1_edge_tile = 128;" in tile128
    assert tile64 != tile128
    expected = 20 if edge_harmonics == 16 else _padded(edge_harmonics)
    top = (min(source_l_max, 2 * edge_l_max) + 1) ** 2 - 1
    for source in (tile64, tile128):
        assert (
            f"constexpr int pipeline_r1_harmonics_slot_stride = {expected};" in source
        )
        assert (
            f"constexpr int pipeline_r1_source_harmonics = {source_harmonics};"
            in source
        )
        assert _source_plane_pattern(top).search(source)
        assert not _source_plane_pattern(top + 1).search(source)
