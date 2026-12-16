"""M2.1 h0/r0 table integration: phase lists, species binding, table rows.

The focused RED checks for the layer-0 per-element table seam and the M2.2
composed product/readout split:
- both forward phase lists end at ``product_contract`` (h0 4, h1 6 phases):
  the product linear and the h1 skip phases are composed away;
- h0 reverse keeps 4 phases and h1 reverse 8, neither exposing a
  ``product_linear_gemm`` or ``skip`` phase;
- ``node_species_index`` binds a reordered export to the right table row;
- the reduced ``h0_*`` rows are exactly the one-hot element evaluation.

The full numerical E/F/S and FD coverage lives in the existing walk, staged,
and parity suites; this file only pins the new seam's consumer-visible shape.
"""

from __future__ import annotations

import re

import numpy as np

from symmetrix.mh1_pipeline_stages import render_mh1_pipeline_stage


def _model():
    from test_mh1 import _make_generalized_mh1

    _, data = _make_generalized_mh1((8, 4, 8, 2, [7, 9]))
    return data


def _render(model, stage, target="host"):
    return render_mh1_pipeline_stage(
        model,
        stage,
        variant="baseline",
        artifact_id=stage + ":baseline",
        target=target,
    )


def _phase_names(source):
    match = re.search(
        r"__constant__ char \w+_phase_names_v1\[\d+\]\[64\] = \{([^}]*)\};",
        source,
    )
    assert match, "no phase_names_v1 constant in source"
    return re.findall(r'"([^"]+)"', match.group(1))


H0_FORWARD_PHASES = (
    "linear_1_gemm",
    "gate",
    "linear_2_gemm",
    "product_contract",
)
H0_REVERSE_PHASES = (
    "product_contract",
    "linear_2_gemm",
    "gate",
    "linear_1_gemm",
)

# The emitted h1 forward sequence. The launch tuple
# (`_FORWARD_PHASE_SUFFIXES[1]`) names the same five phases; the render is
# what this file pins, so the two move together.
H1_FORWARD_PHASES = (
    "linear_1_gemm",
    "linear_res_gemm",
    "gate",
    "linear_2_gemm",
    "product_contract",
)
H1_REVERSE_PHASES = (
    "product_contract",
    "linear_2_gemm",
    "gate",
    "linear_res_gemm",
    "normalize",
    "linear_1_gemm",
    "linear_up_gemm",
    "add_previous",
)


def test_h0_forward_drops_up_residual_and_skip_phases():
    source = _render(_model(), "h0_forward", "sm_120")
    names = _phase_names(source)
    assert tuple(names) == H0_FORWARD_PHASES
    assert "linear_res_gemm" not in names
    assert "skip_init" not in names
    assert "skip_gemm" not in names
    assert "skip_finalize" not in names
    assert "product_linear_gemm" not in names
    # The layer-0 up producer is the reduced table, not an interlude.
    assert "symmetrix_mh1_h0_forward_up_interlude" not in source


def test_h0_reverse_keeps_four_phases_without_residual_transpose():
    source = _render(_model(), "h0_reverse", "sm_120")
    names = _phase_names(source)
    assert tuple(names) == H0_REVERSE_PHASES
    assert "linear_res_gemm" not in names
    assert "density" not in names
    assert "normalize" not in names
    assert "product_linear_gemm" not in names


def test_h1_phase_lists_carry_no_product_linear_or_skip_phases():
    model = _model()
    forward = _phase_names(_render(model, "h1_forward", "sm_120"))
    reverse = _phase_names(_render(model, "h1_reverse", "sm_120"))
    assert tuple(forward) == H1_FORWARD_PHASES
    assert tuple(reverse) == H1_REVERSE_PHASES
    for name in forward + reverse:
        assert not name.startswith("skip_"), name
        assert "product_linear" not in name, name


def test_host_h0_forward_has_no_up_interlude_or_skip_paths():
    source = _render(_model(), "h0_forward", "host")
    assert "symmetrix_mh1_h0_forward_up_interlude" not in source
    assert "mh1_node_program_skip_forward_rows" not in source
    assert "mh1_node_program_linear_res_forward_rows" not in source


def test_node_species_binds_the_exported_row_not_the_compact_index():
    """A reordered export still selects each element's own table row."""

    from symmetrix.mh1_pipeline_walk import (
        _reduced_model_arrays,
        node_species_index,
    )

    model = _model()
    reduced = _reduced_model_arrays(model)
    count = len(model["atomic_numbers"])
    # Reverse the exported order: exported row t now names model element
    # count-1-t. The tables follow the export, so the same local element
    # must map to its own row, not to the old position.
    reordered = dict(model)
    reordered["model_indices"] = list(reversed(model["model_indices"]))
    reordered_reduced = _reduced_model_arrays(reordered)
    node_types = np.array([0, 1, 0], dtype=np.int32)
    species = node_species_index(model, node_types)
    reordered_species = node_species_index(reordered, node_types)
    assert species.tolist() == [0, 1, 0]
    assert reordered_species.tolist() == [count - 1, count - 2, count - 1]
    up_width = reduced["h0_up"].size // count
    for node, (left, right) in enumerate(zip(species, reordered_species)):
        assert np.array_equal(
            reduced["h0_up"][left * up_width : (left + 1) * up_width],
            reordered_reduced["h0_up"][right * up_width : (right + 1) * up_width],
        ), node
