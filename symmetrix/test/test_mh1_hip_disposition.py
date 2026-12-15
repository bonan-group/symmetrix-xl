"""HIP disposition of the merged MH1 radial set (R1 merge findings B1/B3).

The merge keeps the target's HIP staged arm and refuses only the factored r0
route by name; the type-segmented radial launches pass ``grid.y`` and emit a
wavefront-width shuffle mask. This host has no reachable AMD device, so the
runtime arm is a HIP-gated test in ``test_mh1_pipeline_cursor`` and the rest
of the contract is pinned here: the named refusal, both GPU launch wrappers,
and the emitted mask on a gfx target.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "libsymmetrix" / "source"
SHAPE = (8, 4, 8, 3, [7, 9])


@pytest.fixture(scope="module")
def tree_model():
    from test_mh1 import _make_generalized_mh1

    _, data = _make_generalized_mh1(SHAPE)
    return data


def _render(model, stage, target):
    from symmetrix.mh1_pipeline_stages import render_mh1_pipeline_stage

    return render_mh1_pipeline_stage(
        model,
        stage,
        variant="baseline",
        artifact_id=f"{stage}:{target}",
        target=target,
    )


def test_factored_l0_refusal_names_the_hip_arm():
    """The factored r0 route is refused by name, not silently rebuilt."""

    text = (NATIVE / "mh1_pipeline_forward.cpp").read_text()
    assert '"factored l0 requires a host or CUDA build: the HIP arm has no "' in text
    assert '"gfx-qualified factored radial stage"' in text


def test_both_hip_factored_launch_wrappers_pass_grid_y():
    """`grid.y` carries the source type on HIP as it does on CUDA."""

    text = (NATIVE / "mace_jit_operator_module.cpp").read_text()
    hip = re.findall(
        r"hipModuleLaunchKernel\(\s*reinterpret_cast<hipFunction_t>\(entry\),\s*"
        r"blocks, grid_y, 1,",
        text,
    )
    cuda = re.findall(
        r"cuLaunchKernel\(\s*reinterpret_cast<CUfunction>\(entry\),\s*"
        r"blocks, grid_y, 1,",
        text,
    )
    assert len(hip) == len(cuda) == 2


@pytest.mark.parametrize("stage", ("r0_reverse", "r1_reverse"))
def test_gfx_radial_shuffle_mask_is_wavefront_wide(tree_model, stage):
    """A gfx render widens the warp mask; the CUDA render keeps the 32-bit one."""

    gfx = _render(tree_model, stage, "gfx1151")
    cuda = _render(tree_model, stage, "sm_120")
    assert "__shfl_down_sync(0xffffffffull," in gfx
    assert "0xffffffffu," not in gfx
    assert "__shfl_down_sync(0xffffffffu," in cuda
    assert "0xffffffffull" not in cuda


def test_gfx_factored_radial_reverse_keeps_type_segmentation(tree_model):
    """The wave64 render still selects the source type from the launch grid."""

    gfx = _render(tree_model, "r0_reverse", "gfx1151")
    assert "blockIdx.y" in gfx
    assert "gridDim.y" in gfx
    assert "source_args.type_offsets[" in gfx
