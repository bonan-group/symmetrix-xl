"""MH-1 batched-GEMM sub-threshold dispatch (the upstream v0.3.x port).

`Mh1CublasPhaseExecutor`'s HIP arm runs a call's kind-2/3 descriptors as one
custom batched kernel per <= 32 descriptors when the tile count is at or
below a threshold, and as the unchanged per-descriptor rocBLAS loop above it.
Three surfaces are pinned here:

- the dispatch plan is pure host arithmetic (tile count with M/N tails, the
  upstream n64 threshold rule, chunk count, geometry vectorizability), so it
  is tested on every backend through the plan binding;
- the threshold override ``SYMMETRIX_MH1_GEMM_TILE_THRESHOLD`` is read once
  per executor construction: a valid integer freezes, an invalid spelling
  refuses by name, and the ambient value survives a forced construction;
- on HIP the probe drives the batched kernel arm and the rocBLAS arm of the
  same executor contract on identical inputs — small-matrix cases with
  arbitrary M/N/K tails, ``accumulate``, ``path_weight``, multi-descriptor
  waves, > 32-descriptor chunking, and both B layouts — and the two arms
  agree only to a reassociation tolerance, never bit for bit (the same
  policy as the kind-2/3-vs-SIMT parity).
"""

from __future__ import annotations

import numpy as np
import pytest

from symmetrix import _load_backend

# FP32 descriptor body: 14 int32 fields and the path weight (the artifact's
# Mh1GemmDesc, shared by the executor and the device walk).
DESCRIPTOR_DTYPE = np.dtype([("fields", "<i4", (14,)), ("path_weight", "<f4")])
FIELDS = (
    "a_prefix",
    "a_width",
    "a_within",
    "c_prefix",
    "c_width",
    "c_within",
    "rows_per_node",
    "k",
    "n",
    "b_off",
    "accumulate",
    "bias_off",
    "finalize",
    "add_skip",
)

# The kernel computes path_weight * (sum A*B) in a different reduction order
# than rocBLAS's MT32x32x8 tiles, so parity is a reassociation tolerance.
KERNEL_RTOL = 2.0e-4
KERNEL_ATOL = 2.0e-4


def _native():
    import symmetrix

    return _load_backend(symmetrix.__version__)


def _require_hip():
    symmetrix = _native()
    if str(symmetrix._backend_build_info()["backend"]) != "hip":
        pytest.skip("the batched-GEMM kernel needs a HIP build")
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    return symmetrix


def _descriptor(**values):
    row = np.zeros(1, dtype=DESCRIPTOR_DTYPE)
    defaults = {
        "a_prefix": 0,
        "a_width": 16,
        "a_within": 0,
        "c_prefix": 0,
        "c_width": 32,
        "c_within": 0,
        "rows_per_node": 3,
        "k": 16,
        "n": 32,
        "b_off": 0,
        "accumulate": 0,
        "bias_off": -1,
        "finalize": 0,
        "add_skip": 0,
    }
    path_weight = values.pop("path_weight", 0.5)
    defaults.update(values)
    row["fields"][0] = [defaults[name] for name in FIELDS]
    row["path_weight"][0] = path_weight
    return row


def _wave(*descriptors):
    return np.concatenate(descriptors).tobytes()


def _reference_gemm(fields, path_weight, a, b, c, nodes, bias=None, b_rows=0):
    """Row-major C += path_weight * A[rows, k] x B (+ bias when finalized).

    `b_rows` is the row count of the stored B table: k rows for the weight
    panels (the normal entry) and n rows for the shared Q table (the
    transpose entry), whose column k of row n supplies B^T[k, n].
    """
    rows = nodes * fields["rows_per_node"]
    a_base = nodes * fields["a_prefix"] + fields["a_within"]
    c_base = nodes * fields["c_prefix"] + fields["c_within"]
    k, n = fields["k"], fields["n"]
    out = c.copy()
    if b_rows == 0:
        panel = b[fields["b_off"] : fields["b_off"] + k * n].reshape(k, n)
    else:
        panel = b[fields["b_off"] : fields["b_off"] + n * k].reshape(n, k).T.copy()
    panel = panel.astype(np.float64)
    for row in range(rows):
        a_row = a[
            a_base + row * fields["a_width"] : a_base + row * fields["a_width"] + k
        ].astype(np.float64)
        value = float(path_weight) * (a_row @ panel)
        target = slice(
            c_base + row * fields["c_width"],
            c_base + row * fields["c_width"] + n,
        )
        if fields["accumulate"]:
            value = value + out[target]
        if fields["finalize"]:
            value = value + bias[fields["bias_off"] + fields["c_within"] :][:n]
        out[target] = value
    return out


def _probe_case(rng, descriptors, nodes):
    """Host buffers sized for a descriptor wave: A and C slabs with prefix
    padding and the B table (k*n elements in either layout)."""
    a_slab = 0
    c_slab = 0
    b_table = 0
    rows = np.atleast_1d(np.asarray(descriptors))
    for values in rows["fields"]:
        fields = dict(zip(FIELDS, values.tolist(), strict=True))
        a_slab = max(
            a_slab,
            nodes * fields["a_prefix"]
            + nodes * fields["rows_per_node"] * fields["a_width"]
            + fields["a_within"],
        )
        c_slab = max(
            c_slab,
            nodes * fields["c_prefix"]
            + nodes * fields["rows_per_node"] * fields["c_width"]
            + fields["c_within"],
        )
        b_table = max(b_table, fields["b_off"] + fields["k"] * fields["n"])
    a = rng.standard_normal(max(a_slab, 1)).astype(np.float32)
    b = rng.standard_normal(max(b_table, 1)).astype(np.float32)
    c = rng.standard_normal(max(c_slab, 1)).astype(np.float32)
    return a, b, c


# --------------------------------------------------------------------------
# Dispatch plan: pure host arithmetic, every backend.
# --------------------------------------------------------------------------


def test_plan_counts_tiles_with_m_and_n_tails():
    symmetrix = _native()
    # 3 descriptors, nodes=5: rows 15/10/5 with n 20/12/1.
    wave = _wave(
        _descriptor(rows_per_node=3, k=16, n=20, a_width=16, c_width=32),
        _descriptor(rows_per_node=2, k=8, n=12, a_width=16, c_width=32),
        _descriptor(rows_per_node=1, k=4, n=1, a_width=16, c_width=32),
    )
    plan = symmetrix._mh1_batched_gemm_plan(wave, 5, 40)
    # ceil(15/64)*ceil(20/32) + ceil(10/64)*ceil(12/32) + ceil(5/64)*1
    assert plan["tiles"] == 1 * 1 + 1 * 1 + 1
    assert plan["kernel_launches"] == 1
    # n = 20 and 1 are not multiples of 64, so the unaligned multiplier.
    assert plan["all_n64"] is False
    assert plan["threshold"] == 2048 * 40


def test_plan_uses_the_aligned_threshold_rule_and_chunks():
    symmetrix = _native()
    wave = _wave(*[_descriptor(rows_per_node=1, k=16, n=64, c_width=64)] * 33)
    plan = symmetrix._mh1_batched_gemm_plan(wave, 2, 10)
    assert plan["all_n64"] is True
    assert plan["threshold"] == 1024 * 10
    # 33 descriptors chunk into two kernel launches of at most 32.
    assert plan["kernel_launches"] == 2


@pytest.mark.parametrize(
    ("k", "n", "widths", "vectorizable"),
    [
        (16, 32, (16, 32), True),  # the production geometry
        (512, 128, (512, 128), True),
        (8, 24, (8, 24), False),  # k % 16
        (16, 31, (16, 32), False),  # n % 32
        (16, 32, (17, 32), False),  # a_width % 4
        (16, 32, (16, 33), False),  # c_width % 4
        (15, 32, (16, 32), False),  # k % 16
    ],
)
def test_plan_reports_geometry_vectorizability(k, n, widths, vectorizable):
    symmetrix = _native()
    wave = _descriptor(
        rows_per_node=1, k=k, n=n, a_width=widths[0], c_width=widths[1]
    ).tobytes()
    plan = symmetrix._mh1_batched_gemm_plan(wave, 3, 40)
    assert bool(plan["vectorizable"]) is vectorizable


def test_threshold_override_parses_and_refuses(monkeypatch):
    symmetrix = _native()
    monkeypatch.delenv("SYMMETRIX_MH1_GEMM_TILE_THRESHOLD", raising=False)
    assert symmetrix._mh1_batched_gemm_threshold_override() is None
    monkeypatch.setenv("SYMMETRIX_MH1_GEMM_TILE_THRESHOLD", "0")
    assert symmetrix._mh1_batched_gemm_threshold_override() == 0
    monkeypatch.setenv("SYMMETRIX_MH1_GEMM_TILE_THRESHOLD", "17000")
    assert symmetrix._mh1_batched_gemm_threshold_override() == 17000
    for bad in ("-1", "1.5", "many", " 8", "8 ", "+8", "0x10"):
        monkeypatch.setenv("SYMMETRIX_MH1_GEMM_TILE_THRESHOLD", bad)
        with pytest.raises(ValueError, match="SYMMETRIX_MH1_GEMM_TILE_THRESHOLD"):
            symmetrix._mh1_batched_gemm_threshold_override()
    monkeypatch.setenv("SYMMETRIX_MH1_GEMM_TILE_THRESHOLD", "9" * 30)
    with pytest.raises(ValueError, match="overflows"):
        symmetrix._mh1_batched_gemm_threshold_override()


def test_executor_construction_refuses_an_invalid_threshold(monkeypatch):
    symmetrix = _require_hip()
    monkeypatch.setenv("SYMMETRIX_MH1_GEMM_TILE_THRESHOLD", "twelve")
    with pytest.raises(ValueError, match="SYMMETRIX_MH1_GEMM_TILE_THRESHOLD"):
        symmetrix._Mh1CublasPhaseExecutor()


def test_last_dispatch_is_zeroed_before_any_run():
    symmetrix = _native()
    executor = symmetrix._Mh1CublasPhaseExecutor()
    dispatch = executor.last_dispatch()
    assert dispatch["kernel_arm"] is False
    assert dispatch["kernel_launches"] == 0
    assert dispatch["tiles"] == 0


# --------------------------------------------------------------------------
# HIP: the batched kernel versus the rocBLAS arm.
# --------------------------------------------------------------------------


def _run_probe(descriptors, nodes, a, b, c, threshold=None, transpose=False):
    symmetrix = _require_hip()
    return symmetrix._mh1_batched_gemm_probe(
        descriptors,
        2,
        "probe_phase",
        a,
        c,
        b,
        nodes,
        threshold=threshold,
        transpose=transpose,
    )


HUGE = 1 << 40


@pytest.mark.parametrize(
    ("nodes", "fields", "path_weight"),
    [
        (37, {"rows_per_node": 3, "k": 16, "n": 32}, 0.75),
        (
            5,
            {"rows_per_node": 1, "k": 512, "n": 512, "a_width": 512, "c_width": 512},
            1.0,
        ),
        # M, N, and K tails: the scalar entry's predicated path.
        (7, {"rows_per_node": 1, "k": 7, "n": 9, "a_width": 7, "c_width": 9}, -0.5),
        (11, {"rows_per_node": 5, "k": 5, "n": 3, "a_width": 5, "c_width": 3}, 2.0),
        (1, {"rows_per_node": 1, "k": 1, "n": 1, "a_width": 1, "c_width": 1}, 1.0),
        # 65 rows: one full 64-row tile plus the M tail.
        (13, {"rows_per_node": 5, "k": 16, "n": 64, "c_width": 64}, 0.5),
        # 33 columns: one full 32-column tile plus the N tail.
        (9, {"rows_per_node": 1, "k": 16, "n": 33, "c_width": 33}, 0.5),
    ],
)
def test_kernel_matches_rocblas_on_single_descriptors(nodes, fields, path_weight):
    rng = np.random.default_rng(20261202)
    descriptor = _descriptor(path_weight=path_weight, **fields)
    a, b, c = _probe_case(rng, [descriptor[0]], nodes)
    result = _run_probe(descriptor.tobytes(), nodes, a, b, c, threshold=HUGE)
    expected = _reference_gemm(
        dict(zip(FIELDS, descriptor["fields"][0].tolist(), strict=True)),
        descriptor["path_weight"][0],
        a,
        b,
        c,
        nodes,
    )
    assert result["dispatch"]["kernel_arm"] is True
    assert result["dispatch"]["kernel_launches"] == 1
    assert result["blas_dispatch"]["kernel_arm"] is False
    np.testing.assert_allclose(
        result["kernel"], expected, rtol=KERNEL_RTOL, atol=KERNEL_ATOL
    )
    np.testing.assert_allclose(
        result["blas"], expected, rtol=KERNEL_RTOL, atol=KERNEL_ATOL
    )


def test_kernel_matches_rocblas_with_accumulate_and_offset_slabs():
    rng = np.random.default_rng(20261203)
    nodes = 9
    descriptor = _descriptor(
        a_prefix=2,
        a_width=20,
        a_within=4,
        c_prefix=1,
        c_width=28,
        c_within=8,
        rows_per_node=3,
        k=16,
        n=20,
        b_off=5,
        accumulate=1,
        path_weight=0.75,
    )
    a, b, c = _probe_case(rng, [descriptor[0]], nodes)
    result = _run_probe(descriptor.tobytes(), nodes, a, b, c, threshold=HUGE)
    fields = dict(zip(FIELDS, descriptor["fields"][0].tolist(), strict=True))
    expected = _reference_gemm(fields, descriptor["path_weight"][0], a, b, c, nodes)
    assert result["dispatch"]["kernel_arm"] is True
    np.testing.assert_allclose(
        result["kernel"], expected, rtol=KERNEL_RTOL, atol=KERNEL_ATOL
    )
    np.testing.assert_allclose(
        result["blas"], expected, rtol=KERNEL_RTOL, atol=KERNEL_ATOL
    )


def test_kernel_matches_rocblas_across_a_multi_descriptor_wave():
    rng = np.random.default_rng(20261204)
    nodes = 6
    # Real waves carry disjoint per-level regions: level prefixes are the
    # cumulative rows*stride of the earlier levels, so concurrent kernel
    # execution cannot race (the dispatch refuses anything else).
    wave = np.concatenate(
        [
            _descriptor(
                rows_per_node=1,
                k=16,
                n=32,
                a_prefix=0,
                a_width=16,
                c_prefix=0,
                c_width=32,
                b_off=0,
            ),
            _descriptor(
                rows_per_node=3,
                k=16,
                n=32,
                a_prefix=16,
                a_width=16,
                c_prefix=32,
                c_width=32,
                b_off=64,
                accumulate=1,
                path_weight=-1.5,
            ),
            _descriptor(
                rows_per_node=5,
                k=7,
                n=9,
                a_prefix=64,
                a_width=7,
                c_prefix=128,
                c_width=9,
                b_off=160,
                path_weight=0.25,
            ),
        ]
    )
    a, b, c = _probe_case(rng, list(wave), nodes)
    expected = c.copy()
    for values, weight in zip(wave["fields"], wave["path_weight"], strict=True):
        fields = dict(zip(FIELDS, values.tolist(), strict=True))
        expected = _reference_gemm(fields, weight, a, b, expected, nodes)
    result = _run_probe(wave.tobytes(), nodes, a, b, c, threshold=HUGE)
    assert result["dispatch"]["kernel_launches"] == 1
    np.testing.assert_allclose(
        result["kernel"], expected, rtol=KERNEL_RTOL, atol=KERNEL_ATOL
    )
    np.testing.assert_allclose(
        result["blas"], expected, rtol=KERNEL_RTOL, atol=KERNEL_ATOL
    )


def test_kernel_chunks_more_than_thirty_two_descriptors():
    rng = np.random.default_rng(20261205)
    nodes = 3
    descriptors = [
        _descriptor(
            rows_per_node=1,
            k=16,
            n=32,
            a_prefix=16 * index,
            a_width=16,
            c_prefix=32 * index,
            c_width=32,
            b_off=64 * index,
            path_weight=0.5 + 0.01 * index,
        )
        for index in range(70)
    ]
    wave = np.concatenate(descriptors)
    a, b, c = _probe_case(rng, list(wave), nodes)
    expected = c.copy()
    for values, weight in zip(wave["fields"], wave["path_weight"], strict=True):
        fields = dict(zip(FIELDS, values.tolist(), strict=True))
        expected = _reference_gemm(fields, weight, a, b, expected, nodes)
    result = _run_probe(wave.tobytes(), nodes, a, b, c, threshold=HUGE)
    # ceil(70/32) = 3 kernel launches; the rocBLAS arm runs 70 calls.
    assert result["dispatch"]["kernel_launches"] == 3
    np.testing.assert_allclose(
        result["kernel"], expected, rtol=KERNEL_RTOL, atol=KERNEL_ATOL
    )
    np.testing.assert_allclose(
        result["blas"], expected, rtol=KERNEL_RTOL, atol=KERNEL_ATOL
    )


def test_kernel_arm_refuses_overlapping_descriptor_regions():
    """Sequential rocBLAS tolerated overlapping C slabs; the concurrent
    batched kernel must refuse them by name instead of racing."""
    rng = np.random.default_rng(20261209)
    nodes = 4
    wave = np.concatenate(
        [
            _descriptor(rows_per_node=1, k=16, n=32, c_width=32),
            # Same C slab, overlapping rows: a forged wave symptom.
            _descriptor(rows_per_node=3, k=16, n=32, c_prefix=1, c_width=32, b_off=64),
        ]
    )
    a, b, c = _probe_case(rng, list(wave), nodes)
    with pytest.raises(ValueError, match="overlap the same slab"):
        _run_probe(wave.tobytes(), nodes, a, b, c, threshold=HUGE)


def test_transpose_entry_matches_rocblas_on_the_shared_q_layout():
    rng = np.random.default_rng(20261206)
    nodes = 8
    descriptor = _descriptor(
        rows_per_node=3,
        k=20,
        n=13,
        a_width=20,
        c_width=13,
        b_off=4,
        path_weight=1.25,
    )
    fields = dict(zip(FIELDS, descriptor["fields"][0].tolist(), strict=True))
    a, b, c = _probe_case(rng, [descriptor[0]], nodes)
    expected = _reference_gemm(
        fields, descriptor["path_weight"][0], a, b, c, nodes, b_rows=fields["n"]
    )
    result = _run_probe(
        descriptor.tobytes(), nodes, a, b, c, threshold=HUGE, transpose=True
    )
    assert result["dispatch"]["kernel_arm"] is True
    np.testing.assert_allclose(
        result["kernel"], expected, rtol=KERNEL_RTOL, atol=KERNEL_ATOL
    )
    np.testing.assert_allclose(
        result["blas"], expected, rtol=KERNEL_RTOL, atol=KERNEL_ATOL
    )


def test_threshold_selects_the_arm():
    rng = np.random.default_rng(20261207)
    nodes = 4
    descriptor = _descriptor(rows_per_node=1, k=16, n=32)
    a, b, c = _probe_case(rng, [descriptor[0]], nodes)
    wave = descriptor.tobytes()
    # Threshold 0 forces rocBLAS on both probe executors.
    forced_library = _run_probe(wave, nodes, a, b, c, threshold=0)
    assert forced_library["dispatch"]["kernel_arm"] is False
    assert forced_library["dispatch"]["threshold"] == 0
    np.testing.assert_array_equal(forced_library["kernel"], forced_library["blas"])
    # A huge threshold forces the kernel arm on the first executor only.
    forced_kernel = _run_probe(wave, nodes, a, b, c, threshold=HUGE)
    assert forced_kernel["dispatch"]["kernel_arm"] is True
    assert forced_kernel["blas_dispatch"]["kernel_arm"] is False
    np.testing.assert_allclose(
        forced_kernel["kernel"],
        forced_kernel["blas"],
        rtol=KERNEL_RTOL,
        atol=KERNEL_ATOL,
    )


@pytest.mark.parametrize(("width", "tiles_per_cu"), [(64, 1024), (32, 2048)])
def test_ambient_threshold_uses_device_policy(monkeypatch, width, tiles_per_cu):
    symmetrix = _require_hip()
    monkeypatch.delenv("SYMMETRIX_MH1_GEMM_TILE_THRESHOLD", raising=False)
    rng = np.random.default_rng(20261208)
    nodes = 4
    descriptor = _descriptor(rows_per_node=1, k=16, n=width, c_width=width)
    a, b, c = _probe_case(rng, [descriptor[0]], nodes)
    result = symmetrix._mh1_batched_gemm_probe(
        descriptor.tobytes(), 2, "probe_phase", a, c, b, nodes
    )
    device = symmetrix._execution_device_execution_environment()
    use_batched = device["architecture"] == "gfx1151"
    threshold = tiles_per_cu * device["multiprocessor_count"] if use_batched else 0
    assert result["dispatch"]["threshold"] == threshold
    assert result["dispatch"]["kernel_arm"] is use_batched
    assert result["dispatch"]["all_n64"] is (width == 64)
    if not use_batched:
        np.testing.assert_array_equal(result["kernel"], result["blas"])


def test_probe_refuses_without_hip():
    symmetrix = _native()
    if str(symmetrix._backend_build_info()["backend"]) == "hip":
        pytest.skip("the refusal needs a non-HIP build")
    with pytest.raises(AttributeError):
        symmetrix._mh1_batched_gemm_probe
