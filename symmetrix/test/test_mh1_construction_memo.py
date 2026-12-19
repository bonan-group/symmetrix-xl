"""The MH-1 construction memoization: one contract and one model reduction
per parsed model object.

One MH-1 construction resolves the same frozen ``model_data`` mapping through
every contract consumer (calculator admission, walk plan, and each stage
render payload — about fourteen sites) and through several reduction packing
sites, rebuilding multi-second pure derivations each time. The memos key on
the parsed model's identity: the same mapping reuses the shared frozen
result, a different mapping rebuilds, and the ``retain_last_product_irreps``
flag keeps distinct contract entries. Consumers read only; the shared results
must never be mutated.
"""

from __future__ import annotations

import numpy as np
import pytest
from symmetrix.mace_nonlinear_execution_contract import (
    _V4_CONTRACT_MEMO,
    _build_execution_mh1_v4_contract,
    make_execution_mh1_v4_contract,
)
from symmetrix.mh1_pipeline_walk import (
    _REDUCED_MODEL_MEMO,
    _reduced_model_arrays,
)


def _generalized_model():
    from test_mh1 import _make_generalized_mh1

    _, data = _make_generalized_mh1((8, 4, 8, 2, [7, 9]))
    return data


@pytest.fixture(autouse=True)
def _clean_memos():
    _V4_CONTRACT_MEMO.clear()
    _REDUCED_MODEL_MEMO.clear()
    yield
    _V4_CONTRACT_MEMO.clear()
    _REDUCED_MODEL_MEMO.clear()


def test_contract_builds_once_per_model_object(monkeypatch):
    model = _generalized_model()
    builds = []
    original = _build_execution_mh1_v4_contract

    def counting(data, *, retain_last_product_irreps=False):
        builds.append((data, retain_last_product_irreps))
        return original(data, retain_last_product_irreps=retain_last_product_irreps)

    monkeypatch.setattr(
        "symmetrix.mace_nonlinear_execution_contract._build_execution_mh1_v4_contract",
        counting,
    )
    first = make_execution_mh1_v4_contract(model)
    second = make_execution_mh1_v4_contract(model)
    third = make_execution_mh1_v4_contract(model)
    assert builds == [(model, False)]
    assert first is second is third


def test_contract_rebuilds_for_a_different_model_object(monkeypatch):
    first_model = _generalized_model()
    second_model = _generalized_model()
    builds = []
    original = _build_execution_mh1_v4_contract

    def counting(data, *, retain_last_product_irreps=False):
        builds.append(data)
        return original(data, retain_last_product_irreps=retain_last_product_irreps)

    monkeypatch.setattr(
        "symmetrix.mace_nonlinear_execution_contract._build_execution_mh1_v4_contract",
        counting,
    )
    first = make_execution_mh1_v4_contract(first_model)
    second = make_execution_mh1_v4_contract(second_model)
    assert builds == [first_model, second_model]
    assert first is not second
    # The memo holds only the latest model; the first is not resurrected.
    third = make_execution_mh1_v4_contract(second_model)
    assert builds == [first_model, second_model]
    assert third is second


def test_contract_retain_flag_keeps_distinct_entries():
    model = _generalized_model()
    plain = make_execution_mh1_v4_contract(model)
    retained = make_execution_mh1_v4_contract(model, retain_last_product_irreps=True)
    assert plain is not retained
    assert make_execution_mh1_v4_contract(model) is plain
    assert (
        make_execution_mh1_v4_contract(model, retain_last_product_irreps=True)
        is retained
    )


def test_contract_result_is_unchanged_by_memoization():
    model = _generalized_model()
    memoized = make_execution_mh1_v4_contract(model)
    direct = _build_execution_mh1_v4_contract(model)
    assert memoized == direct


def test_reduced_arrays_build_once_per_model_object(monkeypatch):
    model = _generalized_model()
    builds = []

    from symmetrix import symmetrix as native

    def counting(payload, *, with_l0_source):
        assert with_l0_source
        builds.append(payload)
        return {"reduced": [1.0]}, object()

    # Patch the native call the memo wraps.
    monkeypatch.setattr(native, "_mh1_reduce_model", counting)
    first = _reduced_model_arrays(model)
    second = _reduced_model_arrays(model)
    assert builds and first is second
    # A different mapping rebuilds.
    other = _generalized_model()
    third = _reduced_model_arrays(other)
    assert len(builds) == 2
    assert third is not first


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_walk_projects_each_product_tree_once(monkeypatch, precision):
    from symmetrix import mh1_pipeline_walk as walk

    model = _generalized_model()
    calls = []
    original = walk.product_tree_payload

    def counting(data, layer, *, precision):
        calls.append((layer, precision))
        return original(data, layer, precision=precision)

    monkeypatch.setattr(walk, "product_tree_payload", counting)
    preparation = walk.prepare_walk(model, precision=precision)
    assert calls == [(0, precision), (1, precision)]
    for layer in (0, 1):
        expected = original(model, layer, precision=precision)
        np.testing.assert_array_equal(
            preparation.layers[layer]["product_weights"],
            np.asarray(expected["weights"], dtype=precision).reshape(-1),
        )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_loaded_evaluator_reduction_matches_independent_walk(tmp_path, dtype):
    from symmetrix import symmetrix as native
    from symmetrix.mh1_pipeline_walk import prepare_walk
    from symmetrix.prediction_heads import select_prediction_head
    from test_pipeline import _write_model

    model = _generalized_model()
    filename = _write_model(tmp_path, "constructor", model)
    cls = (
        native.MACENonlinearKokkosFloat
        if dtype == "float32"
        else native.MACENonlinearKokkos
    )
    if not native._kokkos_is_initialized():
        native._init_kokkos()
    evaluator = cls(str(filename))
    projected = select_prediction_head(model)
    reduction = evaluator._mh1_walk_model_reduction()
    actual = prepare_walk(projected, precision=dtype, reduction=reduction)
    expected = prepare_walk(projected, precision=dtype)
    for name in expected.reduced_arrays:
        if name == "source_sha":
            # Native files use an empty string for an unnamed legacy head;
            # the Python reference projection uses None.
            continue
        np.testing.assert_array_equal(
            actual.reduced_arrays[name], expected.reduced_arrays[name]
        )
    for layer in (0, 1):
        for field in ("parameters", "product_parameters", "product_weights"):
            np.testing.assert_array_equal(
                actual.layers[layer][field], expected.layers[layer][field]
            )
        np.testing.assert_array_equal(
            actual.readout_parameters[layer], expected.readout_parameters[layer]
        )
